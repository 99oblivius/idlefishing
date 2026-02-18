//! Hough Line Transform and rectangle reconstruction for skill-check bar detection.
//!
//! The current contour-based approach requires connected edge pixels to form
//! closed outlines. VRChat's pixelated bar edges produce fragmented stair-step
//! contours that break this assumption. The Hough Line Transform accumulates
//! votes from individual edge pixels into (rho, theta) parameter space -- it
//! doesn't need edge continuity. Broken pixelated edges along a bar's side all
//! vote for the same line parameters.
//!
//! Pipeline:
//! 1. Hough Line Transform on edge image
//! 2. Group detected lines by angle
//! 3. Find parallel line pairs within each angle group
//! 4. Reconstruct rectangles from parallel line pairs

use image::GrayImage;
use nalgebra::Point2;

use super::shapes::Quadrilateral;

// ---------------------------------------------------------------------------
// Hough Line data types
// ---------------------------------------------------------------------------

/// A line detected by the Hough Line Transform, parameterized as
/// `rho = x*cos(theta) + y*sin(theta)`.
#[derive(Debug, Clone, Copy)]
pub struct HoughLine {
    /// Perpendicular distance from the origin to the line.
    pub rho: f32,
    /// Angle of the line normal in radians [0, pi).
    pub theta: f32,
    /// Number of votes this line received.
    pub votes: u32,
}

/// A group of lines sharing a similar angle.
#[derive(Debug, Clone)]
pub struct LineGroup {
    /// Average theta of lines in this group.
    pub avg_theta: f32,
    /// The lines in this group, sorted by rho.
    pub lines: Vec<HoughLine>,
}

/// A pair of parallel lines at a specific spacing.
#[derive(Debug, Clone)]
pub struct LinePair {
    /// First line of the pair.
    pub line_a: HoughLine,
    /// Second line of the pair.
    pub line_b: HoughLine,
    /// Perpendicular distance between the two lines.
    pub spacing: f32,
}

// ---------------------------------------------------------------------------
// 1. Hough Line Transform
// ---------------------------------------------------------------------------

/// Detect lines in an edge image using the Hough Line Transform.
///
/// For each white pixel in `edges`, vote for `rho = x*cos(theta) + y*sin(theta)`
/// across all theta values in [0, pi) with the given angular resolution.
///
/// # Parameters
///
/// * `edges` - Binary edge map.
/// * `rho_resolution` - Rho bin size in pixels (typically 1.0).
/// * `theta_steps` - Number of angular bins over [0, pi). E.g., 180 = 1-degree steps.
/// * `vote_threshold` - Minimum votes for a line to be detected.
///
/// # Returns
///
/// Lines sorted by descending vote count.
pub fn hough_line_transform(
    edges: &GrayImage,
    rho_resolution: f32,
    theta_steps: u32,
    vote_threshold: u32,
) -> Vec<HoughLine> {
    let (w, h) = edges.dimensions();
    if w == 0 || h == 0 || theta_steps == 0 {
        return Vec::new();
    }

    // Precompute sin/cos tables.
    let theta_step = std::f32::consts::PI / theta_steps as f32;
    let cos_table: Vec<f32> = (0..theta_steps).map(|i| (i as f32 * theta_step).cos()).collect();
    let sin_table: Vec<f32> = (0..theta_steps).map(|i| (i as f32 * theta_step).sin()).collect();

    // Maximum possible rho value.
    let max_rho = ((w * w + h * h) as f32).sqrt();
    let rho_bins = ((2.0 * max_rho) / rho_resolution).ceil() as usize + 1;
    let rho_offset = max_rho; // rho can be negative, so offset to make index non-negative.

    // Accumulator: theta_steps rows x rho_bins columns.
    let mut accumulator = vec![0u32; theta_steps as usize * rho_bins];

    let acc_idx = |theta_idx: usize, rho_idx: usize| -> usize {
        theta_idx * rho_bins + rho_idx
    };

    // Vote.
    for y in 0..h {
        for x in 0..w {
            if edges.get_pixel(x, y)[0] == 0 {
                continue;
            }
            let xf = x as f32;
            let yf = y as f32;

            for t in 0..theta_steps as usize {
                let rho = xf * cos_table[t] + yf * sin_table[t];
                let rho_idx = ((rho + rho_offset) / rho_resolution).round() as usize;
                if rho_idx < rho_bins {
                    accumulator[acc_idx(t, rho_idx)] += 1;
                }
            }
        }
    }

    // Extract peaks above threshold.
    let mut lines: Vec<HoughLine> = Vec::new();

    for t in 0..theta_steps as usize {
        for r in 0..rho_bins {
            let votes = accumulator[acc_idx(t, r)];
            if votes >= vote_threshold {
                // Non-maximum suppression within a small neighborhood.
                let mut is_max = true;
                for dt in -2i32..=2 {
                    let nt = t as i32 + dt;
                    if nt < 0 || nt >= theta_steps as i32 {
                        continue;
                    }
                    for dr in -2i32..=2 {
                        if dt == 0 && dr == 0 {
                            continue;
                        }
                        let nr = r as i32 + dr;
                        if nr < 0 || nr >= rho_bins as i32 {
                            continue;
                        }
                        if accumulator[acc_idx(nt as usize, nr as usize)] > votes {
                            is_max = false;
                            break;
                        }
                    }
                    if !is_max {
                        break;
                    }
                }

                if is_max {
                    let rho = r as f32 * rho_resolution - rho_offset;
                    let theta = t as f32 * theta_step;
                    lines.push(HoughLine { rho, theta, votes });
                }
            }
        }
    }

    lines.sort_by(|a, b| b.votes.cmp(&a.votes));
    lines
}

// ---------------------------------------------------------------------------
// 2. Line grouping by angle
// ---------------------------------------------------------------------------

/// Group lines by their angle (theta), clustering lines within `angle_tolerance`
/// radians of each other.
pub fn group_lines_by_angle(
    lines: &[HoughLine],
    angle_tolerance: f32,
) -> Vec<LineGroup> {
    if lines.is_empty() {
        return Vec::new();
    }

    // Sort lines by theta.
    let mut sorted: Vec<HoughLine> = lines.to_vec();
    sorted.sort_by(|a, b| a.theta.partial_cmp(&b.theta).unwrap_or(std::cmp::Ordering::Equal));

    let mut groups: Vec<LineGroup> = Vec::new();
    let mut current_group: Vec<HoughLine> = vec![sorted[0]];
    let mut current_theta_sum = sorted[0].theta;

    for line in sorted.iter().skip(1) {
        let avg_theta = current_theta_sum / current_group.len() as f32;
        let mut diff = (line.theta - avg_theta).abs();
        // Handle wrap-around at pi.
        if diff > std::f32::consts::FRAC_PI_2 {
            diff = std::f32::consts::PI - diff;
        }

        if diff <= angle_tolerance {
            current_theta_sum += line.theta;
            current_group.push(*line);
        } else {
            // Finish current group.
            let avg = current_theta_sum / current_group.len() as f32;
            current_group.sort_by(|a, b| a.rho.partial_cmp(&b.rho).unwrap_or(std::cmp::Ordering::Equal));
            groups.push(LineGroup {
                avg_theta: avg,
                lines: current_group,
            });
            current_group = vec![*line];
            current_theta_sum = line.theta;
        }
    }

    // Don't forget the last group.
    let avg = current_theta_sum / current_group.len() as f32;
    current_group.sort_by(|a, b| a.rho.partial_cmp(&b.rho).unwrap_or(std::cmp::Ordering::Equal));
    groups.push(LineGroup {
        avg_theta: avg,
        lines: current_group,
    });

    groups
}

// ---------------------------------------------------------------------------
// 3. Parallel line pair finding
// ---------------------------------------------------------------------------

/// Within a line group, find pairs of lines separated by a distance within
/// `width_range` (representing the width of a bar).
pub fn find_parallel_line_pairs(
    group: &LineGroup,
    width_range: (f32, f32),
) -> Vec<LinePair> {
    let mut pairs: Vec<LinePair> = Vec::new();

    let lines = &group.lines;
    for i in 0..lines.len() {
        for j in (i + 1)..lines.len() {
            let spacing = (lines[j].rho - lines[i].rho).abs();
            if spacing >= width_range.0 && spacing <= width_range.1 {
                pairs.push(LinePair {
                    line_a: lines[i],
                    line_b: lines[j],
                    spacing,
                });
            }
        }
    }

    // Sort by combined vote strength.
    pairs.sort_by(|a, b| {
        let va = a.line_a.votes + a.line_b.votes;
        let vb = b.line_a.votes + b.line_b.votes;
        vb.cmp(&va)
    });

    pairs
}

// ---------------------------------------------------------------------------
// 4. Rectangle reconstruction
// ---------------------------------------------------------------------------

/// Reconstruct rectangles from parallel line pairs.
///
/// Takes the line pairs from an angle group and finds the extent of edge support
/// along each pair, then constructs a `Quadrilateral` representing the bar.
///
/// For each parallel pair, we project edge pixels onto the line direction to
/// find the extent (start/end along the bar's length), then construct the four
/// corners of the rectangle.
pub fn reconstruct_rectangles(
    pairs: &[LinePair],
    edges: &GrayImage,
    min_length: f32,
) -> Vec<Quadrilateral> {
    let (w, h) = edges.dimensions();
    let mut quads: Vec<Quadrilateral> = Vec::new();

    for pair in pairs {
        let avg_theta = (pair.line_a.theta + pair.line_b.theta) / 2.0;
        let avg_rho = (pair.line_a.rho + pair.line_b.rho) / 2.0;

        // Line direction (perpendicular to the normal).
        let dir_x = -avg_theta.sin();
        let dir_y = avg_theta.cos();

        // Normal direction.
        let norm_x = avg_theta.cos();
        let norm_y = avg_theta.sin();

        // Find the extent of edge support along the line direction.
        // Project edge pixels that are near either line onto the direction vector.
        let half_spacing = pair.spacing / 2.0 + 2.0; // tolerance
        let mut min_proj = f32::MAX;
        let mut max_proj = f32::MIN;
        let mut support_count = 0u32;

        for y in 0..h {
            for x in 0..w {
                if edges.get_pixel(x, y)[0] == 0 {
                    continue;
                }
                let xf = x as f32;
                let yf = y as f32;

                // Distance from pixel to the center line.
                let rho_pixel = xf * norm_x + yf * norm_y;
                let dist_to_center = (rho_pixel - avg_rho).abs();

                if dist_to_center <= half_spacing {
                    // Project onto line direction.
                    let proj = xf * dir_x + yf * dir_y;
                    min_proj = min_proj.min(proj);
                    max_proj = max_proj.max(proj);
                    support_count += 1;
                }
            }
        }

        let length = max_proj - min_proj;
        if length < min_length || support_count < 5 {
            continue;
        }

        // Construct the four corners.
        let rho_a = pair.line_a.rho;
        let rho_b = pair.line_b.rho;

        // Point on line A at min_proj: solve for (x, y) on line A at parameter min_proj.
        // A point on line: (rho * cos(theta) + t * dir_x, rho * sin(theta) + t * dir_y)
        let theta_a = pair.line_a.theta;
        let base_a = Point2::new(rho_a * theta_a.cos(), rho_a * theta_a.sin());
        let theta_b = pair.line_b.theta;
        let base_b = Point2::new(rho_b * theta_b.cos(), rho_b * theta_b.sin());

        // Project base points onto dir to get offsets.
        let base_a_proj = base_a.x * dir_x + base_a.y * dir_y;
        let base_b_proj = base_b.x * dir_x + base_b.y * dir_y;

        let corners = [
            // Line A at min_proj
            Point2::new(
                base_a.x + (min_proj - base_a_proj) * dir_x,
                base_a.y + (min_proj - base_a_proj) * dir_y,
            ),
            // Line A at max_proj
            Point2::new(
                base_a.x + (max_proj - base_a_proj) * dir_x,
                base_a.y + (max_proj - base_a_proj) * dir_y,
            ),
            // Line B at max_proj
            Point2::new(
                base_b.x + (max_proj - base_b_proj) * dir_x,
                base_b.y + (max_proj - base_b_proj) * dir_y,
            ),
            // Line B at min_proj
            Point2::new(
                base_b.x + (min_proj - base_b_proj) * dir_x,
                base_b.y + (min_proj - base_b_proj) * dir_y,
            ),
        ];

        let area = length * pair.spacing;
        let aspect_ratio = if pair.spacing > 0.0 {
            length / pair.spacing
        } else {
            f32::MAX
        };

        // Order corners canonically.
        let ordered = order_corners_4(&corners);

        quads.push(Quadrilateral {
            corners: ordered,
            area,
            aspect_ratio,
        });
    }

    quads
}

/// Order 4 corners into top-left, top-right, bottom-right, bottom-left.
fn order_corners_4(pts: &[Point2<f32>; 4]) -> [Point2<f32>; 4] {
    let cx = pts.iter().map(|p| p.x).sum::<f32>() / 4.0;
    let cy = pts.iter().map(|p| p.y).sum::<f32>() / 4.0;

    let mut indexed: Vec<(usize, f32)> = pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let angle = (p.y - cy).atan2(p.x - cx);
            (i, angle)
        })
        .collect();

    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    [
        pts[indexed[0].0],
        pts[indexed[1].0],
        pts[indexed[2].0],
        pts[indexed[3].0],
    ]
}

/// Generate a debug visualization of Hough lines overlaid on an edge image.
pub fn draw_hough_lines_debug(
    edges: &GrayImage,
    lines: &[HoughLine],
    max_lines: usize,
) -> GrayImage {
    let (w, h) = edges.dimensions();
    let mut out = edges.clone();

    for line in lines.iter().take(max_lines) {
        let cos_t = line.theta.cos();
        let sin_t = line.theta.sin();

        // Draw the line by iterating over the image.
        if sin_t.abs() > cos_t.abs() {
            // More horizontal -- iterate over x.
            for x in 0..w {
                let y = ((line.rho - x as f32 * cos_t) / sin_t).round() as i32;
                if y >= 0 && (y as u32) < h {
                    out.put_pixel(x, y as u32, image::Luma([200u8]));
                }
            }
        } else {
            // More vertical -- iterate over y.
            for y in 0..h {
                let x = ((line.rho - y as f32 * sin_t) / cos_t).round() as i32;
                if x >= 0 && (x as u32) < w {
                    out.put_pixel(x as u32, y, image::Luma([200u8]));
                }
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn test_hough_empty_image() {
        let edges = GrayImage::from_pixel(64, 64, Luma([0u8]));
        let lines = hough_line_transform(&edges, 1.0, 180, 10);
        assert!(lines.is_empty());
    }

    #[test]
    fn test_hough_horizontal_line() {
        // Draw a horizontal line at y=32 across the image.
        let mut edges = GrayImage::from_pixel(100, 64, Luma([0u8]));
        for x in 10..90 {
            edges.put_pixel(x, 32, Luma([255u8]));
        }

        let lines = hough_line_transform(&edges, 1.0, 180, 30);
        assert!(
            !lines.is_empty(),
            "Should detect at least one line from horizontal edge"
        );

        // The strongest line should be approximately horizontal (theta ~ pi/2).
        let best = &lines[0];
        let expected_theta = std::f32::consts::FRAC_PI_2;
        let theta_err = (best.theta - expected_theta).abs();
        assert!(
            theta_err < 0.1,
            "Expected theta ~{:.2}, got {:.2}",
            expected_theta, best.theta
        );

        // Rho should be approximately 32 (the y coordinate).
        assert!(
            (best.rho - 32.0).abs() < 3.0,
            "Expected rho ~32, got {:.1}",
            best.rho
        );
    }

    #[test]
    fn test_hough_vertical_line() {
        // Draw a vertical line at x=50.
        let mut edges = GrayImage::from_pixel(100, 100, Luma([0u8]));
        for y in 10..90 {
            edges.put_pixel(50, y, Luma([255u8]));
        }

        let lines = hough_line_transform(&edges, 1.0, 180, 30);
        assert!(!lines.is_empty(), "Should detect vertical line");

        let best = &lines[0];
        // Vertical line: theta ~ 0, rho ~ 50.
        assert!(
            best.theta < 0.1 || best.theta > std::f32::consts::PI - 0.1,
            "Expected theta ~0 or ~pi, got {:.2}",
            best.theta
        );
    }

    #[test]
    fn test_group_lines_by_angle() {
        let lines = vec![
            HoughLine { rho: 10.0, theta: 0.1, votes: 50 },
            HoughLine { rho: 30.0, theta: 0.12, votes: 40 },
            HoughLine { rho: 50.0, theta: 1.5, votes: 45 },
            HoughLine { rho: 55.0, theta: 1.52, votes: 35 },
        ];

        let groups = group_lines_by_angle(&lines, 0.1);
        assert_eq!(groups.len(), 2, "Should form 2 angle groups");
    }

    #[test]
    fn test_find_parallel_pairs() {
        let group = LineGroup {
            avg_theta: std::f32::consts::FRAC_PI_2,
            lines: vec![
                HoughLine { rho: 30.0, theta: std::f32::consts::FRAC_PI_2, votes: 50 },
                HoughLine { rho: 40.0, theta: std::f32::consts::FRAC_PI_2, votes: 45 },
                HoughLine { rho: 100.0, theta: std::f32::consts::FRAC_PI_2, votes: 30 },
            ],
        };

        // Width range: 5-15 pixels.
        let pairs = find_parallel_line_pairs(&group, (5.0, 15.0));
        assert_eq!(pairs.len(), 1, "Should find one pair at spacing 10");
        assert!((pairs[0].spacing - 10.0).abs() < 0.01);
    }

    #[test]
    fn test_reconstruct_rectangles_from_parallel_lines() {
        // Create a synthetic edge image with two parallel horizontal lines.
        let mut edges = GrayImage::from_pixel(100, 100, Luma([0u8]));
        for x in 20..80 {
            edges.put_pixel(x, 30, Luma([255u8]));
            edges.put_pixel(x, 40, Luma([255u8]));
        }

        let pair = LinePair {
            line_a: HoughLine { rho: 30.0, theta: std::f32::consts::FRAC_PI_2, votes: 60 },
            line_b: HoughLine { rho: 40.0, theta: std::f32::consts::FRAC_PI_2, votes: 55 },
            spacing: 10.0,
        };

        let quads = reconstruct_rectangles(&[pair], &edges, 20.0);
        assert!(
            !quads.is_empty(),
            "Should reconstruct at least one rectangle"
        );

        let q = &quads[0];
        assert!(q.aspect_ratio > 3.0, "Rectangle should be elongated, got aspect={:.1}", q.aspect_ratio);
    }

    #[test]
    fn test_draw_hough_lines_no_panic() {
        let edges = GrayImage::from_pixel(64, 64, Luma([0u8]));
        let lines = vec![
            HoughLine { rho: 32.0, theta: std::f32::consts::FRAC_PI_2, votes: 50 },
        ];
        let _out = draw_hough_lines_debug(&edges, &lines, 10);
    }
}
