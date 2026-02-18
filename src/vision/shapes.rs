//! Quadrilateral detection, parallel pair finding, and internal element detection
//! for the VRChat fishing skill-check vision pipeline.

use imageproc::contours::{find_contours, BorderType};
use nalgebra::Point2;

use crate::config::VisionConfig;
use super::line_detect;

// ---------------------------------------------------------------------------
// 1. Contour extraction
// ---------------------------------------------------------------------------

/// Extract contours from a binary/edge image, returning each contour as a
/// vector of `Point2<f32>`.
pub fn find_contours_from_edges(edges: &image::GrayImage) -> Vec<Vec<Point2<f32>>> {
    let contours = find_contours::<i32>(edges);
    contours
        .into_iter()
        .filter(|c| c.border_type == BorderType::Outer)
        .map(|c| {
            c.points
                .into_iter()
                .map(|p| Point2::new(p.x as f32, p.y as f32))
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 2. Douglas-Peucker polygon approximation
// ---------------------------------------------------------------------------

/// Simplify a polygon (closed or open) using the Douglas-Peucker algorithm.
/// `epsilon` controls the maximum perpendicular distance a point may deviate
/// from the simplified line before it is kept.
pub fn approximate_polygon(contour: &[Point2<f32>], epsilon: f32) -> Vec<Point2<f32>> {
    if contour.len() <= 2 {
        return contour.to_vec();
    }
    let mut keep = vec![false; contour.len()];
    keep[0] = true;
    keep[contour.len() - 1] = true;
    dp_recurse(contour, 0, contour.len() - 1, epsilon, &mut keep);
    contour
        .iter()
        .zip(keep.iter())
        .filter_map(|(pt, &k)| if k { Some(*pt) } else { None })
        .collect()
}

fn dp_recurse(pts: &[Point2<f32>], start: usize, end: usize, epsilon: f32, keep: &mut [bool]) {
    if end <= start + 1 {
        return;
    }
    let mut max_dist: f32 = 0.0;
    let mut max_idx = start;
    let a = pts[start];
    let b = pts[end];
    for i in (start + 1)..end {
        let d = perpendicular_distance(&pts[i], &a, &b);
        if d > max_dist {
            max_dist = d;
            max_idx = i;
        }
    }
    if max_dist > epsilon {
        keep[max_idx] = true;
        dp_recurse(pts, start, max_idx, epsilon, keep);
        dp_recurse(pts, max_idx, end, epsilon, keep);
    }
}

/// Perpendicular distance from point `p` to the line segment `a`--`b`.
fn perpendicular_distance(p: &Point2<f32>, a: &Point2<f32>, b: &Point2<f32>) -> f32 {
    let ab = b - a;
    let len_sq = ab.x * ab.x + ab.y * ab.y;
    if len_sq < 1e-12 {
        return (p - a).norm();
    }
    let cross = (p.x - a.x) * ab.y - (p.y - a.y) * ab.x;
    cross.abs() / len_sq.sqrt()
}

// ---------------------------------------------------------------------------
// 3. Quadrilateral detection
// ---------------------------------------------------------------------------

/// A detected quadrilateral with corners in canonical order.
#[derive(Debug, Clone)]
pub struct Quadrilateral {
    /// Corners ordered: top-left, top-right, bottom-right, bottom-left.
    pub corners: [Point2<f32>; 4],
    /// Area of the quadrilateral in pixels squared.
    pub area: f32,
    /// Aspect ratio: length of the longer side pair divided by the shorter.
    pub aspect_ratio: f32,
}

impl Quadrilateral {
    /// Centroid of the four corners.
    pub fn centroid(&self) -> Point2<f32> {
        let s = self.corners.iter().fold(Point2::new(0.0f32, 0.0f32), |acc, p| {
            Point2::new(acc.x + p.x, acc.y + p.y)
        });
        Point2::new(s.x / 4.0, s.y / 4.0)
    }

    /// Long-axis angle in radians, computed from the average of the two longer
    /// edges. Returns a value in (-pi, pi].
    pub fn long_axis_angle(&self) -> f32 {
        let edge_lengths = self.edge_vectors();
        // Pair opposite edges: (0-1, 3-2) and (1-2, 0-3)
        let pair_a_len = edge_lengths[0].norm() + edge_lengths[2].norm();
        let pair_b_len = edge_lengths[1].norm() + edge_lengths[3].norm();
        let (v1, v2) = if pair_a_len >= pair_b_len {
            (edge_lengths[0], edge_lengths[2])
        } else {
            (edge_lengths[1], edge_lengths[3])
        };
        // Average direction (flip v2 if pointing the opposite way)
        let v2_aligned = if v1.dot(&v2) < 0.0 { -v2 } else { v2 };
        let avg = v1 + v2_aligned;
        avg.y.atan2(avg.x)
    }

    /// Length of the long axis (average of the two longer opposite edges).
    pub fn long_axis_length(&self) -> f32 {
        let ev = self.edge_vectors();
        let pair_a = (ev[0].norm() + ev[2].norm()) / 2.0;
        let pair_b = (ev[1].norm() + ev[3].norm()) / 2.0;
        pair_a.max(pair_b)
    }

    /// Width (average of the two shorter opposite edges).
    pub fn short_axis_length(&self) -> f32 {
        let ev = self.edge_vectors();
        let pair_a = (ev[0].norm() + ev[2].norm()) / 2.0;
        let pair_b = (ev[1].norm() + ev[3].norm()) / 2.0;
        pair_a.min(pair_b)
    }

    fn edge_vectors(&self) -> [nalgebra::Vector2<f32>; 4] {
        let c = &self.corners;
        [
            c[1] - c[0], // top-left -> top-right
            c[2] - c[1], // top-right -> bottom-right
            c[3] - c[2], // bottom-right -> bottom-left
            c[0] - c[3], // bottom-left -> top-left
        ]
    }
}

/// Detect quadrilaterals from simplified contours.
///
/// Filters for 4-vertex polygons satisfying area, aspect ratio, and convexity
/// constraints.
pub fn find_quadrilaterals(
    contours: &[Vec<Point2<f32>>],
    min_area: f32,
    min_aspect_ratio: f32,
    max_aspect_ratio: f32,
) -> Vec<Quadrilateral> {
    let mut quads = Vec::new();
    for contour in contours {
        if contour.len() != 4 {
            continue;
        }
        let area = shoelace_area(contour);
        if area < min_area {
            continue;
        }
        if !is_convex(contour) {
            continue;
        }
        let ordered = order_corners(contour);
        let aspect = compute_aspect_ratio(&ordered);
        if aspect < min_aspect_ratio || aspect > max_aspect_ratio {
            continue;
        }
        quads.push(Quadrilateral {
            corners: ordered,
            area,
            aspect_ratio: aspect,
        });
    }
    quads
}

/// Find elongated quadrilaterals by computing the minimum area bounding
/// rotated rectangle for each contour, regardless of vertex count.
///
/// This is more robust than [`find_quadrilaterals`] because real edge contours
/// rarely simplify to exactly 4 vertices. Instead, we fit the best oriented
/// rectangle around each contour and filter by area and aspect ratio.
pub fn find_elongated_rects(
    contours: &[Vec<Point2<f32>>],
    min_area: f32,
    min_aspect_ratio: f32,
    max_aspect_ratio: f32,
    min_contour_points: usize,
) -> Vec<Quadrilateral> {
    let mut quads = Vec::new();
    for contour in contours {
        if contour.len() < min_contour_points {
            continue;
        }
        if let Some(rect) = min_area_bounding_rect(contour) {
            if rect.area < min_area {
                continue;
            }
            if rect.aspect_ratio < min_aspect_ratio || rect.aspect_ratio > max_aspect_ratio {
                continue;
            }
            quads.push(rect);
        }
    }
    quads
}

/// Compute the minimum area bounding rotated rectangle for a set of points.
///
/// Uses the rotating calipers algorithm on the convex hull:
/// 1. Compute convex hull of the points
/// 2. For each edge of the hull, compute the bounding box aligned to that edge
/// 3. Return the rectangle with minimum area
pub fn min_area_bounding_rect(points: &[Point2<f32>]) -> Option<Quadrilateral> {
    if points.len() < 3 {
        return None;
    }

    let hull = convex_hull(points);
    if hull.len() < 3 {
        return None;
    }

    let mut best_area = f32::MAX;
    let mut best_corners: Option<[Point2<f32>; 4]> = None;

    let n = hull.len();
    for i in 0..n {
        let j = (i + 1) % n;
        // Edge direction
        let edge = hull[j] - hull[i];
        let edge_len = edge.norm();
        if edge_len < 1e-6 {
            continue;
        }
        // Unit vectors along and perpendicular to this edge
        let u = nalgebra::Vector2::new(edge.x / edge_len, edge.y / edge_len);
        let v = nalgebra::Vector2::new(-u.y, u.x);

        // Project all hull points onto (u, v) axes
        let mut min_u = f32::MAX;
        let mut max_u = f32::MIN;
        let mut min_v = f32::MAX;
        let mut max_v = f32::MIN;

        for p in &hull {
            let d = p - hull[i];
            let pu = d.x * u.x + d.y * u.y;
            let pv = d.x * v.x + d.y * v.y;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }

        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_area && area > 0.0 {
            best_area = area;
            // Reconstruct corners in world space
            let origin = hull[i];
            let c0 = Point2::new(
                origin.x + min_u * u.x + min_v * v.x,
                origin.y + min_u * u.y + min_v * v.y,
            );
            let c1 = Point2::new(
                origin.x + max_u * u.x + min_v * v.x,
                origin.y + max_u * u.y + min_v * v.y,
            );
            let c2 = Point2::new(
                origin.x + max_u * u.x + max_v * v.x,
                origin.y + max_u * u.y + max_v * v.y,
            );
            let c3 = Point2::new(
                origin.x + min_u * u.x + max_v * v.x,
                origin.y + min_u * u.y + max_v * v.y,
            );
            best_corners = Some([c0, c1, c2, c3]);
        }
    }

    let corners = best_corners?;
    let ordered = order_corners(&corners);
    let aspect = compute_aspect_ratio(&ordered);

    Some(Quadrilateral {
        corners: ordered,
        area: best_area,
        aspect_ratio: aspect,
    })
}

/// Compute the convex hull of a set of 2D points using Andrew's monotone chain
/// algorithm. Returns points in counter-clockwise order.
pub fn convex_hull(points: &[Point2<f32>]) -> Vec<Point2<f32>> {
    if points.len() < 3 {
        return points.to_vec();
    }

    let mut sorted: Vec<Point2<f32>> = points.to_vec();
    sorted.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    sorted.dedup_by(|a, b| (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6);

    if sorted.len() < 3 {
        return sorted;
    }

    let n = sorted.len();
    let mut hull = Vec::with_capacity(2 * n);

    // Lower hull
    for p in &sorted {
        while hull.len() >= 2 {
            let a: &Point2<f32> = &hull[hull.len() - 2];
            let b: &Point2<f32> = &hull[hull.len() - 1];
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross <= 0.0 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(*p);
    }

    // Upper hull
    let lower_len = hull.len();
    for p in sorted.iter().rev() {
        while hull.len() > lower_len {
            let a: &Point2<f32> = &hull[hull.len() - 2];
            let b: &Point2<f32> = &hull[hull.len() - 1];
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross <= 0.0 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(*p);
    }

    hull.pop(); // Remove last point (duplicate of first)
    hull
}

/// Shoelace formula for polygon area.
fn shoelace_area(pts: &[Point2<f32>]) -> f32 {
    let n = pts.len();
    let mut area = 0.0f32;
    for i in 0..n {
        let j = (i + 1) % n;
        area += pts[i].x * pts[j].y;
        area -= pts[j].x * pts[i].y;
    }
    area.abs() / 2.0
}

/// Check convexity via cross-product sign consistency.
fn is_convex(pts: &[Point2<f32>]) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    let mut sign: Option<bool> = None;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = pts[(i + 2) % n];
        let cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        if cross.abs() < 1e-6 {
            continue; // collinear, skip
        }
        let positive = cross > 0.0;
        match sign {
            None => sign = Some(positive),
            Some(s) if s != positive => return false,
            _ => {}
        }
    }
    true
}

/// Order 4 corners into top-left, top-right, bottom-right, bottom-left based
/// on angle from centroid.
fn order_corners(pts: &[Point2<f32>]) -> [Point2<f32>; 4] {
    assert!(pts.len() == 4);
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

    // Sort by angle. atan2 gives angles in (-pi, pi].
    // Top-left has angle ~ -3pi/4 (negative x, negative y in screen coords
    // where y increases downward). We want ordering:
    //   TL (negative x, negative y) -> TR (positive x, negative y) ->
    //   BR (positive x, positive y) -> BL (negative x, positive y)
    //
    // In screen coordinates (y down), the centroid-relative quadrants are:
    //   TL: x<0, y<0 -> atan2 in (-pi, -pi/2)
    //   TR: x>0, y<0 -> atan2 in (-pi/2, 0)
    //   BR: x>0, y>0 -> atan2 in (0, pi/2)
    //   BL: x<0, y>0 -> atan2 in (pi/2, pi)
    //
    // So sorting by angle ascending gives: TL, TR, BR, BL. Perfect.
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    [
        pts[indexed[0].0],
        pts[indexed[1].0],
        pts[indexed[2].0],
        pts[indexed[3].0],
    ]
}

/// Aspect ratio: max(pair_avg) / min(pair_avg) of opposite edge lengths.
fn compute_aspect_ratio(corners: &[Point2<f32>; 4]) -> f32 {
    let len01 = (corners[1] - corners[0]).norm();
    let len12 = (corners[2] - corners[1]).norm();
    let len23 = (corners[3] - corners[2]).norm();
    let len30 = (corners[0] - corners[3]).norm();
    let pair_a = (len01 + len23) / 2.0;
    let pair_b = (len12 + len30) / 2.0;
    let long = pair_a.max(pair_b);
    let short = pair_a.min(pair_b);
    if short < 1e-6 {
        return f32::MAX;
    }
    long / short
}

// ---------------------------------------------------------------------------
// 4. Parallel pair finder
// ---------------------------------------------------------------------------

/// A pair of parallel, adjacent elongated bars identified as the skill check
/// and progress gauge.
#[derive(Debug, Clone)]
pub struct BarPair {
    /// The wider bar (skill-check bar).
    pub skill_bar: Quadrilateral,
    /// The narrower bar (progress gauge).
    pub progress_bar: Quadrilateral,
    /// YOLO confidence for skill bar detection (None for classical pipeline).
    pub skill_confidence: Option<f32>,
    /// YOLO confidence for progress bar detection (None for classical pipeline).
    pub progress_confidence: Option<f32>,
}

/// Find pairs of roughly parallel, similarly-sized, adjacent quadrilaterals
/// that likely form skill-check / progress-gauge pairs.
/// Maximum number of pairs to return. The game only ever has one bar pair;
/// keeping a few extra allows ranking but avoids returning hundreds.
const MAX_PAIRS: usize = 5;

pub fn find_parallel_pairs(
    quads: &[Quadrilateral],
    angle_tolerance_deg: f32,
    length_tolerance: f32,
) -> Vec<BarPair> {
    let angle_tol_rad = angle_tolerance_deg.to_radians();
    let mut pairs: Vec<BarPair> = Vec::new();
    let mut used = vec![false; quads.len()];

    // Score all candidate pairs, pick best-first greedily.
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();

    for i in 0..quads.len() {
        for j in (i + 1)..quads.len() {
            if let Some(score) = evaluate_pair(
                &quads[i],
                &quads[j],
                angle_tol_rad,
                length_tolerance,
            ) {
                candidates.push((i, j, score));
            }
        }
    }

    // Lower score = better match. Sort ascending.
    candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    for (i, j, _score) in &candidates {
        if used[*i] || used[*j] {
            continue;
        }
        used[*i] = true;
        used[*j] = true;

        // The wider bar is the skill bar.
        let (skill, progress) = if quads[*i].short_axis_length() >= quads[*j].short_axis_length() {
            (quads[*i].clone(), quads[*j].clone())
        } else {
            (quads[*j].clone(), quads[*i].clone())
        };
        pairs.push(BarPair {
            skill_bar: skill,
            progress_bar: progress,
            skill_confidence: None,
            progress_confidence: None,
        });

        if pairs.len() >= MAX_PAIRS {
            break;
        }
    }

    pairs
}

/// Evaluate a candidate pair. Returns `Some(score)` if the pair passes all
/// filters, where a lower score indicates a better match. Returns `None` if
/// the pair is rejected.
fn evaluate_pair(
    a: &Quadrilateral,
    b: &Quadrilateral,
    angle_tol_rad: f32,
    length_tolerance: f32,
) -> Option<f32> {
    // --- Length similarity ---
    let len_a = a.long_axis_length();
    let len_b = b.long_axis_length();
    let max_len = len_a.max(len_b);
    if max_len < 1e-6 {
        return None;
    }
    let length_diff = (len_a - len_b).abs() / max_len;
    if length_diff > length_tolerance {
        return None;
    }

    // --- Angle similarity ---
    let angle_a = a.long_axis_angle();
    let angle_b = b.long_axis_angle();
    let mut angle_diff = (angle_a - angle_b).abs();
    // Angles can differ by ~pi if measured from opposite ends.
    if angle_diff > std::f32::consts::PI {
        angle_diff = 2.0 * std::f32::consts::PI - angle_diff;
    }
    if angle_diff > std::f32::consts::FRAC_PI_2 {
        angle_diff = std::f32::consts::PI - angle_diff;
    }
    if angle_diff > angle_tol_rad {
        return None;
    }

    // --- Proximity using perpendicular distance ---
    // Instead of raw centroid distance, measure how close the bars are
    // in the direction perpendicular to their long axes. This correctly
    // handles bars that are side-by-side but at slightly different heights
    // (common when individual bars are detected as fragmented components).
    let centroid_a = a.centroid();
    let centroid_b = b.centroid();
    let avg_width = (a.short_axis_length() + b.short_axis_length()) / 2.0;
    if avg_width < 1e-6 {
        return None;
    }

    let avg_long_angle = (angle_a + angle_b) / 2.0;
    let conn = centroid_b - centroid_a;

    // Perpendicular distance: how far apart the bars are side-by-side.
    // In the game, the skill bar and progress bar sit ~1-4 bar-widths apart.
    let perp_dir = nalgebra::Vector2::new(-avg_long_angle.sin(), avg_long_angle.cos());
    let perp_dist = (conn.x * perp_dir.x + conn.y * perp_dir.y).abs();
    let perp_ratio = perp_dist / avg_width;
    // Bars should be nearby (0.5-5 widths apart). Reject distant "pairs".
    if perp_ratio < 0.5 || perp_ratio > 5.0 {
        return None;
    }

    // Along-axis distance: how far apart along the bar's length.
    // Bars should be roughly vertically aligned — allow up to 30% offset.
    let long_dir = nalgebra::Vector2::new(avg_long_angle.cos(), avg_long_angle.sin());
    let along_dist = (conn.x * long_dir.x + conn.y * long_dir.y).abs();
    let avg_long = (a.long_axis_length() + b.long_axis_length()) / 2.0;
    if along_dist > avg_long * 0.3 {
        return None;
    }

    // Composite score: weighted combination.
    let score = length_diff * 2.0 + angle_diff * 5.0 + perp_ratio * 0.5 + along_dist / avg_long.max(1.0);
    Some(score)
}

// ---------------------------------------------------------------------------
// 5. Brightness-based bar detection
// ---------------------------------------------------------------------------

/// Find elongated bars by brightness/color segmentation instead of edge
/// detection. This approach:
/// 1. Converts to grayscale and applies adaptive thresholding
/// 2. Uses connected component analysis to find distinct bright regions
/// 3. Computes minimum bounding rotated rectangles for each component
/// 4. Filters by area and aspect ratio
///
/// This is more robust than edge-based detection because it naturally
/// separates individual colored objects that are close together.
pub fn find_bars_by_brightness(
    frame: &image::RgbImage,
    min_area: f32,
    min_aspect_ratio: f32,
    max_aspect_ratio: f32,
    min_component_pixels: usize,
) -> Vec<Quadrilateral> {
    let gray = image::DynamicImage::ImageRgb8(frame.clone()).into_luma8();
    let (w, h) = gray.dimensions();

    // Compute global statistics for adaptive thresholding
    let mut pixel_vals: Vec<u8> = gray.pixels().map(|p| p.0[0]).collect();
    pixel_vals.sort_unstable();

    // Use the 75th percentile as the threshold -- bars are typically
    // brighter than the majority of the scene (dark water background)
    let p75_idx = (pixel_vals.len() * 3) / 4;
    let p25_idx = pixel_vals.len() / 4;
    let p75 = pixel_vals[p75_idx] as f32;
    let p25 = pixel_vals[p25_idx] as f32;
    let dynamic_range = p75 - p25;

    // Threshold: midpoint between p25 and p75, biased toward brighter
    let threshold = if dynamic_range > 20.0 {
        (p25 + p75) / 2.0 + dynamic_range * 0.1
    } else {
        // Low dynamic range -- try a fixed threshold
        128.0
    };

    // Create binary image
    let mut binary = image::GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            if gray.get_pixel(x, y).0[0] as f32 >= threshold {
                binary.put_pixel(x, y, image::Luma([255u8]));
            }
        }
    }

    // Connected component analysis
    let components = find_connected_components(&binary);

    // For each component, compute minimum bounding rotated rectangle
    let mut quads = Vec::new();
    for comp in &components {
        if comp.len() < min_component_pixels {
            continue;
        }

        let points: Vec<Point2<f32>> = comp
            .iter()
            .map(|&(x, y)| Point2::new(x as f32, y as f32))
            .collect();

        if let Some(rect) = min_area_bounding_rect(&points) {
            if rect.area < min_area {
                continue;
            }
            if rect.aspect_ratio < min_aspect_ratio || rect.aspect_ratio > max_aspect_ratio {
                continue;
            }
            quads.push(rect);
        }
    }

    quads
}

/// Same as find_bars_by_brightness but also considers saturation
/// to detect colored bars (green progress gauge, colored skill bar)
/// against a desaturated background.
pub fn find_bars_by_color(
    frame: &image::RgbImage,
    min_area: f32,
    min_aspect_ratio: f32,
    max_aspect_ratio: f32,
    min_component_pixels: usize,
) -> Vec<Quadrilateral> {
    let (w, h) = frame.dimensions();

    // Compute per-pixel "colorfulness" = max(R,G,B) - min(R,G,B)
    // This highlights saturated/colored regions (bars have strong colors)
    let mut color_map = image::GrayImage::new(w, h);
    let mut vals: Vec<u8> = Vec::with_capacity((w * h) as usize);

    for y in 0..h {
        for x in 0..w {
            let p = frame.get_pixel(x, y);
            let max_c = p[0].max(p[1]).max(p[2]);
            let min_c = p[0].min(p[1]).min(p[2]);
            let colorfulness = max_c - min_c;
            color_map.put_pixel(x, y, image::Luma([colorfulness]));
            vals.push(colorfulness);
        }
    }

    vals.sort_unstable();
    // Threshold at ~70th percentile of colorfulness
    let thresh_idx = (vals.len() * 7) / 10;
    let threshold = vals[thresh_idx].max(30); // at least 30

    let mut binary = image::GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            if color_map.get_pixel(x, y).0[0] >= threshold {
                binary.put_pixel(x, y, image::Luma([255u8]));
            }
        }
    }

    let components = find_connected_components(&binary);

    let mut quads = Vec::new();
    for comp in &components {
        if comp.len() < min_component_pixels {
            continue;
        }
        let points: Vec<Point2<f32>> = comp
            .iter()
            .map(|&(x, y)| Point2::new(x as f32, y as f32))
            .collect();

        if let Some(rect) = min_area_bounding_rect(&points) {
            if rect.area < min_area {
                continue;
            }
            if rect.aspect_ratio < min_aspect_ratio || rect.aspect_ratio > max_aspect_ratio {
                continue;
            }
            quads.push(rect);
        }
    }

    quads
}

// ---------------------------------------------------------------------------
// 5b. Hough line-based bar detection
// ---------------------------------------------------------------------------

/// Find elongated bars using the Hough Line Transform.
///
/// This approach detects lines from edge pixels (which don't need to be
/// connected), groups them by angle, finds parallel pairs at bar-width
/// spacing, and reconstructs rectangles. Much more robust than contour-based
/// detection for pixelated/fragmented edge maps.
/// Maximum number of candidate rectangles to keep from Hough line detection.
/// Beyond this count the O(n²) pair matching becomes too expensive and the
/// results are almost certainly dominated by noise.
const MAX_HOUGH_LINE_RECTS: usize = 50;

pub fn find_bars_by_hough_lines(
    edges: &image::GrayImage,
    config: &VisionConfig,
) -> Vec<Quadrilateral> {
    // Scale vote threshold proportionally to image size so that larger images
    // with more edge pixels need proportionally more votes for a line.
    // The configured threshold is calibrated for a ~600px diagonal image.
    let (w, h) = edges.dimensions();
    let diag = ((w * w + h * h) as f32).sqrt();
    let scaled_threshold = ((config.hough_line_vote_threshold as f32) * (diag / 600.0))
        .max(10.0) as u32;

    let lines = line_detect::hough_line_transform(
        edges,
        config.hough_line_rho_resolution,
        config.hough_line_theta_steps,
        scaled_threshold,
    );

    if lines.is_empty() {
        return Vec::new();
    }

    let angle_tolerance = config.parallel_angle_tolerance_deg.to_radians();
    let groups = line_detect::group_lines_by_angle(&lines, angle_tolerance);

    let mut all_quads: Vec<Quadrilateral> = Vec::new();

    // Expected bar width range: derive from min_quad_area and aspect ratio.
    // A bar with area=min_quad_area and aspect=min_aspect_ratio has
    // width = sqrt(area / aspect).
    let min_width = (config.min_quad_area / config.max_aspect_ratio).sqrt().max(3.0);
    let max_width = (config.min_quad_area / config.min_aspect_ratio).sqrt() * 4.0;
    let width_range = (min_width, max_width);

    // Minimum bar length.
    let min_length = min_width * config.min_aspect_ratio;

    for group in &groups {
        let pairs = line_detect::find_parallel_line_pairs(group, width_range);
        let quads = line_detect::reconstruct_rectangles(&pairs, edges, min_length);

        for q in quads {
            if q.area >= config.min_quad_area
                && q.aspect_ratio >= config.min_aspect_ratio
                && q.aspect_ratio <= config.max_aspect_ratio
            {
                all_quads.push(q);
            }
        }
    }

    // Deduplicate overlapping rects: NMS by centroid proximity and area overlap.
    // Sort by area (descending) and suppress rects whose centroid is close to
    // an already-kept rect with similar dimensions.
    all_quads.sort_by(|a, b| b.area.partial_cmp(&a.area).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<Quadrilateral> = Vec::new();
    for q in all_quads {
        let dominated = kept.iter().any(|k| {
            let dist = (k.centroid() - q.centroid()).norm();
            let avg_short = (k.short_axis_length() + q.short_axis_length()) / 2.0;
            // Suppress if centroids are within one bar-width and lengths are similar.
            dist < avg_short * 2.0
                && (k.long_axis_length() - q.long_axis_length()).abs()
                    / k.long_axis_length().max(1.0)
                    < 0.3
        });
        if !dominated {
            kept.push(q);
        }
        if kept.len() >= MAX_HOUGH_LINE_RECTS {
            break;
        }
    }

    kept
}

// ---------------------------------------------------------------------------
// 6. Internal element detection
// ---------------------------------------------------------------------------

/// Detected elements within the de-skewed (canonical) skill-check bar images.
#[derive(Debug, Clone)]
pub struct SkillCheckElements {
    /// Player bar top edge, 0.0 = bottom of gauge, 1.0 = top.
    /// Clamped to [0, 1] — bar can physically extend beyond gauge bounds.
    pub player_bar_top: f32,
    /// Player bar center, 0.0 = bottom of gauge, 1.0 = top.
    pub player_bar_center: f32,
    /// Player bar bottom edge, 0.0 = bottom of gauge, 1.0 = top.
    pub player_bar_bottom: f32,
    /// Fish dot vertical position, 0.0 = bottom of gauge, 1.0 = top.
    pub fish_dot_position: f32,
    /// RGB color of the fish dot.
    pub fish_dot_color: [u8; 3],
    /// Progress gauge fill level, 0.0 = empty, 1.0 = full.
    pub progress_fill: f32,
    /// Skill gauge bounds in canonical rows (for diagnostics).
    pub skill_gauge_top_row: u32,
    pub skill_gauge_bottom_row: u32,
    /// Progress gauge bounds in canonical rows (for diagnostics).
    pub progress_gauge_top_row: u32,
    pub progress_gauge_bottom_row: u32,

    // -- Debug data for overlay visualization --
    /// Per-row RGB averaged across the full canonical width.
    pub debug_skill_strip: Vec<[u8; 3]>,
    /// Per-row RGB averaged across the full canonical width.
    pub debug_progress_strip: Vec<[u8; 3]>,
    /// Raw row indices in the warped image for debug markers.
    pub skill_bar_top_row: u32,
    pub skill_bar_bottom_row: u32,
    pub skill_dot_row: u32,
    /// Progress fill boundary row (where green starts, scanning from bottom).
    pub progress_fill_row: u32,
    /// Whether the HSV analysis succeeded (gauge bounds found, positions valid).
    /// When false, debug strips are still populated but position values are zero.
    pub analysis_ok: bool,
}

/// Detect the player bar, fish dot, and progress fill from de-skewed
/// canonical **RGB** images of the skill-check bar and progress gauge.
///
/// Uses HSV color analysis on a full-width averaged column profile
/// instead of a narrow center strip, reducing texture noise.
///
/// Always returns a result — debug strips are populated even when the
/// internal HSV analysis fails to find gauge bounds. In that case the
/// `analysis_ok` field is false and position/fill values are zeroed.
///
/// Both images are oriented so that row 0 = top of gauge and
/// row height-1 = bottom of gauge (guaranteed by CCW keypoint order:
/// TL, TR, BR, BL).
pub fn detect_internal_elements_rgb(
    bar_image: &image::RgbImage,
    progress_image: &image::RgbImage,
) -> SkillCheckElements {
    let bar_h = bar_image.height();
    let bar_w = bar_image.width();

    // Average across full canonical width for noise reduction.
    let mut bar_profile = if bar_h >= 8 && bar_w >= 2 {
        column_strip_hsv(bar_image, bar_w)
    } else {
        Vec::new()
    };
    let mut prog_profile = if progress_image.height() >= 2 && progress_image.width() >= 2 {
        column_strip_hsv(progress_image, progress_image.width())
    } else {
        Vec::new()
    };

    // Capture debug RGB strips before normalization (original colors).
    let debug_skill_strip: Vec<[u8; 3]> = bar_profile.iter()
        .map(|px| [px.r, px.g, px.b])
        .collect();
    let debug_progress_strip: Vec<[u8; 3]> = prog_profile.iter()
        .map(|px| [px.r, px.g, px.b])
        .collect();

    // Default result with debug strips always populated.
    let mut result = SkillCheckElements {
        player_bar_top: 0.0,
        player_bar_center: 0.0,
        player_bar_bottom: 0.0,
        fish_dot_position: 0.0,
        fish_dot_color: [0; 3],
        progress_fill: 0.0,
        skill_gauge_top_row: 0,
        skill_gauge_bottom_row: 0,
        progress_gauge_top_row: 0,
        progress_gauge_bottom_row: 0,
        debug_skill_strip,
        debug_progress_strip,
        skill_bar_top_row: 0,
        skill_bar_bottom_row: 0,
        skill_dot_row: 0,
        progress_fill_row: 0,
        analysis_ok: false,
    };

    // Normalize V to peak brightness within non-border pixels.
    normalize_profile_brightness(&mut bar_profile);
    normalize_profile_brightness(&mut prog_profile);

    // --- Progress bar analysis (always runs, no gates) ---
    if !prog_profile.is_empty() {
        let progress_result = analyze_progress_bar(&prog_profile, progress_image.height());
        let pg_top = progress_result.gauge_top as f32;
        let pg_bot = progress_result.gauge_bottom as f32;
        let pg_h = pg_bot - pg_top;
        result.progress_fill = if pg_h > 1.0 {
            progress_result.filled_rows as f32 / pg_h
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        result.progress_gauge_top_row = progress_result.gauge_top;
        result.progress_gauge_bottom_row = progress_result.gauge_bottom;
        result.progress_fill_row = progress_result.fill_boundary_row;
    }

    // --- Skill bar analysis ---
    if bar_profile.len() >= 8 {
        if let Some(skill_result) = analyze_skill_bar(&bar_profile, bar_h) {
            let sg_top = skill_result.gauge_top as f32;
            let sg_bot = skill_result.gauge_bottom as f32;
            let gauge_h = sg_bot - sg_top;
            if gauge_h >= 2.0 {
                let row_to_norm = |row: f32| -> f32 { 1.0 - (row - sg_top) / gauge_h };
                let bar_top = row_to_norm(skill_result.bar_top_row as f32).clamp(0.0, 1.0);
                let bar_bottom = row_to_norm(skill_result.bar_bottom_row as f32).clamp(0.0, 1.0);

                result.player_bar_top = bar_top;
                result.player_bar_center = (bar_top + bar_bottom) / 2.0;
                result.player_bar_bottom = bar_bottom;
                result.fish_dot_position =
                    row_to_norm(skill_result.dot_row as f32).clamp(0.0, 1.0);
                result.fish_dot_color = skill_result.dot_color;
                result.skill_gauge_top_row = skill_result.gauge_top;
                result.skill_gauge_bottom_row = skill_result.gauge_bottom;
                result.skill_bar_top_row = skill_result.bar_top_row;
                result.skill_bar_bottom_row = skill_result.bar_bottom_row;
                result.skill_dot_row = skill_result.dot_row;
                result.analysis_ok = true;
            }
        }
    }

    result
}

// ---------------------------------------------------------------------------
// HSV column scan helpers
// ---------------------------------------------------------------------------

/// Per-row HSV + original RGB from averaging a central column strip.
#[derive(Clone, Copy)]
struct HsvRow {
    h: f32,  // 0..360
    s: f32,  // 0..1
    v: f32,  // 0..1
    r: u8,
    g: u8,
    b: u8,
}

/// Average the central `strip_width` columns of an RGB image to produce
/// a 1D per-row RGB profile, then convert each to HSV.
fn column_strip_hsv(img: &image::RgbImage, strip_width: u32) -> Vec<HsvRow> {
    let w = img.width();
    let h = img.height();
    let half = strip_width / 2;
    let center = w / 2;
    let col_start = center.saturating_sub(half);
    let col_end = (center + half + 1).min(w);
    let n_cols = (col_end - col_start) as f32;

    (0..h)
        .map(|y| {
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            for x in col_start..col_end {
                let p = img.get_pixel(x, y);
                sr += p[0] as f32;
                sg += p[1] as f32;
                sb += p[2] as f32;
            }
            let r = (sr / n_cols).round() as u8;
            let g = (sg / n_cols).round() as u8;
            let b = (sb / n_cols).round() as u8;
            let (h, s, v) = rgb_to_hsv(r, g, b);
            HsvRow { h, s, v, r, g, b }
        })
        .collect()
}

/// Normalize the V (brightness) channel of an HSV profile so that the
/// brightest non-border pixel maps to V=1.0. This compensates for overall
/// scene dimming (e.g. night-time shaders) while preserving hue and
/// saturation relationships.
fn normalize_profile_brightness(profile: &mut [HsvRow]) {
    const BORDER_V: f32 = 0.08;

    let peak_v = profile
        .iter()
        .filter(|px| px.v > BORDER_V)
        .map(|px| px.v)
        .fold(0.0f32, f32::max);

    if peak_v < 0.05 {
        return; // entirely dark — nothing to normalize
    }

    let scale = 1.0 / peak_v;
    for px in profile.iter_mut() {
        if px.v > BORDER_V {
            px.v = (px.v * scale).min(1.0);
        }
    }
}

/// Convert RGB [0,255] to HSV where H [0,360), S [0,1], V [0,1].
fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let v = max;
    let s = if max > 0.0 { delta / max } else { 0.0 };

    let h = if delta < 1e-6 {
        0.0
    } else if (max - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / delta) % 6.0)
    } else if (max - gf).abs() < 1e-6 {
        60.0 * ((bf - rf) / delta + 2.0)
    } else {
        60.0 * ((rf - gf) / delta + 4.0)
    };

    let h = if h < 0.0 { h + 360.0 } else { h };
    (h, s, v)
}

/// Result of skill bar column analysis.
struct SkillBarResult {
    gauge_top: u32,
    gauge_bottom: u32,
    bar_top_row: u32,
    bar_bottom_row: u32,
    dot_row: u32,
    dot_color: [u8; 3],
}

/// Result of progress bar column analysis.
struct ProgressBarResult {
    gauge_top: u32,
    gauge_bottom: u32,
    filled_rows: u32,
    /// Row where green fill begins (scanning from bottom up).
    fill_boundary_row: u32,
}

/// Classify a pixel row as a color category for the skill bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkillPixel {
    Border,     // black warp border (V < threshold)
    Blue,       // gauge background
    White,      // player bar
    Other,      // fish dot or unclassified
}

fn classify_skill_pixel(px: &HsvRow) -> SkillPixel {
    // Warp border: very dark
    if px.v < 0.08 {
        return SkillPixel::Border;
    }
    // White: low saturation, high value
    if px.s < 0.20 && px.v > 0.65 {
        return SkillPixel::White;
    }
    // Blue: hue in blue range, moderate+ saturation
    if px.h >= 180.0 && px.h <= 270.0 && px.s > 0.25 {
        return SkillPixel::Blue;
    }
    SkillPixel::Other
}

/// Analyze the skill bar column profile to find gauge bounds, player bar,
/// and fish dot.
fn analyze_skill_bar(profile: &[HsvRow], _height: u32) -> Option<SkillBarResult> {
    if profile.len() < 8 {
        return None;
    }

    let classes: Vec<SkillPixel> = profile.iter().map(classify_skill_pixel).collect();

    // Find gauge bounds: first and last Blue row.
    // The gauge is the blue region; anything outside is warp border.
    let gauge_top = classes.iter().position(|c| *c == SkillPixel::Blue)?;
    let gauge_bottom = classes.len() - 1 - classes.iter().rev().position(|c| *c == SkillPixel::Blue)?;

    if gauge_bottom <= gauge_top + 2 {
        return None;
    }

    // Find player bar: contiguous White region within gauge bounds.
    // If bar extends beyond gauge, it will appear as White outside gauge — that's fine,
    // we still report it (and the caller clamps to [0,1]).
    let mut bar_top = None;
    let mut bar_bottom = None;
    for i in 0..classes.len() {
        if classes[i] == SkillPixel::White {
            if bar_top.is_none() {
                bar_top = Some(i);
            }
            bar_bottom = Some(i);
        }
    }

    let bar_top_row = bar_top.unwrap_or(gauge_top) as u32;
    let bar_bottom_row = bar_bottom.unwrap_or(gauge_bottom) as u32;

    // Find fish dot: look for `Other`-classified pixels (the fish sprite
    // is typically purple/magenta, which doesn't classify as Blue or White).
    // Only fall back to highest-V among Blue pixels if no Other pixels found.
    let mut best_dot_row = (gauge_top + gauge_bottom) / 2; // fallback: center
    let mut best_dot_v = -1.0f32;
    let mut dot_color = [0u8; 3];

    // Phase 1: prefer Other pixels (fish sprite color).
    for i in gauge_top..=gauge_bottom {
        if classes[i] == SkillPixel::Other && profile[i].v > best_dot_v {
            best_dot_v = profile[i].v;
            best_dot_row = i;
            dot_color = [profile[i].r, profile[i].g, profile[i].b];
        }
    }

    // Phase 2: if no Other pixels found, look for the most saturated
    // non-white, non-border pixel (anti-aliased fish edges might classify
    // as Blue but still have distinct saturation).
    if best_dot_v < 0.0 {
        let mut best_sat = -1.0f32;
        for i in gauge_top..=gauge_bottom {
            if classes[i] == SkillPixel::White || classes[i] == SkillPixel::Border {
                continue;
            }
            if profile[i].s > best_sat {
                best_sat = profile[i].s;
                best_dot_row = i;
                dot_color = [profile[i].r, profile[i].g, profile[i].b];
            }
        }
    }

    Some(SkillBarResult {
        gauge_top: gauge_top as u32,
        gauge_bottom: gauge_bottom as u32,
        bar_top_row,
        bar_bottom_row,
        dot_row: best_dot_row as u32,
        dot_color,
    })
}

/// Classify a pixel row for the progress bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgressPixel {
    Border, // black warp border
    Grey,   // unfilled gauge region
    Green,  // filled gauge region
}

fn classify_progress_pixel(px: &HsvRow) -> ProgressPixel {
    // Green fill: hue 75°–140°, saturation >= 5%
    if px.h >= 75.0 && px.h <= 140.0 && px.s > 0.05 {
        return ProgressPixel::Green;
    }
    // Everything else is unfilled
    ProgressPixel::Grey
}

/// Analyze the progress bar column profile to find fill level.
/// Gauge bounds are the full quad extent (no border detection).
fn analyze_progress_bar(profile: &[HsvRow], _height: u32) -> ProgressBarResult {
    if profile.is_empty() {
        return ProgressBarResult {
            gauge_top: 0,
            gauge_bottom: 0,
            filled_rows: 0,
            fill_boundary_row: 0,
        };
    }

    let gauge_top = 0usize;
    let gauge_bottom = profile.len() - 1;

    let classes: Vec<ProgressPixel> = profile.iter().map(classify_progress_pixel).collect();

    // Find the highest (topmost) green row — that's the fill level.
    let highest_green = classes
        .iter()
        .position(|c| *c == ProgressPixel::Green);

    let (filled_rows, fill_boundary_row) = if let Some(top_green) = highest_green {
        let rows = (gauge_bottom - top_green + 1) as u32;
        (rows, top_green as u32)
    } else {
        (0, gauge_bottom as u32)
    };

    ProgressBarResult {
        gauge_top: gauge_top as u32,
        gauge_bottom: gauge_bottom as u32,
        filled_rows,
        fill_boundary_row,
    }
}

/// Simple flood-fill connected component analysis on a binary image.
/// Returns a list of components, each being a list of (x, y) pixel coords.
fn find_connected_components(binary: &image::GrayImage) -> Vec<Vec<(u32, u32)>> {
    let w = binary.width();
    let h = binary.height();
    let mut visited = vec![false; (w * h) as usize];
    let mut components = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if visited[idx] || binary.get_pixel(x, y).0[0] == 0 {
                continue;
            }
            // BFS flood fill.
            let mut component = Vec::new();
            let mut queue = std::collections::VecDeque::new();
            queue.push_back((x, y));
            visited[idx] = true;
            while let Some((cx, cy)) = queue.pop_front() {
                component.push((cx, cy));
                for &(dx, dy) in &[(-1i32, 0), (1, 0), (0, -1i32), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let nx = nx as u32;
                    let ny = ny as u32;
                    let ni = (ny * w + nx) as usize;
                    if !visited[ni] && binary.get_pixel(nx, ny).0[0] > 0 {
                        visited[ni] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
            components.push(component);
        }
    }

    components
}

/// Bounding box of a set of pixel coordinates: (min_x, max_x, min_y, max_y).
fn bounding_box(pixels: &[(u32, u32)]) -> (u32, u32, u32, u32) {
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;
    for &(x, y) in pixels {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (min_x, max_x, min_y, max_y)
}


// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_douglas_peucker_line() {
        // A straight line should simplify to just endpoints.
        let line: Vec<Point2<f32>> = (0..10)
            .map(|i| Point2::new(i as f32, i as f32))
            .collect();
        let simplified = approximate_polygon(&line, 0.5);
        assert_eq!(simplified.len(), 2);
    }

    #[test]
    fn test_douglas_peucker_square() {
        let square = vec![
            Point2::new(0.0, 0.0),
            Point2::new(5.0, 0.0),
            Point2::new(5.0, 1.0),
            Point2::new(5.0, 2.0),
            Point2::new(5.0, 5.0),
            Point2::new(0.0, 5.0),
        ];
        let simplified = approximate_polygon(&square, 0.5);
        assert_eq!(simplified.len(), 4);
    }

    #[test]
    fn test_shoelace_area() {
        let square = vec![
            Point2::new(0.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(10.0, 10.0),
            Point2::new(0.0, 10.0),
        ];
        let area = shoelace_area(&square);
        assert!((area - 100.0).abs() < 0.01);
    }

    #[test]
    fn test_convexity() {
        let convex = vec![
            Point2::new(0.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(10.0, 10.0),
            Point2::new(0.0, 10.0),
        ];
        assert!(is_convex(&convex));

        let concave = vec![
            Point2::new(0.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(5.0, 2.0), // indent
            Point2::new(0.0, 10.0),
        ];
        assert!(!is_convex(&concave));
    }

    #[test]
    fn test_order_corners() {
        // Scrambled corners of a rectangle.
        let pts = vec![
            Point2::new(10.0, 10.0), // BR
            Point2::new(0.0, 0.0),   // TL
            Point2::new(0.0, 10.0),  // BL
            Point2::new(10.0, 0.0),  // TR
        ];
        let ordered = order_corners(&pts);
        // TL should have smallest x+y, etc.
        assert!(ordered[0].x < ordered[1].x); // TL.x < TR.x
        assert!(ordered[0].y < ordered[3].y); // TL.y < BL.y
    }

    #[test]
    fn test_find_quadrilaterals_elongated_bar() {
        // An elongated rectangle: 100x10 pixels.
        let contours = vec![vec![
            Point2::new(0.0, 0.0),
            Point2::new(100.0, 0.0),
            Point2::new(100.0, 10.0),
            Point2::new(0.0, 10.0),
        ]];
        let quads = find_quadrilaterals(&contours, 100.0, 5.0, 20.0);
        assert_eq!(quads.len(), 1);
        assert!((quads[0].area - 1000.0).abs() < 1.0);
        assert!(quads[0].aspect_ratio >= 5.0);
    }

    #[test]
    fn test_parallel_pair_detection() {
        // Two parallel horizontal bars side by side.
        let contours = vec![
            vec![
                Point2::new(0.0, 0.0),
                Point2::new(100.0, 0.0),
                Point2::new(100.0, 12.0),
                Point2::new(0.0, 12.0),
            ],
            vec![
                Point2::new(0.0, 20.0),
                Point2::new(100.0, 20.0),
                Point2::new(100.0, 28.0),
                Point2::new(0.0, 28.0),
            ],
        ];
        let quads = find_quadrilaterals(&contours, 100.0, 5.0, 20.0);
        assert_eq!(quads.len(), 2);
        let pairs = find_parallel_pairs(&quads, 10.0, 0.2);
        assert_eq!(pairs.len(), 1);
        // Wider one should be skill_bar.
        assert!(pairs[0].skill_bar.short_axis_length() >= pairs[0].progress_bar.short_axis_length());
    }

    #[test]
    fn test_rgb_to_hsv_red() {
        let (h, s, v) = rgb_to_hsv(255, 0, 0);
        assert!((h - 0.0).abs() < 1.0);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_green() {
        let (h, s, v) = rgb_to_hsv(0, 255, 0);
        assert!((h - 120.0).abs() < 1.0);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_blue() {
        let (h, s, v) = rgb_to_hsv(0, 0, 255);
        assert!((h - 240.0).abs() < 1.0);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_white() {
        let (_h, s, v) = rgb_to_hsv(255, 255, 255);
        assert!(s < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_classify_skill_pixel() {
        // Black border
        assert_eq!(classify_skill_pixel(&HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }), SkillPixel::Border);
        // White player bar
        assert_eq!(classify_skill_pixel(&HsvRow { h: 0.0, s: 0.05, v: 0.9, r: 230, g: 230, b: 230 }), SkillPixel::White);
        // Blue gauge background
        assert_eq!(classify_skill_pixel(&HsvRow { h: 220.0, s: 0.7, v: 0.5, r: 38, g: 64, b: 128 }), SkillPixel::Blue);
        // Fish dot (other)
        assert_eq!(classify_skill_pixel(&HsvRow { h: 30.0, s: 0.8, v: 0.9, r: 230, g: 138, b: 46 }), SkillPixel::Other);
    }

    #[test]
    fn test_classify_progress_pixel() {
        // Black border
        assert_eq!(classify_progress_pixel(&HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }), ProgressPixel::Border);
        // Green filled
        assert_eq!(classify_progress_pixel(&HsvRow { h: 120.0, s: 0.8, v: 0.7, r: 36, g: 179, b: 36 }), ProgressPixel::Green);
        // Grey unfilled
        assert_eq!(classify_progress_pixel(&HsvRow { h: 0.0, s: 0.05, v: 0.3, r: 77, g: 77, b: 77 }), ProgressPixel::Grey);
    }

    #[test]
    fn test_analyze_skill_bar_synthetic() {
        // Build a synthetic skill bar profile: border, blue, white, blue, border
        let mut profile = Vec::new();
        // 5 rows border
        for _ in 0..5 { profile.push(HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }); }
        // 30 rows blue (gauge top)
        for _ in 0..30 { profile.push(HsvRow { h: 220.0, s: 0.7, v: 0.5, r: 38, g: 64, b: 128 }); }
        // 1 row fish dot (orange)
        profile.push(HsvRow { h: 30.0, s: 0.9, v: 0.95, r: 242, g: 145, b: 24 });
        // 19 rows blue
        for _ in 0..19 { profile.push(HsvRow { h: 220.0, s: 0.7, v: 0.5, r: 38, g: 64, b: 128 }); }
        // 40 rows white (player bar)
        for _ in 0..40 { profile.push(HsvRow { h: 0.0, s: 0.03, v: 0.95, r: 242, g: 242, b: 242 }); }
        // 30 rows blue (gauge bottom)
        for _ in 0..30 { profile.push(HsvRow { h: 220.0, s: 0.7, v: 0.5, r: 38, g: 64, b: 128 }); }
        // 5 rows border
        for _ in 0..5 { profile.push(HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }); }

        let result = analyze_skill_bar(&profile, profile.len() as u32).unwrap();
        assert_eq!(result.gauge_top, 5);
        assert_eq!(result.gauge_bottom, profile.len() as u32 - 6);
        assert_eq!(result.bar_top_row, 55); // first white row
        assert_eq!(result.bar_bottom_row, 94); // last white row
        assert_eq!(result.dot_row, 35); // the orange row
        assert_eq!(result.dot_color, [242, 145, 24]);
    }

    #[test]
    fn test_analyze_progress_bar_half_filled() {
        let mut profile = Vec::new();
        // 5 rows border
        for _ in 0..5 { profile.push(HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }); }
        // 45 rows grey (unfilled top)
        for _ in 0..45 { profile.push(HsvRow { h: 0.0, s: 0.05, v: 0.3, r: 77, g: 77, b: 77 }); }
        // 45 rows green (filled bottom)
        for _ in 0..45 { profile.push(HsvRow { h: 120.0, s: 0.8, v: 0.7, r: 36, g: 179, b: 36 }); }
        // 5 rows border
        for _ in 0..5 { profile.push(HsvRow { h: 0.0, s: 0.0, v: 0.0, r: 0, g: 0, b: 0 }); }

        let result = analyze_progress_bar(&profile, profile.len() as u32);
        assert_eq!(result.gauge_top, 5);
        assert_eq!(result.gauge_bottom, 94);
        assert_eq!(result.filled_rows, 45);
        let fill = result.filled_rows as f32 / (result.gauge_bottom - result.gauge_top) as f32;
        assert!((fill - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_connected_components() {
        let mut img = image::GrayImage::new(10, 10);
        // Two separate blobs.
        img.put_pixel(1, 1, image::Luma([255u8]));
        img.put_pixel(1, 2, image::Luma([255u8]));
        img.put_pixel(8, 8, image::Luma([255u8]));
        let comps = find_connected_components(&img);
        assert_eq!(comps.len(), 2);
    }

    #[test]
    fn test_perpendicular_distance() {
        let a = Point2::new(0.0, 0.0);
        let b = Point2::new(10.0, 0.0);
        let p = Point2::new(5.0, 5.0);
        let d = perpendicular_distance(&p, &a, &b);
        assert!((d - 5.0).abs() < 0.01);
    }
}
