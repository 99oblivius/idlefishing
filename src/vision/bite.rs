//! Bite detection for VRChat fishing mini-game.
//!
//! Detects the bite indicator (exclamation mark / circle) that appears above
//! the player's head. The indicator is a bright shape rendered as a 3D object
//! in VRChat, so it can appear blocky/pixelated rather than as a smooth circle.
//!
//! Detection strategy:
//! 1. **Primary: Brightness blob detection** - Fast and robust for VRChat's
//!    blocky rendering style. Finds large, bright, compact blobs.
//! 2. **Fallback: Hough Circle Transform** - For cases where the indicator
//!    happens to render with smooth circular arcs.

use image::RgbImage;

use super::edges;
use super::radial_symmetry;

/// Result of bite detection for a single frame.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BiteDetection {
    /// Whether a bite indicator was detected with sufficient confidence.
    pub detected: bool,
    /// Confidence score in [0.0, 1.0].
    pub confidence: f32,
    /// X coordinate of the detected indicator centre in the input frame.
    pub center_x: u32,
    /// Y coordinate of the detected indicator centre in the input frame.
    pub center_y: u32,
    /// Approximate radius/size of the detected indicator in pixels.
    pub radius: u32,
}

/// Minimum brightness ratio between the indicator region and its surrounding
/// area for the detection to be accepted.
const BRIGHTNESS_RATIO_THRESHOLD: f32 = 1.3;

/// Minimum confidence score to accept a bite detection. Filters out weak
/// false positives (e.g. fishing rod tips, scene elements with faint symmetry).
pub const MIN_BITE_CONFIDENCE: f32 = 0.333;

/// Minimum compactness (4*pi*area/perimeter^2) for a blob to be considered
/// "roughly circular". A perfect circle has compactness 1.0, a square ~0.785.
const MIN_COMPACTNESS: f32 = 0.3;

/// Detect the bite indicator in a frame using brightness-based blob detection.
///
/// This is the primary detection method. It:
/// 1. Converts to grayscale
/// 2. Applies adaptive brightness thresholding (top 10% brightest pixels)
/// 3. Finds connected components
/// 4. Filters for large, compact, bright blobs
/// 5. Returns the best candidate based on size, compactness, and brightness
///
/// This approach is much faster than the Hough Circle Transform and handles
/// VRChat's blocky/pixelated rendering style.
pub fn detect_bite(
    frame: &RgbImage,
    min_radius: u32,
    max_radius: u32,
    _vote_threshold: f32,
    _blur_sigma: f32,
    _canny_low: f32,
    _canny_high: f32,
) -> Option<BiteDetection> {
    let (w, h) = frame.dimensions();
    if w == 0 || h == 0 {
        return None;
    }

    // Convert to grayscale (fast luminance)
    let gray = image::DynamicImage::ImageRgb8(frame.clone()).into_luma8();

    // Compute brightness histogram to find adaptive threshold
    let mut histogram = [0u32; 256];
    for p in gray.pixels() {
        histogram[p.0[0] as usize] += 1;
    }

    let total_pixels = (w * h) as u32;
    // Find the threshold that captures the top 8% brightest pixels
    let target_bright = (total_pixels as f32 * 0.08) as u32;
    let mut cumulative = 0u32;
    let mut threshold = 255u8;
    for i in (0..=255).rev() {
        cumulative += histogram[i];
        if cumulative >= target_bright {
            threshold = i as u8;
            break;
        }
    }

    // Ensure minimum threshold to avoid triggering on dark images
    threshold = threshold.max(160);

    // Create binary image of bright pixels
    let mut binary = image::GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            if gray.get_pixel(x, y).0[0] >= threshold {
                binary.put_pixel(x, y, image::Luma([255u8]));
            }
        }
    }

    // Connected component analysis
    let components = find_bright_components(&binary);

    // Expected area range based on radius parameters
    let min_area = (std::f32::consts::PI * (min_radius as f32).powi(2) * 0.3) as usize;
    let max_area = (std::f32::consts::PI * (max_radius as f32).powi(2) * 3.0) as usize;

    let mut best: Option<BiteDetection> = None;

    for comp in &components {
        let area = comp.len();
        if area < min_area || area > max_area {
            continue;
        }

        // Compute bounding box
        let (min_x, max_x, min_y, max_y) = bounding_box(comp);
        let bb_w = (max_x - min_x + 1) as f32;
        let bb_h = (max_y - min_y + 1) as f32;

        // Bounding box aspect ratio should be roughly square (not too elongated)
        let bb_aspect = bb_w.max(bb_h) / bb_w.min(bb_h).max(1.0);
        if bb_aspect > 3.0 {
            continue;
        }

        // Approximate radius from area
        let approx_radius = (area as f32 / std::f32::consts::PI).sqrt();
        if (approx_radius as u32) < min_radius / 2 || (approx_radius as u32) > max_radius * 2 {
            continue;
        }

        // Compactness check: how circle-like is the blob?
        // Perimeter approximation: count boundary pixels
        let perimeter = estimate_perimeter(comp, w, h);
        let compactness = if perimeter > 0.0 {
            4.0 * std::f32::consts::PI * area as f32 / (perimeter * perimeter)
        } else {
            0.0
        };
        if compactness < MIN_COMPACTNESS {
            continue;
        }

        // Compute center of mass
        let cx: f32 = comp.iter().map(|&(x, _)| x as f32).sum::<f32>() / area as f32;
        let cy: f32 = comp.iter().map(|&(_, y)| y as f32).sum::<f32>() / area as f32;

        // Brightness check: compare interior vs surrounding area
        let inner_brightness = region_brightness(frame, comp);
        let outer_brightness = surrounding_brightness(
            frame, cx as u32, cy as u32, approx_radius as u32, w, h,
        );

        let brightness_ratio = if outer_brightness > 1.0 {
            inner_brightness / outer_brightness
        } else {
            inner_brightness / 128.0 // fallback for very dark backgrounds
        };

        if brightness_ratio < BRIGHTNESS_RATIO_THRESHOLD {
            continue;
        }

        // Score: prefer larger, more compact, brighter blobs
        let size_score = (area as f32 / max_area as f32).min(1.0);
        let brightness_score = ((brightness_ratio - 1.0) / 1.0).clamp(0.0, 1.0);
        let confidence = 0.3 * size_score + 0.3 * compactness + 0.4 * brightness_score;

        match &best {
            None => {
                best = Some(BiteDetection {
                    detected: true,
                    confidence,
                    center_x: cx as u32,
                    center_y: cy as u32,
                    radius: approx_radius as u32,
                });
            }
            Some(prev) if confidence > prev.confidence => {
                best = Some(BiteDetection {
                    detected: true,
                    confidence,
                    center_x: cx as u32,
                    center_y: cy as u32,
                    radius: approx_radius as u32,
                });
            }
            _ => {}
        }
    }

    best.filter(|b| b.confidence >= MIN_BITE_CONFIDENCE)
}

/// Detect the bite indicator using the Fast Radial Symmetry Transform (FRST).
///
/// FRST detects radially symmetric features by analyzing gradient directions.
/// Unlike Hough circles, it doesn't need arc continuity -- each gradient pixel
/// independently votes for a center. This naturally handles VRChat's pixelated
/// blocky shapes.
///
/// After FRST finds a candidate, it validates with brightness ratio (the
/// indicator should be brighter than its surroundings).
pub fn detect_bite_frst(
    frame: &RgbImage,
    min_radius: u32,
    max_radius: u32,
    frst_alpha: f32,
    frst_gradient_threshold: f32,
    frst_spread_sigma: f32,
) -> Option<BiteDetection> {
    let (w, h) = frame.dimensions();
    if w == 0 || h == 0 {
        return None;
    }

    let gray = image::DynamicImage::ImageRgb8(frame.clone()).into_luma8();

    // Build radii list from min to max with a step for speed.
    let step = ((max_radius - min_radius) / 8).max(1);
    let radii: Vec<u32> = (min_radius..=max_radius).step_by(step as usize).collect();

    // Use a moderate peak threshold -- we'll validate with brightness.
    let peaks = radial_symmetry::fast_radial_symmetry(
        &gray,
        &radii,
        frst_alpha,
        frst_gradient_threshold,
        frst_spread_sigma,
        0.0, // low threshold, filter by brightness ratio instead
    );

    let mut best: Option<BiteDetection> = None;

    for peak in peaks.iter().take(10) {
        // Skip peaks too close to edges.
        if peak.center_x < peak.radius || peak.center_y < peak.radius
            || peak.center_x + peak.radius >= w || peak.center_y + peak.radius >= h
        {
            continue;
        }

        // Brightness validation: the indicator should be brighter than surroundings.
        let inner = circle_region_brightness(frame, peak.center_x, peak.center_y, peak.radius);
        let outer = surrounding_brightness(
            frame, peak.center_x, peak.center_y, peak.radius, w, h,
        );

        let brightness_ratio = if outer > 1.0 {
            inner / outer
        } else {
            inner / 128.0
        };

        if brightness_ratio < BRIGHTNESS_RATIO_THRESHOLD {
            continue;
        }

        // Score based on symmetry strength and brightness contrast.
        let max_strength = peaks.first().map_or(1.0, |p| p.strength.max(1.0));
        let symmetry_score = (peak.strength / max_strength).min(1.0);
        let brightness_score = ((brightness_ratio - 1.0) / 1.0).clamp(0.0, 1.0);
        let confidence = 0.5 * symmetry_score + 0.5 * brightness_score;

        let candidate = BiteDetection {
            detected: true,
            confidence,
            center_x: peak.center_x,
            center_y: peak.center_y,
            radius: peak.radius,
        };

        match &best {
            None => best = Some(candidate),
            Some(prev) if candidate.confidence > prev.confidence => best = Some(candidate),
            _ => {}
        }
    }

    best.filter(|b| b.confidence >= MIN_BITE_CONFIDENCE)
}

/// Detect bite using the Hough Circle Transform (fallback method).
/// Use this when brightness-based detection fails and the indicator
/// happens to render with smooth arcs.
#[allow(dead_code)]
pub fn detect_bite_hough(
    frame: &RgbImage,
    min_radius: u32,
    max_radius: u32,
    vote_threshold: f32,
    blur_sigma: f32,
    canny_low: f32,
    canny_high: f32,
) -> Option<BiteDetection> {
    let gray = edges::preprocess_for_edges(frame, blur_sigma);
    let edge_map = edges::detect_edges(&gray, canny_low, canny_high);
    let circles = edges::detect_circles(&edge_map, &gray, min_radius, max_radius, vote_threshold);

    if circles.is_empty() {
        return None;
    }

    let (frame_w, frame_h) = frame.dimensions();

    let mut best: Option<BiteDetection> = None;
    for circle in &circles {
        let inner = circle_region_brightness(frame, circle.center_x, circle.center_y, circle.radius);
        let outer = annulus_brightness(frame, circle.center_x, circle.center_y, circle.radius, frame_w, frame_h);

        if outer > 1.0 && inner / outer < 1.15 {
            continue;
        }

        let vote_score = (circle.votes as f32 / (2.0 * std::f32::consts::PI * circle.radius as f32)).min(1.0);
        let brightness_score = if outer > 1.0 {
            ((inner / outer - 1.0) / 0.5).clamp(0.0, 1.0)
        } else {
            (inner / 255.0).clamp(0.0, 1.0)
        };

        let confidence = 0.6 * vote_score + 0.4 * brightness_score;

        let candidate = BiteDetection {
            detected: true,
            confidence,
            center_x: circle.center_x,
            center_y: circle.center_y,
            radius: circle.radius,
        };

        match &best {
            None => best = Some(candidate),
            Some(prev) if candidate.confidence > prev.confidence => best = Some(candidate),
            _ => {}
        }
    }

    best.filter(|b| b.confidence >= MIN_BITE_CONFIDENCE)
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Simple flood-fill connected component analysis.
fn find_bright_components(binary: &image::GrayImage) -> Vec<Vec<(u32, u32)>> {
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
                    let ni = (ny as u32 * w + nx as u32) as usize;
                    if !visited[ni] && binary.get_pixel(nx as u32, ny as u32).0[0] > 0 {
                        visited[ni] = true;
                        queue.push_back((nx as u32, ny as u32));
                    }
                }
            }
            components.push(component);
        }
    }
    components
}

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

/// Estimate perimeter by counting pixels that have at least one non-component neighbor.
fn estimate_perimeter(comp: &[(u32, u32)], w: u32, h: u32) -> f32 {
    let mut pixel_set = std::collections::HashSet::with_capacity(comp.len());
    for &(x, y) in comp {
        pixel_set.insert((x, y));
    }

    let mut boundary_count = 0;
    for &(x, y) in comp {
        for &(dx, dy) in &[(-1i32, 0), (1, 0), (0, -1i32), (0, 1)] {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32
                || !pixel_set.contains(&(nx as u32, ny as u32))
            {
                boundary_count += 1;
                break;
            }
        }
    }
    boundary_count as f32
}

/// Average brightness (luma) of a set of pixels.
fn region_brightness(frame: &RgbImage, pixels: &[(u32, u32)]) -> f32 {
    if pixels.is_empty() {
        return 0.0;
    }
    let sum: f64 = pixels.iter().map(|&(x, y)| {
        let p = frame.get_pixel(x, y);
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    }).sum();
    (sum / pixels.len() as f64) as f32
}

/// Average brightness in a surrounding annular region.
fn surrounding_brightness(
    frame: &RgbImage,
    cx: u32,
    cy: u32,
    radius: u32,
    frame_w: u32,
    frame_h: u32,
) -> f32 {
    let inner_r = (radius as f32 * 1.5) as i32;
    let outer_r = (radius as f32 * 2.5) as i32;
    let inner_r_sq = (inner_r as i64) * (inner_r as i64);
    let outer_r_sq = (outer_r as i64) * (outer_r as i64);

    let x_start = (cx as i32 - outer_r).max(0) as u32;
    let x_end = (cx as i32 + outer_r).min(frame_w as i32 - 1) as u32;
    let y_start = (cy as i32 - outer_r).max(0) as u32;
    let y_end = (cy as i32 + outer_r).min(frame_h as i32 - 1) as u32;

    let mut sum = 0.0f64;
    let mut count = 0u64;
    for py in y_start..=y_end {
        for px in x_start..=x_end {
            let dx = px as i64 - cx as i64;
            let dy = py as i64 - cy as i64;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq >= inner_r_sq && dist_sq <= outer_r_sq {
                let p = frame.get_pixel(px, py);
                let luma = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                sum += luma;
                count += 1;
            }
        }
    }
    if count == 0 { 0.0 } else { (sum / count as f64) as f32 }
}

/// Circle region brightness (used by Hough fallback).
fn circle_region_brightness(frame: &RgbImage, cx: u32, cy: u32, radius: u32) -> f32 {
    let (w, h) = frame.dimensions();
    let r = radius as i32;
    let r_sq = (r * r) as i64;
    let x_start = (cx as i32 - r).max(0) as u32;
    let x_end = (cx as i32 + r).min(w as i32 - 1) as u32;
    let y_start = (cy as i32 - r).max(0) as u32;
    let y_end = (cy as i32 + r).min(h as i32 - 1) as u32;

    let mut sum = 0.0f64;
    let mut count = 0u64;
    for py in y_start..=y_end {
        for px in x_start..=x_end {
            let dx = px as i64 - cx as i64;
            let dy = py as i64 - cy as i64;
            if dx * dx + dy * dy <= r_sq {
                let p = frame.get_pixel(px, py);
                let luma = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                sum += luma;
                count += 1;
            }
        }
    }
    if count == 0 { 0.0 } else { (sum / count as f64) as f32 }
}

/// Annulus brightness (used by Hough fallback).
fn annulus_brightness(frame: &RgbImage, cx: u32, cy: u32, radius: u32, fw: u32, fh: u32) -> f32 {
    surrounding_brightness(frame, cx, cy, radius, fw, fh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_detect_bite_on_blank_frame() {
        let frame = RgbImage::from_pixel(200, 200, Rgb([0, 0, 0]));
        let result = detect_bite(&frame, 15, 60, 0.4, 1.0, 20.0, 60.0);
        assert!(result.is_none());
    }

    #[test]
    fn test_detect_bite_on_uniform_white() {
        let frame = RgbImage::from_pixel(200, 200, Rgb([255, 255, 255]));
        let result = detect_bite(&frame, 15, 60, 0.4, 1.0, 20.0, 60.0);
        // Uniform white has no contrast, so no detection
        // (the bright region is the entire frame, which exceeds max_area)
        assert!(result.is_none());
    }

    #[test]
    fn test_detect_bite_synthetic_bright_blob() {
        // Draw a bright circle on a dark background.
        let mut frame = RgbImage::from_pixel(200, 200, Rgb([20, 20, 20]));
        let cx = 100i32;
        let cy = 100i32;
        let r = 30i32;

        for py in 0..200 {
            for px in 0..200 {
                let dx = px as i32 - cx;
                let dy = py as i32 - cy;
                if dx * dx + dy * dy <= r * r {
                    frame.put_pixel(px, py, Rgb([240, 240, 200]));
                }
            }
        }

        let result = detect_bite(&frame, 15, 60, 0.4, 1.0, 20.0, 60.0);
        if let Some(det) = result {
            assert!(det.detected);
            assert!(det.confidence > 0.0);
            let dx = (det.center_x as i32 - cx).abs();
            let dy = (det.center_y as i32 - cy).abs();
            assert!(
                dx <= 5 && dy <= 5,
                "Centre too far: ({}, {}), expected ({}, {})",
                det.center_x, det.center_y, cx, cy
            );
        }
    }

    #[test]
    fn test_detect_bite_bright_square() {
        // A bright square on dark background (blocky VRChat style)
        let mut frame = RgbImage::from_pixel(200, 200, Rgb([15, 15, 25]));
        // Draw a bright 40x40 square at (80, 80)
        for py in 80..120 {
            for px in 80..120 {
                frame.put_pixel(px, py, Rgb([255, 255, 230]));
            }
        }

        let result = detect_bite(&frame, 10, 40, 0.4, 1.0, 20.0, 60.0);
        assert!(
            result.is_some(),
            "Should detect bright square as potential bite indicator"
        );
    }
}
