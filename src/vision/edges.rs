//! Canny edge detection and Hough Circle Transform.
//!
//! Provides the low-level vision primitives used by the fishing bot's detection
//! pipeline: edge extraction, gradient computation, and circle detection via
//! a gradient-directed Hough accumulator.

use image::{GrayImage, Luma, RgbImage};

// ---------------------------------------------------------------------------
// Preprocessing
// ---------------------------------------------------------------------------

/// Convert an RGB frame to grayscale and apply Gaussian blur for noise
/// reduction before edge detection.
pub fn preprocess_for_edges(frame: &RgbImage, blur_sigma: f32) -> GrayImage {
    let gray = image::DynamicImage::ImageRgb8(frame.clone()).into_luma8();
    imageproc::filter::gaussian_blur_f32(&gray, blur_sigma)
}

// ---------------------------------------------------------------------------
// Canny edge detection
// ---------------------------------------------------------------------------

/// Run Canny edge detection on a grayscale image.
///
/// Wraps [`imageproc::edges::canny`] with the two hysteresis thresholds
/// defined in the project configuration.
pub fn detect_edges(
    image: &GrayImage,
    low_threshold: f32,
    high_threshold: f32,
) -> GrayImage {
    imageproc::edges::canny(image, low_threshold, high_threshold)
}

// ---------------------------------------------------------------------------
// Morphological operations
// ---------------------------------------------------------------------------

/// Apply morphological closing (dilate then erode) to connect nearby edge
/// fragments. This is critical for making Canny edges form closed contours.
///
/// Uses an optimized approach: only process pixels near existing edge pixels
/// rather than scanning the entire image.
pub fn morphological_close(edges: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = edges.dimensions();
    let r = radius as i32;
    let raw = edges.as_raw();

    // Dilate: spread edge pixels by `radius`.
    // Only iterate over edge pixels and their neighborhoods.
    let mut dilated = vec![0u8; (w * h) as usize];

    // First, collect all edge pixel positions for efficient iteration.
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if raw[(y as u32 * w + x as u32) as usize] > 0 {
                // Set all pixels within radius
                for dy in -r..=r {
                    let ny = y + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -r..=r {
                        if dx * dx + dy * dy > r * r {
                            continue;
                        }
                        let nx = x + dx;
                        if nx >= 0 && nx < w as i32 {
                            dilated[(ny as u32 * w + nx as u32) as usize] = 255;
                        }
                    }
                }
            }
        }
    }

    // Erode: shrink back by `radius`.
    // A pixel stays set only if all pixels within radius are set in dilated.
    let mut result = vec![0u8; (w * h) as usize];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if dilated[(y as u32 * w + x as u32) as usize] == 0 {
                continue;
            }
            let mut all_set = true;
            'check: for dy in -r..=r {
                let ny = y + dy;
                if ny < 0 || ny >= h as i32 {
                    all_set = false;
                    break;
                }
                for dx in -r..=r {
                    if dx * dx + dy * dy > r * r {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || nx >= w as i32 {
                        all_set = false;
                        break 'check;
                    }
                    if dilated[(ny as u32 * w + nx as u32) as usize] == 0 {
                        all_set = false;
                        break 'check;
                    }
                }
            }
            if all_set {
                result[(y as u32 * w + x as u32) as usize] = 255;
            }
        }
    }

    GrayImage::from_raw(w, h, result).unwrap()
}

// ---------------------------------------------------------------------------
// Sobel gradients
// ---------------------------------------------------------------------------

/// Compute per-pixel Sobel gradients in x and y directions.
///
/// Returns two `Vec<f32>` of length `width * height`, stored in row-major
/// order, representing the horizontal and vertical gradient components
/// respectively.
pub fn sobel_gradients(gray: &GrayImage) -> (Vec<f32>, Vec<f32>) {
    let gx_img = imageproc::gradients::horizontal_sobel(gray);
    let gy_img = imageproc::gradients::vertical_sobel(gray);

    let gx: Vec<f32> = gx_img.as_raw().iter().map(|&v| v as f32).collect();
    let gy: Vec<f32> = gy_img.as_raw().iter().map(|&v| v as f32).collect();
    (gx, gy)
}

// ---------------------------------------------------------------------------
// Hough Circle Transform
// ---------------------------------------------------------------------------

/// A circle found by the Hough transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedCircle {
    pub center_x: u32,
    pub center_y: u32,
    pub radius: u32,
    pub votes: u32,
}

/// Detect circles in an edge image using a gradient-directed Hough Circle
/// Transform.
///
/// # Algorithm
///
/// 1. Compute Sobel gradients of the *original* (pre-edge) grayscale image so
///    that the gradient direction at each edge pixel is available.
/// 2. For every white pixel in `edges`, and for each candidate radius `r` in
///    `[min_radius, max_radius]`, vote for the two candidate centres that lie
///    at distance `r` along the gradient direction (and its opposite).
///    A small angular spread (`+/- SPREAD` steps) is applied around each
///    direction to tolerate quantisation noise.
/// 3. Peaks in the 3-D accumulator `(x, y, r)` that exceed
///    `vote_threshold * 2 * pi * r` are kept.
/// 4. Non-maximum suppression removes duplicate detections whose centres and
///    radii are within a merging window.
///
/// # Parameters
///
/// * `edges`          - Binary edge map (e.g. from [`detect_edges`]).
/// * `gray`           - Grayscale image used to derive gradient direction.
///                      Must have the same dimensions as `edges`.
/// * `min_radius`     - Smallest circle radius to search for (pixels).
/// * `max_radius`     - Largest circle radius to search for (pixels).
/// * `vote_threshold` - Fraction of the ideal circumference (`2 * pi * r`)
///                      that a peak must reach to be accepted.
pub fn detect_circles(
    edges: &GrayImage,
    gray: &GrayImage,
    min_radius: u32,
    max_radius: u32,
    vote_threshold: f32,
) -> Vec<DetectedCircle> {
    let width = edges.width();
    let height = edges.height();
    debug_assert_eq!((width, height), (gray.width(), gray.height()));

    if min_radius > max_radius || width == 0 || height == 0 {
        return Vec::new();
    }

    let (gx, gy) = sobel_gradients(gray);

    let radius_range = (max_radius - min_radius + 1) as usize;
    let acc_size = (width as usize) * (height as usize) * radius_range;
    let mut accumulator: Vec<u32> = vec![0u32; acc_size];

    // Index helper: row-major (y, x, r_offset).
    let acc_idx = |x: u32, y: u32, r_off: u32| -> usize {
        (y as usize) * (width as usize) * radius_range
            + (x as usize) * radius_range
            + r_off as usize
    };

    // Number of angular offsets on each side of the gradient direction to
    // vote for.  A spread of 3 with 10-degree steps covers roughly +/- 30
    // degrees, which is generous enough to handle noisy gradients.
    const SPREAD: i32 = 3;
    const STEP_DEG: f32 = 10.0;

    for ey in 0..height {
        for ex in 0..width {
            if edges.get_pixel(ex, ey)[0] == 0 {
                continue;
            }

            let idx = (ey as usize) * (width as usize) + (ex as usize);
            let dx = gx[idx];
            let dy = gy[idx];

            let mag = (dx * dx + dy * dy).sqrt();

            // When gradient magnitude is too low to give a reliable
            // direction, fall back to omnidirectional voting (the standard
            // non-gradient-directed Hough circle approach).  This handles
            // synthetic / sparse edge maps where the Sobel gradients are
            // unreliable.
            let has_gradient = mag >= 1.0;

            let base_angle = dy.atan2(dx);

            // Omnidirectional: vote every OMNI_STEP degrees around full circle.
            // Use a fine step to avoid vote scattering due to angular
            // quantisation at small radii.
            const OMNI_STEP_DEG: f32 = 2.0;
            let omni_steps = (360.0 / OMNI_STEP_DEG) as i32;

            for r in min_radius..=max_radius {
                let r_off = r - min_radius;
                let rf = r as f32;

                if has_gradient {
                    for s in -SPREAD..=SPREAD {
                        let theta = base_angle + (s as f32) * STEP_DEG.to_radians();
                        let cos_t = theta.cos();
                        let sin_t = theta.sin();

                        // Vote for centre in the gradient direction.
                        let cx1 = (ex as f32 + rf * cos_t).round() as i32;
                        let cy1 = (ey as f32 + rf * sin_t).round() as i32;
                        if cx1 >= 0 && cy1 >= 0 && (cx1 as u32) < width && (cy1 as u32) < height {
                            accumulator[acc_idx(cx1 as u32, cy1 as u32, r_off)] += 1;
                        }

                        // Vote for centre in the opposite direction.
                        let cx2 = (ex as f32 - rf * cos_t).round() as i32;
                        let cy2 = (ey as f32 - rf * sin_t).round() as i32;
                        if cx2 >= 0 && cy2 >= 0 && (cx2 as u32) < width && (cy2 as u32) < height {
                            accumulator[acc_idx(cx2 as u32, cy2 as u32, r_off)] += 1;
                        }
                    }
                } else {
                    // Omnidirectional fallback for weak/absent gradients.
                    for s in 0..omni_steps {
                        let theta = (s as f32) * OMNI_STEP_DEG.to_radians();
                        let cos_t = theta.cos();
                        let sin_t = theta.sin();

                        let cx1 = (ex as f32 + rf * cos_t).round() as i32;
                        let cy1 = (ey as f32 + rf * sin_t).round() as i32;
                        if cx1 >= 0 && cy1 >= 0 && (cx1 as u32) < width && (cy1 as u32) < height {
                            accumulator[acc_idx(cx1 as u32, cy1 as u32, r_off)] += 1;
                        }
                    }
                }
            }
        }
    }

    // ----- Threshold peaks -----
    let mut candidates: Vec<DetectedCircle> = Vec::new();

    for y in 0..height {
        for x in 0..width {
            for r_off in 0..radius_range as u32 {
                let votes = accumulator[acc_idx(x, y, r_off)];
                let r = r_off + min_radius;
                let circumference = 2.0 * std::f32::consts::PI * r as f32;
                let threshold = (vote_threshold * circumference) as u32;
                if votes >= threshold {
                    candidates.push(DetectedCircle {
                        center_x: x,
                        center_y: y,
                        radius: r,
                        votes,
                    });
                }
            }
        }
    }

    // ----- Non-maximum suppression -----
    // Sort by votes descending so that stronger detections suppress weaker
    // neighbours.
    candidates.sort_by(|a, b| b.votes.cmp(&a.votes));

    let mut suppressed = vec![false; candidates.len()];
    let mut result: Vec<DetectedCircle> = Vec::new();

    for i in 0..candidates.len() {
        if suppressed[i] {
            continue;
        }
        let ci = &candidates[i];
        result.push(*ci);

        // Suppress all weaker candidates that are spatially close.
        for j in (i + 1)..candidates.len() {
            if suppressed[j] {
                continue;
            }
            let cj = &candidates[j];
            let dx = ci.center_x as i32 - cj.center_x as i32;
            let dy = ci.center_y as i32 - cj.center_y as i32;
            let dist_sq = (dx * dx + dy * dy) as u32;
            let dr = (ci.radius as i32 - cj.radius as i32).unsigned_abs();
            let merge_radius = ci.radius.max(cj.radius) / 2;
            if dist_sq <= merge_radius * merge_radius && dr <= merge_radius {
                suppressed[j] = true;
            }
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Debug / visualisation helpers
// ---------------------------------------------------------------------------

/// Draw detected circles onto a grayscale image for debugging.
///
/// Each circle is drawn as a white ring with its centre marked.
pub fn draw_circles_debug(base: &GrayImage, circles: &[DetectedCircle]) -> GrayImage {
    let mut out = base.clone();
    let white = Luma([255u8]);
    for c in circles {
        draw_circle_outline(&mut out, c.center_x, c.center_y, c.radius, white);
        // Mark centre with a small cross.
        for d in 0..=2i32 {
            for &(sx, sy) in &[(d, 0), (-d, 0), (0, d), (0, -d)] {
                let px = c.center_x as i32 + sx;
                let py = c.center_y as i32 + sy;
                if px >= 0
                    && py >= 0
                    && (px as u32) < out.width()
                    && (py as u32) < out.height()
                {
                    out.put_pixel(px as u32, py as u32, white);
                }
            }
        }
    }
    out
}

/// Midpoint circle algorithm for drawing a 1-px ring.
fn draw_circle_outline(img: &mut GrayImage, cx: u32, cy: u32, r: u32, color: Luma<u8>) {
    let (cx, cy, r) = (cx as i32, cy as i32, r as i32);
    let (w, h) = (img.width() as i32, img.height() as i32);

    let mut x = 0i32;
    let mut y = r;
    let mut d = 1 - r;

    let put = |img: &mut GrayImage, px: i32, py: i32| {
        if px >= 0 && py >= 0 && px < w && py < h {
            img.put_pixel(px as u32, py as u32, color);
        }
    };

    while x <= y {
        put(img, cx + x, cy + y);
        put(img, cx - x, cy + y);
        put(img, cx + x, cy - y);
        put(img, cx - x, cy - y);
        put(img, cx + y, cy + x);
        put(img, cx - y, cy + x);
        put(img, cx + y, cy - x);
        put(img, cx - y, cy - x);

        if d < 0 {
            d += 2 * x + 3;
        } else {
            d += 2 * (x - y) + 5;
            y -= 1;
        }
        x += 1;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, RgbImage, Rgb};

    #[test]
    fn test_preprocess_produces_grayscale() {
        let rgb = RgbImage::from_fn(64, 64, |x, _y| {
            Rgb([(x % 256) as u8, 128, 64])
        });
        let gray = preprocess_for_edges(&rgb, 1.0);
        assert_eq!(gray.width(), 64);
        assert_eq!(gray.height(), 64);
    }

    #[test]
    fn test_detect_edges_all_black() {
        let black = GrayImage::from_pixel(32, 32, Luma([0u8]));
        let edges = detect_edges(&black, 50.0, 150.0);
        // No edges in a uniform image.
        assert!(edges.pixels().all(|p| p[0] == 0));
    }

    #[test]
    fn test_detect_edges_finds_boundary() {
        // Left half white, right half black -- strong vertical edge.
        let img = GrayImage::from_fn(64, 64, |x, _| {
            if x < 32 { Luma([255]) } else { Luma([0]) }
        });
        let edges = detect_edges(&img, 30.0, 100.0);
        let edge_count: u32 = edges.pixels().map(|p| if p[0] > 0 { 1 } else { 0 }).sum();
        // There should be edge pixels along the boundary.
        assert!(edge_count > 0, "Expected edges at the boundary");
    }

    #[test]
    fn test_sobel_gradient_dimensions() {
        let img = GrayImage::from_pixel(16, 16, Luma([128u8]));
        let (gx, gy) = sobel_gradients(&img);
        assert_eq!(gx.len(), 16 * 16);
        assert_eq!(gy.len(), 16 * 16);
    }

    #[test]
    fn test_detect_circles_on_synthetic_circle() {
        // Draw a circle of radius 20 centred at (50, 50) on a 100x100 image.
        let mut gray = GrayImage::from_pixel(100, 100, Luma([0u8]));
        let cx = 50i32;
        let cy = 50i32;
        let r = 20i32;
        for deg in 0..360 {
            let theta = (deg as f32).to_radians();
            let px = (cx as f32 + r as f32 * theta.cos()).round() as i32;
            let py = (cy as f32 + r as f32 * theta.sin()).round() as i32;
            if px >= 0 && py >= 0 && (px as u32) < 100 && (py as u32) < 100 {
                gray.put_pixel(px as u32, py as u32, Luma([255]));
            }
        }

        // The synthetic circle already IS the edge map.
        let circles = detect_circles(&gray, &gray, 15, 25, 0.3);
        assert!(
            !circles.is_empty(),
            "Should detect at least one circle on synthetic input"
        );

        let best = &circles[0];
        let dx = (best.center_x as i32 - cx).abs();
        let dy = (best.center_y as i32 - cy).abs();
        let dr = (best.radius as i32 - r).abs();
        assert!(
            dx <= 3 && dy <= 3,
            "Centre too far: detected ({}, {}), expected ({}, {})",
            best.center_x, best.center_y, cx, cy
        );
        assert!(
            dr <= 3,
            "Radius too far: detected {}, expected {}",
            best.radius, r
        );
    }

    #[test]
    fn test_detect_circles_empty_image() {
        let black = GrayImage::from_pixel(32, 32, Luma([0u8]));
        let circles = detect_circles(&black, &black, 5, 15, 0.5);
        assert!(circles.is_empty());
    }

    #[test]
    fn test_nms_merges_duplicates() {
        let mut gray = GrayImage::from_pixel(100, 100, Luma([0u8]));
        // Draw two overlapping circles at nearly the same position.
        for r in [20, 21] {
            for deg in 0..360 {
                let theta = (deg as f32).to_radians();
                let px = (50.0 + r as f32 * theta.cos()).round() as i32;
                let py = (50.0 + r as f32 * theta.sin()).round() as i32;
                if px >= 0 && py >= 0 && (px as u32) < 100 && (py as u32) < 100 {
                    gray.put_pixel(px as u32, py as u32, Luma([255]));
                }
            }
        }
        let circles = detect_circles(&gray, &gray, 18, 24, 0.3);
        // NMS should collapse them into a single detection (or very few).
        assert!(
            circles.len() <= 2,
            "NMS should merge overlapping circles, got {}",
            circles.len()
        );
    }

    #[test]
    fn test_draw_circles_debug_does_not_panic() {
        let gray = GrayImage::from_pixel(64, 64, Luma([0u8]));
        let circles = vec![DetectedCircle {
            center_x: 32,
            center_y: 32,
            radius: 10,
            votes: 100,
        }];
        let _out = draw_circles_debug(&gray, &circles);
    }
}
