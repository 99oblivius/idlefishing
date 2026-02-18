//! Fast Radial Symmetry Transform (FRST) for bite circle detection.
//!
//! Implements the algorithm from Loy & Zelnik-Manor (2003) to detect radially
//! symmetric features by analyzing gradient directions. Unlike the Hough Circle
//! Transform, FRST does not require arc continuity -- each gradient pixel
//! independently votes for a center. This handles VRChat's pixelated/blocky
//! rendering where stair-step edges break the arc continuity assumption.
//!
//! Each gradient pixel votes for a center location at distance `r` along its
//! gradient direction. Peaks in the accumulated symmetry response correspond to
//! radially symmetric features.

use image::{GrayImage, Luma};

use super::edges;

/// A peak in the radial symmetry response.
#[derive(Debug, Clone, Copy)]
pub struct SymmetryPeak {
    /// X coordinate of the symmetry center.
    pub center_x: u32,
    /// Y coordinate of the symmetry center.
    pub center_y: u32,
    /// Radius at which this peak was detected.
    pub radius: u32,
    /// Symmetry response strength.
    pub strength: f32,
}

/// Run the Fast Radial Symmetry Transform on a grayscale image.
///
/// # Algorithm
///
/// For each candidate radius `r` in `radii`:
/// 1. For every pixel with gradient magnitude above `gradient_threshold`,
///    compute the positively-affected pixel `p+` at distance `r` along the
///    gradient direction, and the negatively-affected pixel `p-` in the
///    opposite direction.
/// 2. Accumulate an orientation image `O(r)` (sign-sensitive vote count) and
///    a magnitude image `M(r)` (gradient-magnitude-weighted votes).
/// 3. Compute the symmetry contribution:
///    `S(r) = sign(O) * |O/kappa|^alpha * M`, spread by a Gaussian of sigma
///    `spread_sigma`.
/// 4. Sum across all radii to get the full symmetry response `S`.
/// 5. Find peaks via non-maximum suppression.
///
/// # Parameters
///
/// * `gray` - Input grayscale image.
/// * `radii` - List of radii to search.
/// * `alpha` - Radial strictness parameter (higher = stricter). Typically 2.
/// * `gradient_threshold` - Minimum gradient magnitude to consider a pixel.
/// * `spread_sigma` - Gaussian sigma for spreading the symmetry response.
/// * `peak_threshold` - Minimum symmetry strength for a peak to be reported.
///
/// # Returns
///
/// A list of `SymmetryPeak` structs sorted by descending strength.
pub fn fast_radial_symmetry(
    gray: &GrayImage,
    radii: &[u32],
    alpha: f32,
    gradient_threshold: f32,
    spread_sigma: f32,
    peak_threshold: f32,
) -> Vec<SymmetryPeak> {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 || radii.is_empty() {
        return Vec::new();
    }

    let (gx, gy) = edges::sobel_gradients(gray);
    let num_pixels = (w * h) as usize;

    // Full symmetry response accumulated across all radii.
    let mut full_response = vec![0.0f32; num_pixels];

    // Track which radius gave the strongest response at each pixel.
    let mut best_radius = vec![0u32; num_pixels];
    let mut best_strength = vec![0.0f32; num_pixels];

    for &r in radii {
        if r == 0 {
            continue;
        }
        let rf = r as f32;

        // Orientation and magnitude accumulation images for this radius.
        let mut orientation = vec![0i32; num_pixels];
        let mut magnitude = vec![0.0f32; num_pixels];

        // kappa: normalization factor -- the maximum number of pixels that
        // could contribute to a single point at this radius.
        // For a circle of radius r, at most ~2*pi*r pixels could vote.
        let kappa = (2.0 * std::f32::consts::PI * rf).max(1.0);

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let dx = gx[idx];
                let dy = gy[idx];
                let mag = (dx * dx + dy * dy).sqrt();

                if mag < gradient_threshold {
                    continue;
                }

                // Normalize gradient direction.
                let nx = dx / mag;
                let ny = dy / mag;

                // Positively-affected pixel: center candidate at distance r
                // along the gradient direction.
                let px_pos = (x as f32 + rf * nx).round() as i32;
                let py_pos = (y as f32 + rf * ny).round() as i32;

                if px_pos >= 0 && py_pos >= 0 && (px_pos as u32) < w && (py_pos as u32) < h {
                    let pidx = (py_pos as u32 * w + px_pos as u32) as usize;
                    orientation[pidx] += 1;
                    magnitude[pidx] += mag;
                }

                // Negatively-affected pixel: opposite direction.
                let px_neg = (x as f32 - rf * nx).round() as i32;
                let py_neg = (y as f32 - rf * ny).round() as i32;

                if px_neg >= 0 && py_neg >= 0 && (px_neg as u32) < w && (py_neg as u32) < h {
                    let pidx = (py_neg as u32 * w + px_neg as u32) as usize;
                    orientation[pidx] -= 1;
                    magnitude[pidx] -= mag;
                }
            }
        }

        // Compute symmetry contribution for this radius:
        // S_r = sign(O) * |O/kappa|^alpha * |M|
        let mut s_r = vec![0.0f32; num_pixels];
        for i in 0..num_pixels {
            let o = orientation[i] as f32;
            let m = magnitude[i].abs();
            let o_norm = (o.abs() / kappa).min(1.0);
            let contribution = o.signum() * o_norm.powf(alpha) * m;
            s_r[i] = contribution;
        }

        // Spread with Gaussian blur (approximate via box blur for speed).
        let blurred = gaussian_blur_1d(&s_r, w, h, spread_sigma);

        // Accumulate into full response.
        for i in 0..num_pixels {
            let val = blurred[i];
            full_response[i] += val;
            if val.abs() > best_strength[i] {
                best_strength[i] = val.abs();
                best_radius[i] = r;
            }
        }
    }

    // Find peaks in the full response using non-maximum suppression.
    find_peaks(
        &full_response,
        &best_radius,
        w,
        h,
        peak_threshold,
        radii,
    )
}

/// 1D separable Gaussian blur on a flat f32 buffer.
fn gaussian_blur_1d(data: &[f32], w: u32, h: u32, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 {
        return data.to_vec();
    }

    let kernel_radius = (sigma * 3.0).ceil() as i32;
    let kernel_size = (2 * kernel_radius + 1) as usize;
    let mut kernel = vec![0.0f32; kernel_size];
    let mut sum = 0.0f32;
    for i in 0..kernel_size {
        let x = (i as i32 - kernel_radius) as f32;
        let val = (-x * x / (2.0 * sigma * sigma)).exp();
        kernel[i] = val;
        sum += val;
    }
    for k in &mut kernel {
        *k /= sum;
    }

    let num = (w * h) as usize;
    let w = w as usize;
    let h = h as usize;

    // Horizontal pass.
    let mut temp = vec![0.0f32; num];
    for y in 0..h {
        for x in 0..w {
            let mut val = 0.0f32;
            for k in 0..kernel_size {
                let sx = x as i32 + k as i32 - kernel_radius;
                let sx = sx.clamp(0, w as i32 - 1) as usize;
                val += data[y * w + sx] * kernel[k];
            }
            temp[y * w + x] = val;
        }
    }

    // Vertical pass.
    let mut result = vec![0.0f32; num];
    for y in 0..h {
        for x in 0..w {
            let mut val = 0.0f32;
            for k in 0..kernel_size {
                let sy = y as i32 + k as i32 - kernel_radius;
                let sy = sy.clamp(0, h as i32 - 1) as usize;
                val += temp[sy * w + x] * kernel[k];
            }
            result[y * w + x] = val;
        }
    }

    result
}

/// Find peaks in the symmetry response via non-maximum suppression.
fn find_peaks(
    response: &[f32],
    best_radius: &[u32],
    w: u32,
    h: u32,
    threshold: f32,
    radii: &[u32],
) -> Vec<SymmetryPeak> {
    let min_r = radii.iter().copied().min().unwrap_or(1);
    let max_r = radii.iter().copied().max().unwrap_or(1);
    // NMS window: proportional to the maximum radius being searched.
    let nms_radius = (max_r / 2).max(3) as i32;

    let mut candidates: Vec<SymmetryPeak> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let val = response[idx];

            if val < threshold {
                continue;
            }

            // Check if this is a local maximum within the NMS window.
            let mut is_max = true;
            'nms: for dy in -nms_radius..=nms_radius {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -nms_radius..=nms_radius {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    let nidx = (ny as u32 * w + nx as u32) as usize;
                    if response[nidx] > val {
                        is_max = false;
                        break 'nms;
                    }
                }
            }

            if is_max {
                let r = best_radius[idx];
                // Validate radius is in the expected range.
                if r >= min_r && r <= max_r {
                    candidates.push(SymmetryPeak {
                        center_x: x,
                        center_y: y,
                        radius: r,
                        strength: val,
                    });
                }
            }
        }
    }

    // Sort by strength descending.
    candidates.sort_by(|a, b| b.strength.partial_cmp(&a.strength).unwrap_or(std::cmp::Ordering::Equal));
    candidates
}

/// Generate a debug visualization of the FRST symmetry response.
///
/// Maps the response values to a grayscale image where brighter pixels
/// indicate stronger radial symmetry. Peaks are marked with crosses.
pub fn draw_symmetry_debug(
    gray: &GrayImage,
    radii: &[u32],
    alpha: f32,
    gradient_threshold: f32,
    spread_sigma: f32,
    peaks: &[SymmetryPeak],
) -> GrayImage {
    let (w, h) = gray.dimensions();
    let (gx, gy) = edges::sobel_gradients(gray);
    let num_pixels = (w * h) as usize;

    let mut full_response = vec![0.0f32; num_pixels];

    for &r in radii {
        if r == 0 {
            continue;
        }
        let rf = r as f32;
        let mut orientation = vec![0i32; num_pixels];
        let mut magnitude = vec![0.0f32; num_pixels];
        let kappa = (2.0 * std::f32::consts::PI * rf).max(1.0);

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let dx = gx[idx];
                let dy = gy[idx];
                let mag = (dx * dx + dy * dy).sqrt();
                if mag < gradient_threshold {
                    continue;
                }
                let nx = dx / mag;
                let ny = dy / mag;

                let px_pos = (x as f32 + rf * nx).round() as i32;
                let py_pos = (y as f32 + rf * ny).round() as i32;
                if px_pos >= 0 && py_pos >= 0 && (px_pos as u32) < w && (py_pos as u32) < h {
                    let pidx = (py_pos as u32 * w + px_pos as u32) as usize;
                    orientation[pidx] += 1;
                    magnitude[pidx] += mag;
                }

                let px_neg = (x as f32 - rf * nx).round() as i32;
                let py_neg = (y as f32 - rf * ny).round() as i32;
                if px_neg >= 0 && py_neg >= 0 && (px_neg as u32) < w && (py_neg as u32) < h {
                    let pidx = (py_neg as u32 * w + px_neg as u32) as usize;
                    orientation[pidx] -= 1;
                    magnitude[pidx] -= mag;
                }
            }
        }

        let mut s_r = vec![0.0f32; num_pixels];
        for i in 0..num_pixels {
            let o = orientation[i] as f32;
            let m = magnitude[i].abs();
            let o_norm = (o.abs() / kappa).min(1.0);
            s_r[i] = o.signum() * o_norm.powf(alpha) * m;
        }

        let blurred = gaussian_blur_1d(&s_r, w, h, spread_sigma);
        for i in 0..num_pixels {
            full_response[i] += blurred[i];
        }
    }

    // Normalize response to [0, 255].
    let max_val = full_response.iter().cloned().fold(0.0f32, f32::max);
    let scale = if max_val > 0.0 { 255.0 / max_val } else { 0.0 };

    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let val = (full_response[(y * w + x) as usize] * scale).clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Luma([val]));
        }
    }

    // Draw crosses at peak locations.
    let white = Luma([255u8]);
    for peak in peaks {
        for d in 0..=3i32 {
            for &(sx, sy) in &[(d, 0), (-d, 0), (0, d), (0, -d)] {
                let px = peak.center_x as i32 + sx;
                let py = peak.center_y as i32 + sy;
                if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                    out.put_pixel(px as u32, py as u32, white);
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

    #[test]
    fn test_frst_empty_image() {
        let gray = GrayImage::from_pixel(32, 32, Luma([0u8]));
        let peaks = fast_radial_symmetry(&gray, &[5, 10], 2.0, 10.0, 2.0, 100.0);
        assert!(peaks.is_empty(), "No peaks expected on blank image");
    }

    #[test]
    fn test_frst_uniform_image() {
        let gray = GrayImage::from_pixel(64, 64, Luma([128u8]));
        let peaks = fast_radial_symmetry(&gray, &[5, 10, 15], 2.0, 10.0, 2.0, 100.0);
        assert!(peaks.is_empty(), "No peaks expected on uniform image");
    }

    #[test]
    fn test_frst_synthetic_circle() {
        // Draw a filled circle of radius 20 centered at (50, 50) on a 100x100 image.
        let mut gray = GrayImage::from_pixel(100, 100, Luma([20u8]));
        let cx = 50i32;
        let cy = 50i32;
        let r = 20i32;

        for py in 0..100 {
            for px in 0..100 {
                let dx = px as i32 - cx;
                let dy = py as i32 - cy;
                if dx * dx + dy * dy <= r * r {
                    gray.put_pixel(px, py, Luma([220u8]));
                }
            }
        }

        let radii: Vec<u32> = (15..=25).collect();
        let peaks = fast_radial_symmetry(&gray, &radii, 2.0, 5.0, 2.0, 0.0);

        assert!(
            !peaks.is_empty(),
            "Should detect at least one peak on synthetic circle"
        );

        // The strongest peak should be near the circle center.
        let best = &peaks[0];
        let dx = (best.center_x as i32 - cx).abs();
        let dy = (best.center_y as i32 - cy).abs();
        assert!(
            dx <= 5 && dy <= 5,
            "Peak center ({},{}) too far from expected ({},{})",
            best.center_x, best.center_y, cx, cy
        );
    }

    #[test]
    fn test_frst_pixelated_circle() {
        // Draw a blocky/pixelated circle (simulating VRChat rendering).
        let mut gray = GrayImage::from_pixel(100, 100, Luma([10u8]));
        let cx = 50i32;
        let cy = 50i32;
        let r = 18i32;

        // Draw a filled square-ish blob with stepped edges (pixelated circle).
        for py in 0..100 {
            for px in 0..100 {
                let dx = px as i32 - cx;
                let dy = py as i32 - cy;
                // Chebyshev distance blended with Euclidean to get blocky shape.
                let cheb = dx.abs().max(dy.abs()) as f32;
                let eucl = ((dx * dx + dy * dy) as f32).sqrt();
                let dist = cheb * 0.4 + eucl * 0.6;
                if dist <= r as f32 {
                    gray.put_pixel(px as u32, py as u32, Luma([200u8]));
                }
            }
        }

        let radii: Vec<u32> = (12..=24).collect();
        let peaks = fast_radial_symmetry(&gray, &radii, 2.0, 5.0, 2.0, 0.0);

        assert!(
            !peaks.is_empty(),
            "Should detect peak on pixelated/blocky circle"
        );

        let best = &peaks[0];
        let dx = (best.center_x as i32 - cx).abs();
        let dy = (best.center_y as i32 - cy).abs();
        assert!(
            dx <= 6 && dy <= 6,
            "Peak center ({},{}) too far from expected ({},{})",
            best.center_x, best.center_y, cx, cy
        );
    }

    #[test]
    fn test_gaussian_blur_identity() {
        // With sigma=0, blur should be identity.
        let data = vec![0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0];
        let result = gaussian_blur_1d(&data, 3, 3, 0.0);
        assert_eq!(data.len(), result.len());
        assert!((result[4] - 100.0).abs() < 0.01);
    }

    #[test]
    fn test_draw_symmetry_debug_no_panic() {
        let gray = GrayImage::from_pixel(64, 64, Luma([0u8]));
        let peaks = vec![SymmetryPeak {
            center_x: 32,
            center_y: 32,
            radius: 10,
            strength: 50.0,
        }];
        let _out = draw_symmetry_debug(&gray, &[8, 10, 12], 2.0, 10.0, 2.0, &peaks);
    }
}
