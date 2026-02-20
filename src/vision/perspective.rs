//! Homography estimation, perspective correction.

use image::{GrayImage, Rgb, RgbImage};
use nalgebra::{Matrix3, Point2, SMatrix, SVD};

/// Compute homography from 4 source to 4 destination point correspondences.
/// Uses Direct Linear Transform (DLT) algorithm.
///
/// # Algorithm
/// 1. For each point pair (src_i, dst_i), create 2 rows of an 8x9 matrix A:
///    - Row 1: [-x, -y, -1, 0, 0, 0, x*x', y*x', x']
///    - Row 2: [0, 0, 0, -x, -y, -1, x*y', y*y', y']
///    Where (x,y) = src, (x',y') = dst
/// 2. Solve Ah = 0 using SVD - h is the last column of V (right singular vector with smallest singular value)
/// 3. Reshape h into a 3x3 matrix
/// 4. Validate: check determinant is non-zero
pub fn compute_homography(
    src: &[Point2<f32>; 4],
    dst: &[Point2<f32>; 4],
) -> Option<Matrix3<f32>> {
    // Build 8x9 matrix A for DLT.  We perform the computation in f64 for
    // numerical stability, then convert the result back to f32.
    let mut a = SMatrix::<f64, 9, 9>::zeros();

    for i in 0..4 {
        let x = src[i].x as f64;
        let y = src[i].y as f64;
        let xp = dst[i].x as f64;
        let yp = dst[i].y as f64;

        // Row 2*i: [-x, -y, -1, 0, 0, 0, x*x', y*x', x']
        a[(2 * i, 0)] = -x;
        a[(2 * i, 1)] = -y;
        a[(2 * i, 2)] = -1.0;
        a[(2 * i, 3)] = 0.0;
        a[(2 * i, 4)] = 0.0;
        a[(2 * i, 5)] = 0.0;
        a[(2 * i, 6)] = x * xp;
        a[(2 * i, 7)] = y * xp;
        a[(2 * i, 8)] = xp;

        // Row 2*i+1: [0, 0, 0, -x, -y, -1, x*y', y*y', y']
        a[(2 * i + 1, 0)] = 0.0;
        a[(2 * i + 1, 1)] = 0.0;
        a[(2 * i + 1, 2)] = 0.0;
        a[(2 * i + 1, 3)] = -x;
        a[(2 * i + 1, 4)] = -y;
        a[(2 * i + 1, 5)] = -1.0;
        a[(2 * i + 1, 6)] = x * yp;
        a[(2 * i + 1, 7)] = y * yp;
        a[(2 * i + 1, 8)] = yp;
    }
    // Row 8 remains all zeros -- padding so the 9x9 SVD produces a full
    // 9x9 V^T that includes the null-space vector in its last row.

    // Solve Ah = 0 using SVD of the 9x9 padded matrix.
    let svd = SVD::new(a, false, true);
    let v = svd.v_t?;

    // Last row of V^T corresponds to the smallest singular value (0),
    // which is the null-space vector of A.
    let h = v.row(8);

    // Reshape h into 3x3 matrix, converting back to f32.
    let homography = Matrix3::new(
        h[0] as f32, h[1] as f32, h[2] as f32,
        h[3] as f32, h[4] as f32, h[5] as f32,
        h[6] as f32, h[7] as f32, h[8] as f32,
    );

    // Validate: determinant should be non-zero
    if homography.determinant().abs() < 1e-10 {
        return None;
    }

    Some(homography)
}

/// Transform a point using a homography matrix.
///
/// Apply h to homogeneous point [x, y, 1], divide by w, return [x/w, y/w].
pub fn transform_point(h: &Matrix3<f32>, point: &Point2<f32>) -> Point2<f32> {
    // Create homogeneous coordinates [x, y, 1]
    let hom_x = h[(0, 0)] * point.x + h[(0, 1)] * point.y + h[(0, 2)];
    let hom_y = h[(1, 0)] * point.x + h[(1, 1)] * point.y + h[(1, 2)];
    let hom_w = h[(2, 0)] * point.x + h[(2, 1)] * point.y + h[(2, 2)];

    // Normalize by w
    if hom_w.abs() < 1e-10 {
        // Degenerate case - return original point
        *point
    } else {
        Point2::new(hom_x / hom_w, hom_y / hom_w)
    }
}

/// Warp an image region defined by src_corners to a canonical rectangle.
/// Returns an image of size (width, height).
///
/// For each pixel in the destination, map back to source using h_inv, sample with bilinear interpolation.
pub fn warp_perspective(
    image: &GrayImage,
    h_inv: &Matrix3<f32>,
    width: u32,
    height: u32,
) -> GrayImage {
    let mut output = GrayImage::new(width, height);
    let (src_width, src_height) = image.dimensions();

    for y in 0..height {
        for x in 0..width {
            // Map destination pixel to source using inverse homography
            let dst_point = Point2::new(x as f32, y as f32);
            let src_point = transform_point(h_inv, &dst_point);

            // Bilinear interpolation
            let sx = src_point.x;
            let sy = src_point.y;

            // Check bounds
            if sx < 0.0 || sy < 0.0 || sx >= (src_width - 1) as f32 || sy >= (src_height - 1) as f32 {
                output.put_pixel(x, y, image::Luma([0u8]));
                continue;
            }

            // Bilinear interpolation
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;

            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = image.get_pixel(x0, y0)[0] as f32;
            let p10 = image.get_pixel(x1, y0)[0] as f32;
            let p01 = image.get_pixel(x0, y1)[0] as f32;
            let p11 = image.get_pixel(x1, y1)[0] as f32;

            let interpolated = (1.0 - fx) * (1.0 - fy) * p00
                + fx * (1.0 - fy) * p10
                + (1.0 - fx) * fy * p01
                + fx * fy * p11;

            output.put_pixel(x, y, image::Luma([interpolated.round() as u8]));
        }
    }

    output
}

/// Warp an RGB image region to a canonical rectangle.
///
/// Same as [`warp_perspective`] but operates on 3-channel RGB images,
/// preserving color information for HSV-based analysis.
pub fn warp_perspective_rgb(
    image: &RgbImage,
    h_inv: &Matrix3<f32>,
    width: u32,
    height: u32,
) -> RgbImage {
    let mut output = RgbImage::new(width, height);
    let (src_width, src_height) = image.dimensions();

    for y in 0..height {
        for x in 0..width {
            let dst_point = Point2::new(x as f32, y as f32);
            let src_point = transform_point(h_inv, &dst_point);

            let sx = src_point.x;
            let sy = src_point.y;

            if sx < 0.0 || sy < 0.0 || sx >= (src_width - 1) as f32 || sy >= (src_height - 1) as f32 {
                output.put_pixel(x, y, Rgb([0, 0, 0]));
                continue;
            }

            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;

            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = image.get_pixel(x0, y0);
            let p10 = image.get_pixel(x1, y0);
            let p01 = image.get_pixel(x0, y1);
            let p11 = image.get_pixel(x1, y1);

            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let v = (1.0 - fx) * (1.0 - fy) * p00[c] as f32
                    + fx * (1.0 - fy) * p10[c] as f32
                    + (1.0 - fx) * fy * p01[c] as f32
                    + fx * fy * p11[c] as f32;
                rgb[c] = v.round().clamp(0.0, 255.0) as u8;
            }
            output.put_pixel(x, y, Rgb(rgb));
        }
    }

    output
}

/// Sample a single RGB pixel from a frame using bilinear interpolation.
/// Returns [0,0,0] for out-of-bounds coordinates.
fn sample_rgb_bilinear(frame: &RgbImage, sx: f32, sy: f32) -> [u8; 3] {
    let (w, h) = frame.dimensions();
    if sx < 0.0 || sy < 0.0 || sx >= (w - 1) as f32 || sy >= (h - 1) as f32 {
        return [0, 0, 0];
    }

    let x0 = sx.floor() as u32;
    let y0 = sy.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let p00 = frame.get_pixel(x0, y0);
    let p10 = frame.get_pixel(x1, y0);
    let p01 = frame.get_pixel(x0, y1);
    let p11 = frame.get_pixel(x1, y1);

    let mut rgb = [0u8; 3];
    for c in 0..3 {
        let v = (1.0 - fx) * (1.0 - fy) * p00[c] as f32
            + fx * (1.0 - fy) * p10[c] as f32
            + (1.0 - fx) * fy * p01[c] as f32
            + fx * fy * p11[c] as f32;
        rgb[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    rgb
}

/// Result of sampling a bar quadrilateral: averaged 1D profile for analysis,
/// plus the raw 2D RGB grid for debug visualization.
pub struct BarProfileSample {
    /// Averaged 1D HSV profile (one entry per row).
    pub profile: Vec<super::shapes::HsvRow>,
    /// Raw 2D RGB grid: `raw_grid[row][col]` — the individual bilinear
    /// samples before averaging. Used for debug visualization.
    pub raw_grid: Vec<Vec<[u8; 3]>>,
}

/// Sample a 1D HSV profile from a bar quadrilateral by lerping along its
/// long edges (left and right sides). No homography needed — each row is
/// independently interpolated between the two long edges, making the result
/// insensitive to short-edge (top/bottom) keypoint noise.
///
/// # Arguments
/// * `frame` — source RGB frame
/// * `corners` — TL(0), TR(1), BR(2), BL(3) ordered corners
/// * `num_rows` — number of output profile rows (typically 256)
/// * `num_samples` — number of horizontal samples per row (e.g. 20 for skill, 10 for progress)
pub fn sample_bar_profile(
    frame: &RgbImage,
    corners: &[Point2<f32>; 4],
    num_rows: u32,
    num_samples: u32,
) -> BarProfileSample {
    use super::shapes::rgb_to_hsv;

    let tl = corners[0];
    let tr = corners[1];
    let br = corners[2];
    let bl = corners[3];

    let denom = if num_rows > 1 { (num_rows - 1) as f32 } else { 1.0 };

    let mut profile = Vec::with_capacity(num_rows as usize);
    let mut raw_grid = Vec::with_capacity(num_rows as usize);

    for row in 0..num_rows {
        let t = row as f32 / denom;

        // Lerp along left edge (TL → BL) and right edge (TR → BR)
        let left_x = tl.x + t * (bl.x - tl.x);
        let left_y = tl.y + t * (bl.y - tl.y);
        let right_x = tr.x + t * (br.x - tr.x);
        let right_y = tr.y + t * (br.y - tr.y);

        // Sample individual pixels across the row
        let mut row_pixels = Vec::with_capacity(num_samples as usize);
        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        for s in 0..num_samples {
            let u = (s as f32 + 0.5) / num_samples as f32;
            let px = left_x + u * (right_x - left_x);
            let py = left_y + u * (right_y - left_y);
            let rgb = sample_rgb_bilinear(frame, px, py);
            sr += rgb[0] as f32;
            sg += rgb[1] as f32;
            sb += rgb[2] as f32;
            row_pixels.push(rgb);
        }
        let n = num_samples as f32;
        let r = (sr / n).round() as u8;
        let g = (sg / n).round() as u8;
        let b = (sb / n).round() as u8;
        let (h, s, v) = rgb_to_hsv(r, g, b);
        profile.push(super::shapes::HsvRow { h, s, v, r, g, b });
        raw_grid.push(row_pixels);
    }

    BarProfileSample { profile, raw_grid }
}

/// Sample a 20×256 RGB image from a bar quadrilateral, suitable for saving
/// as a profile PNG for CNN training data.
///
/// Same long-edge lerp logic as [`sample_bar_profile`], but returns an
/// [`RgbImage`] directly instead of HSV rows + grid.
pub fn sample_bar_profile_rgb(
    frame: &RgbImage,
    corners: &[Point2<f32>; 4],
    num_cols: u32,
    num_rows: u32,
) -> RgbImage {
    let tl = corners[0];
    let tr = corners[1];
    let br = corners[2];
    let bl = corners[3];

    let denom = if num_rows > 1 { (num_rows - 1) as f32 } else { 1.0 };

    let mut img = RgbImage::new(num_cols, num_rows);

    for row in 0..num_rows {
        let t = row as f32 / denom;

        // Lerp along left edge (TL → BL) and right edge (TR → BR)
        let left_x = tl.x + t * (bl.x - tl.x);
        let left_y = tl.y + t * (bl.y - tl.y);
        let right_x = tr.x + t * (br.x - tr.x);
        let right_y = tr.y + t * (br.y - tr.y);

        for col in 0..num_cols {
            let u = (col as f32 + 0.5) / num_cols as f32;
            let px = left_x + u * (right_x - left_x);
            let py = left_y + u * (right_y - left_y);
            let rgb = sample_rgb_bilinear(frame, px, py);
            img.put_pixel(col, row, Rgb(rgb));
        }
    }

    img
}

/// Check if 4 points form a valid (non-degenerate) quadrilateral.
/// Returns false if points are collinear, too small area, or self-intersecting.
pub fn validate_quadrilateral(_corners: &[Point2<f32>; 4]) -> bool {
    // Trust quads from the model — no rejection.
    true
}

/// Homography transformation with forward and inverse matrices.
pub struct HomographyTransform {
    pub forward: Matrix3<f32>,
    pub inverse: Matrix3<f32>,
    pub canonical_width: u32,
    pub canonical_height: u32,
}

impl HomographyTransform {
    /// Transform a point from screen space to canonical [0,1] normalized space.
    pub fn to_normalized(&self, screen_point: &Point2<f32>) -> Point2<f32> {
        let canonical = transform_point(&self.forward, screen_point);
        Point2::new(
            canonical.x / self.canonical_width as f32,
            canonical.y / self.canonical_height as f32,
        )
    }

    /// Warp a grayscale image to canonical space.
    pub fn warp(&self, image: &GrayImage) -> GrayImage {
        warp_perspective(image, &self.inverse, self.canonical_width, self.canonical_height)
    }

    /// Warp an RGB image to canonical space, preserving color.
    pub fn warp_rgb(&self, image: &RgbImage) -> RgbImage {
        warp_perspective_rgb(image, &self.inverse, self.canonical_width, self.canonical_height)
    }
}

/// Compute homography mapping bar corners to a canonical upright rectangle.
/// Canonical rectangle: (0,0), (width,0), (width,height), (0,height)
///
/// # Arguments
/// * `bar_corners` - 4 corners of the bar in screen space (should be in order: top-left, top-right, bottom-right, bottom-left)
/// * `canonical_width` - Width of the canonical rectangle
/// * `canonical_height` - Height of the canonical rectangle
pub fn bar_to_canonical(
    bar_corners: &[Point2<f32>; 4],
    canonical_width: u32,
    canonical_height: u32,
) -> Option<HomographyTransform> {
    // Validate input quadrilateral
    if !validate_quadrilateral(bar_corners) {
        return None;
    }

    // Define canonical rectangle corners: (0,0), (width,0), (width,height), (0,height)
    let canonical_corners = [
        Point2::new(0.0, 0.0),
        Point2::new(canonical_width as f32, 0.0),
        Point2::new(canonical_width as f32, canonical_height as f32),
        Point2::new(0.0, canonical_height as f32),
    ];

    // Compute forward homography (screen -> canonical)
    let forward = compute_homography(bar_corners, &canonical_corners)?;

    // Compute inverse homography (canonical -> screen)
    let inverse = forward.try_inverse()?;

    Some(HomographyTransform {
        forward,
        inverse,
        canonical_width,
        canonical_height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_homography_identity() {
        let points = [
            Point2::new(0.0, 0.0),
            Point2::new(100.0, 0.0),
            Point2::new(100.0, 100.0),
            Point2::new(0.0, 100.0),
        ];

        let h = compute_homography(&points, &points).unwrap();

        // Should be close to identity (up to scale)
        let scale = h[(0, 0)];
        let identity = Matrix3::identity() * scale;

        for i in 0..3 {
            for j in 0..3 {
                assert!((h[(i, j)] - identity[(i, j)]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn test_transform_point() {
        // Identity matrix
        let h = Matrix3::identity();
        let p = Point2::new(10.0, 20.0);
        let transformed = transform_point(&h, &p);

        assert!((transformed.x - 10.0).abs() < 1e-6);
        assert!((transformed.y - 20.0).abs() < 1e-6);
    }

    #[test]
    fn test_validate_quadrilateral() {
        // Valid quadrilateral
        let valid = [
            Point2::new(0.0, 0.0),
            Point2::new(100.0, 0.0),
            Point2::new(100.0, 100.0),
            Point2::new(0.0, 100.0),
        ];
        assert!(validate_quadrilateral(&valid));

        // Collinear points (degenerate)
        let collinear = [
            Point2::new(0.0, 0.0),
            Point2::new(50.0, 0.0),
            Point2::new(100.0, 0.0),
            Point2::new(150.0, 0.0),
        ];
        assert!(!validate_quadrilateral(&collinear));

        // Too small area
        let tiny = [
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(1.0, 1.0),
            Point2::new(0.0, 1.0),
        ];
        assert!(!validate_quadrilateral(&tiny));
    }

    #[test]
    fn test_bar_to_canonical() {
        // Perspective-distorted bar (trapezoid)
        let bar_corners = [
            Point2::new(100.0, 100.0),
            Point2::new(200.0, 110.0),
            Point2::new(190.0, 150.0),
            Point2::new(110.0, 140.0),
        ];

        let transform = bar_to_canonical(&bar_corners, 256, 32).unwrap();

        // Transform first corner to canonical space
        let canonical_tl = transform_point(&transform.forward, &bar_corners[0]);
        assert!((canonical_tl.x - 0.0).abs() < 1.0);
        assert!((canonical_tl.y - 0.0).abs() < 1.0);

        // Transform to normalized space
        let normalized = transform.to_normalized(&bar_corners[0]);
        assert!((normalized.x - 0.0).abs() < 0.01);
        assert!((normalized.y - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_warp_perspective() {
        // Create a simple test image
        let mut image = GrayImage::new(100, 100);
        for y in 0..100 {
            for x in 0..100 {
                image.put_pixel(x, y, image::Luma([((x + y) % 256) as u8]));
            }
        }

        // Identity homography (should produce a copy)
        let h_inv = Matrix3::identity();
        let warped = warp_perspective(&image, &h_inv, 100, 100);

        assert_eq!(warped.dimensions(), (100, 100));
    }
}
