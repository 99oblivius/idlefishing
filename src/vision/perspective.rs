//! Bar profile sampling via long-edge lerp.

use image::{Rgb, RgbImage};
use nalgebra::Point2;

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
