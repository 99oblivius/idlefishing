//! HSV color utilities for secondary disambiguation.

use image::RgbImage;

/// Convert an RGB pixel to HSV.
///
/// Returns (hue: 0-360, saturation: 0-1, value: 0-1).
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;

    let cmax = rf.max(gf).max(bf);
    let cmin = rf.min(gf).min(bf);
    let delta = cmax - cmin;

    // Hue
    let hue = if delta < f32::EPSILON {
        0.0
    } else if (cmax - rf).abs() < f32::EPSILON {
        60.0 * (((gf - bf) / delta) % 6.0)
    } else if (cmax - gf).abs() < f32::EPSILON {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };

    // Normalize hue to [0, 360)
    let hue = if hue < 0.0 { hue + 360.0 } else { hue };

    // Saturation
    let sat = if cmax < f32::EPSILON { 0.0 } else { delta / cmax };

    // Value
    let val = cmax;

    (hue, sat, val)
}

/// Check if a region's average hue falls within a range.
///
/// Samples every pixel in the rectangle `(x, y, width, height)` and computes
/// the circular mean of hue values (weighted by saturation to ignore gray
/// pixels). Returns `true` if the mean hue is within `[hue_min, hue_max]`.
///
/// Handles wrap-around: if `hue_min > hue_max`, the range is interpreted as
/// wrapping around 360 (e.g., 350..10 matches both 355 and 5).
pub fn region_hue_in_range(
    image: &RgbImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    hue_min: f32,
    hue_max: f32,
) -> bool {
    let (img_w, img_h) = image.dimensions();
    let x_end = (x + width).min(img_w);
    let y_end = (y + height).min(img_h);

    if x >= img_w || y >= img_h || x_end <= x || y_end <= y {
        return false;
    }

    // Use circular mean via sin/cos accumulation to handle hue wrap-around.
    let mut sin_sum = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut weight_sum = 0.0f64;

    for py in y..y_end {
        for px in x..x_end {
            let pixel = image.get_pixel(px, py);
            let (h, s, _v) = rgb_to_hsv(pixel[0], pixel[1], pixel[2]);
            // Weight by saturation so achromatic pixels don't skew the mean.
            let w = s as f64;
            let rad = (h as f64).to_radians();
            sin_sum += rad.sin() * w;
            cos_sum += rad.cos() * w;
            weight_sum += w;
        }
    }

    if weight_sum < f64::EPSILON {
        // Region is entirely achromatic; no meaningful hue.
        return false;
    }

    let mean_rad = sin_sum.atan2(cos_sum);
    let mean_hue = ((mean_rad.to_degrees() + 360.0) % 360.0) as f32;

    if hue_min <= hue_max {
        mean_hue >= hue_min && mean_hue <= hue_max
    } else {
        // Wrap-around range (e.g., 350..10)
        mean_hue >= hue_min || mean_hue <= hue_max
    }
}

/// Compute the average brightness (luma) of a rectangular region.
///
/// Uses the standard Rec. 709 luminance formula:
///   Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
///
/// Returns a value in `[0.0, 255.0]`. If the region is empty or entirely
/// outside the image, returns 0.0.
pub fn region_average_brightness(
    image: &RgbImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> f32 {
    let (img_w, img_h) = image.dimensions();
    let x_end = (x + width).min(img_w);
    let y_end = (y + height).min(img_h);

    if x >= img_w || y >= img_h || x_end <= x || y_end <= y {
        return 0.0;
    }

    let mut sum = 0.0f64;
    let mut count = 0u64;

    for py in y..y_end {
        for px in x..x_end {
            let pixel = image.get_pixel(px, py);
            let luma = 0.2126 * pixel[0] as f64
                + 0.7152 * pixel[1] as f64
                + 0.0722 * pixel[2] as f64;
            sum += luma;
            count += 1;
        }
    }

    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_to_hsv_red() {
        let (h, s, v) = rgb_to_hsv(255, 0, 0);
        assert!((h - 0.0).abs() < 1.0, "Red hue should be ~0, got {}", h);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_green() {
        let (h, s, v) = rgb_to_hsv(0, 255, 0);
        assert!((h - 120.0).abs() < 1.0, "Green hue should be ~120, got {}", h);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_blue() {
        let (h, s, v) = rgb_to_hsv(0, 0, 255);
        assert!((h - 240.0).abs() < 1.0, "Blue hue should be ~240, got {}", h);
        assert!((s - 1.0).abs() < 0.01);
        assert!((v - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_rgb_to_hsv_white() {
        let (h, s, v) = rgb_to_hsv(255, 255, 255);
        assert!((s - 0.0).abs() < 0.01, "White saturation should be 0");
        assert!((v - 1.0).abs() < 0.01, "White value should be 1");
        // Hue is undefined for achromatic; we return 0.
        let _ = h;
    }

    #[test]
    fn test_rgb_to_hsv_black() {
        let (h, s, v) = rgb_to_hsv(0, 0, 0);
        assert!((v - 0.0).abs() < 0.01);
        let _ = (h, s);
    }

    #[test]
    fn test_region_average_brightness() {
        // 2x2 white image => brightness 255
        let img = RgbImage::from_fn(2, 2, |_x, _y| image::Rgb([255, 255, 255]));
        let b = region_average_brightness(&img, 0, 0, 2, 2);
        assert!((b - 255.0).abs() < 0.5, "White image brightness should be ~255, got {}", b);
    }

    #[test]
    fn test_region_average_brightness_black() {
        let img = RgbImage::from_fn(2, 2, |_x, _y| image::Rgb([0, 0, 0]));
        let b = region_average_brightness(&img, 0, 0, 2, 2);
        assert!((b - 0.0).abs() < 0.5);
    }

    #[test]
    fn test_region_hue_in_range_red() {
        // Pure red image, check hue in [350, 10] (wrapping)
        let img = RgbImage::from_fn(4, 4, |_x, _y| image::Rgb([255, 0, 0]));
        assert!(region_hue_in_range(&img, 0, 0, 4, 4, 350.0, 10.0));
        assert!(!region_hue_in_range(&img, 0, 0, 4, 4, 100.0, 200.0));
    }

    #[test]
    fn test_region_out_of_bounds() {
        let img = RgbImage::from_fn(4, 4, |_x, _y| image::Rgb([128, 128, 128]));
        // Completely outside
        let b = region_average_brightness(&img, 10, 10, 2, 2);
        assert!((b - 0.0).abs() < 0.01);
    }
}
