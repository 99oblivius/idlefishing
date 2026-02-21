//! Quadrilateral detection, parallel pair finding, and internal element detection
//! for the VRChat fishing skill-check vision pipeline.

use nalgebra::Point2;


// ---------------------------------------------------------------------------
// 1. Quadrilateral struct
// ---------------------------------------------------------------------------

/// A detected quadrilateral with corners in canonical order.
#[derive(Debug, Clone)]
pub struct Quadrilateral {
    /// Corners ordered: top-left, top-right, bottom-right, bottom-left.
    pub corners: [Point2<f32>; 4],
    /// Area of the quadrilateral in pixels squared.
    pub area: f32,
    /// Aspect ratio: length of the longer side pair divided by the shorter.
    #[allow(dead_code)]
    pub aspect_ratio: f32,
}

impl Quadrilateral {}

// ---------------------------------------------------------------------------
// 2. Parallel pair finder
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

// ---------------------------------------------------------------------------
// 3. Internal element detection
// ---------------------------------------------------------------------------

/// Detected elements within the de-skewed (canonical) skill-check bar images.
#[derive(Debug, Clone)]
pub struct SkillCheckElements {
    /// Progress gauge fill level, 0.0 = empty, 1.0 = full.
    pub progress_fill: f32,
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
    /// Binary green classification mask: white = classified as green, black = not.
    pub debug_progress_green_mask: Vec<[u8; 3]>,
    /// Raw 2D sampled grid for skill bar: `[row][col]` RGB pixels.
    pub debug_skill_grid: Vec<Vec<[u8; 3]>>,
}

/// Detect the player bar, fish dot, and progress fill from pre-computed
/// HSV row profiles of the skill-check bar and progress gauge.
///
/// This is the shared analysis core used by both the homography-warped
/// pipeline and the long-edge anchored profile sampler.
pub fn detect_internal_elements_from_profiles(
    skill_profile: Vec<HsvRow>,
    mut progress_profile: Vec<HsvRow>,
) -> SkillCheckElements {
    // Capture debug RGB strips before normalization (original colors).
    let debug_skill_strip: Vec<[u8; 3]> = skill_profile.iter()
        .map(|px| [px.r, px.g, px.b])
        .collect();
    let debug_progress_strip: Vec<[u8; 3]> = progress_profile.iter()
        .map(|px| [px.r, px.g, px.b])
        .collect();

    let progress_h = progress_profile.len() as u32;

    // Default result with debug strips always populated.
    let mut result = SkillCheckElements {
        progress_fill: 0.0,
        progress_gauge_top_row: 0,
        progress_gauge_bottom_row: 0,
        debug_skill_strip,
        debug_progress_strip,
        skill_bar_top_row: 0,
        skill_bar_bottom_row: 0,
        skill_dot_row: 0,
        progress_fill_row: 0,
        debug_progress_green_mask: Vec::new(),
        debug_skill_grid: Vec::new(),
    };

    // Normalize V to peak brightness within non-border pixels.
    normalize_profile_brightness(&mut progress_profile);

    // Build binary green classification mask (after normalization, matching analysis).
    result.debug_progress_green_mask = progress_profile.iter()
        .map(|px| {
            if classify_progress_pixel(px) == ProgressPixel::Green {
                [255, 255, 255]
            } else {
                [0, 0, 0]
            }
        })
        .collect();

    // --- Progress bar analysis (classical, always runs) ---
    // NOTE: This classical HSV green-fill detection works perfectly and should
    // remain as-is. Do NOT replace with CNN inference.
    if !progress_profile.is_empty() {
        let progress_result = analyze_progress_bar(&progress_profile, progress_h);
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

    result
}

// ---------------------------------------------------------------------------
// HSV helpers
// ---------------------------------------------------------------------------

/// Per-row HSV + original RGB from averaging a central column strip.
#[derive(Clone, Copy)]
pub(crate) struct HsvRow {
    pub(crate) h: f32,  // 0..360
    pub(crate) s: f32,  // 0..1
    pub(crate) v: f32,  // 0..1
    pub(crate) r: u8,
    pub(crate) g: u8,
    pub(crate) b: u8,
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
pub(crate) fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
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

/// Result of progress bar column analysis.
struct ProgressBarResult {
    gauge_top: u32,
    gauge_bottom: u32,
    filled_rows: u32,
    /// Row where green fill begins (scanning from bottom up).
    fill_boundary_row: u32,
}

/// Classify a pixel row for the progress bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgressPixel {
    Grey,   // unfilled gauge region
    Green,  // filled gauge region
}

fn classify_progress_pixel(px: &HsvRow) -> ProgressPixel {
    // Green fill: hue 60°–165° (covers pastel, algae, and lime greens),
    // any saturation above near-zero, and value above 30% (not too dark).
    if px.h >= 60.0 && px.h <= 165.0 && px.s > 0.02 && px.v > 0.30 {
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

    // Trim YOLO bounding-box overshoot: the detected quad includes
    // non-fillable frame/border pixels at top and bottom.
    const TRIM_TOP: usize = 15;
    const TRIM_BOTTOM: usize = 20;
    let gauge_top = TRIM_TOP.min(profile.len().saturating_sub(1));
    let gauge_bottom = profile.len().saturating_sub(1 + TRIM_BOTTOM).max(gauge_top + 1);

    let classes: Vec<ProgressPixel> = profile.iter().map(classify_progress_pixel).collect();

    // Find the highest (topmost) green row within the trimmed gauge bounds
    // that has at least MIN_GREEN_RUN consecutive green rows below it.
    // This prevents false positives from green-tinted background leakage.
    const MIN_GREEN_RUN: usize = 20;

    let mut highest_green: Option<usize> = None;
    for i in gauge_top..=gauge_bottom {
        if classes[i] != ProgressPixel::Green {
            continue;
        }
        // Check that at least MIN_GREEN_RUN rows starting from i are green
        let run_end = (i + MIN_GREEN_RUN).min(gauge_bottom + 1);
        let run_ok = classes[i..run_end].iter().all(|c| *c == ProgressPixel::Green);
        if run_ok || (gauge_bottom + 1 - i) < MIN_GREEN_RUN {
            // Accept short runs only if we're near the bottom (small fill)
            let green_count = classes[i..=gauge_bottom].iter().filter(|c| **c == ProgressPixel::Green).count();
            if run_ok || green_count >= (gauge_bottom + 1 - i) / 2 {
                highest_green = Some(i);
                break;
            }
        }
    }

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
