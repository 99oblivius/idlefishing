//! Vision pipeline coordinator -- orchestrates per-frame detection via YOLO.
//!
//! The YOLO object detector is the primary (and only) detection path.
//! This module ties together the detector, perspective correction, internal
//! element analysis, and ROI tracking into a single [`VisionPipeline`] that
//! processes one captured frame at a time and returns a [`VisionResult`].

#[allow(dead_code)]
pub mod bite;
#[allow(dead_code)]
pub mod color;
#[allow(dead_code)]
pub mod edges;
#[allow(dead_code)]
pub mod line_detect;
#[allow(dead_code)]
pub mod perspective;
#[allow(dead_code)]
pub mod radial_symmetry;
#[allow(dead_code)]
pub mod shapes;
#[allow(dead_code)]
pub mod tracker;
pub mod detector;

use image::RgbImage;
use std::time::{Duration, Instant};

use crate::config::VisionConfig;

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

/// Full game state extracted from a single frame by the vision pipeline.
#[derive(Debug, Clone, Default)]
pub struct VisionResult {
    /// Whether a bite indicator (exclamation circle) was detected this frame.
    pub bite_detected: bool,
    /// Full bite detection result (centre, radius, confidence) if detected.
    pub bite: Option<bite::BiteDetection>,
    /// Detected bar pair (skill bar + progress gauge) if found.
    pub bar_pair: Option<shapes::BarPair>,
    /// If the skill-check UI is visible, the extracted state; otherwise `None`.
    pub skill_check: Option<SkillCheckState>,
    /// Wall-clock time spent processing this frame.
    pub processing_time: Duration,
    /// Time spent in YOLO inference (0 if classical pipeline or no inference this frame).
    pub inference_ms: f32,
    /// Whether the CUDA execution provider is active for YOLO.
    pub cuda_active: bool,
}

/// Skill-check state extracted from a single frame.
///
/// Positions are normalised to `[0.0, 1.0]` where `0.0` is the bottom of the
/// respective gauge and `1.0` is the top.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SkillCheckState {
    /// Player bar top edge (0.0 = bottom, 1.0 = top). Clamped to [0,1].
    pub bar_top: f32,
    /// Player bar center (0.0 = bottom, 1.0 = top).
    pub bar_position: f32,
    /// Player bar bottom edge (0.0 = bottom, 1.0 = top). Clamped to [0,1].
    pub bar_bottom: f32,
    /// Smoothed velocity of the player bar center (units per second).
    pub bar_velocity: f32,
    /// Smoothed acceleration of the player bar center (units per second^2).
    pub bar_acceleration: f32,
    /// Fish dot position (0.0 = bottom, 1.0 = top).
    pub dot_position: f32,
    /// Smoothed velocity of the fish dot (units per second).
    pub dot_velocity: f32,
    /// Smoothed acceleration of the fish dot (units per second^2).
    pub dot_acceleration: f32,
    /// Progress gauge fill level (0.0 = empty, 1.0 = full).
    pub progress: f32,
    /// RGB color of the fish dot.
    pub fish_color: [u8; 3],
    /// Timestamp of this observation (relative to pipeline start or an
    /// externally supplied epoch).
    pub timestamp: Duration,

    // -- Debug data for overlay column strip visualization --
    /// Per-row RGB from skill bar center column strip.
    pub debug_skill_strip: Vec<[u8; 3]>,
    /// Per-row RGB from progress bar center column strip.
    pub debug_progress_strip: Vec<[u8; 3]>,
    /// Raw row indices in warped image for debug markers.
    pub debug_skill_gauge_top: u32,
    pub debug_skill_gauge_bottom: u32,
    pub debug_skill_bar_top_row: u32,
    pub debug_skill_bar_bottom_row: u32,
    pub debug_skill_dot_row: u32,
    pub debug_progress_gauge_top: u32,
    pub debug_progress_gauge_bottom: u32,
    pub debug_progress_fill_row: u32,
}

// ---------------------------------------------------------------------------
// Vision pipeline
// ---------------------------------------------------------------------------

/// The main vision pipeline.
///
/// Holds configuration, the ROI / motion tracker, and a frame counter for
/// diagnostics. Construct with [`VisionPipeline::new`] and feed frames via
/// [`VisionPipeline::process_frame`].
pub struct VisionPipeline {
    #[allow(dead_code)]
    config: VisionConfig,
    tracker: tracker::SkillCheckTracker,
    frame_count: u64,
    detector: Option<detector::YoloDetector>,
    last_detection: Option<detector::DetectionResult>,
}

impl VisionPipeline {
    /// Create a new vision pipeline from the given configuration.
    pub fn new(config: VisionConfig) -> Self {
        let tracker = tracker::SkillCheckTracker::new(&config);

        let detector = if config.model_path.is_empty() {
            None
        } else {
            match detector::YoloDetector::load(
                &config.model_path,
                config.model_input_size,
                config.detection_confidence,
            ) {
                Ok(Some(det)) => {
                    tracing::info!("YOLO detector loaded: {}", config.model_path);
                    Some(det)
                }
                Ok(None) => {
                    tracing::warn!(
                        "YOLO model not found at '{}'",
                        config.model_path
                    );
                    None
                }
                Err(e) => {
                    tracing::error!("Failed to load YOLO model: {:#}", e);
                    None
                }
            }
        };

        Self {
            config,
            tracker,
            frame_count: 0,
            detector,
            last_detection: None,
        }
    }

    /// Process a single frame and extract the current game state.
    ///
    /// Uses the YOLO detector to find UI elements, then runs perspective
    /// correction, internal element detection, and tracker updates.
    pub fn process_frame(
        &mut self,
        frame: &RgbImage,
        timestamp: Duration,
    ) -> VisionResult {
        let wall_start = Instant::now();
        self.frame_count += 1;

        if let Some(ref mut det) = self.detector {
            let det_result = match det.detect(frame) {
                Ok(result) => {
                    self.last_detection = Some(result);
                    self.last_detection.as_ref().unwrap()
                }
                Err(e) => {
                    tracing::warn!("YOLO inference failed: {:#}", e);
                    if let Some(ref cached) = self.last_detection {
                        cached
                    } else {
                        &detector::DetectionResult::default()
                    }
                }
            };

            let inference_ms = det.last_inference_ms;
            let cuda_active = det.cuda_active;

            let bite = det_result.bite.clone();
            let bite_detected = bite.is_some();
            let bar_pair = det_result.bar_pair.clone();

            let (skill_check, bar_pair_out) = self.process_bar_pair(
                frame, &bar_pair, 0, 0, 1.0, timestamp,
            );

            return VisionResult {
                bite_detected,
                bite,
                bar_pair: bar_pair_out.or(bar_pair),
                skill_check,
                processing_time: wall_start.elapsed(),
                inference_ms,
                cuda_active,
            };
        }

        // No detector loaded (empty model_path) — return empty result.
        VisionResult {
            bite_detected: false,
            bite: None,
            bar_pair: None,
            skill_check: None,
            processing_time: wall_start.elapsed(),
            inference_ms: 0.0,
            cuda_active: false,
        }
    }

    /// Stages 5-7: perspective correction, internal element detection,
    /// and tracker update.
    ///
    /// `scan_x`/`scan_y` and `inv_scale` map bar-pair coordinates back to
    /// full-frame space. For YOLO detections (already in full-frame coords),
    /// pass `(0, 0, 1.0)`.
    fn process_bar_pair(
        &mut self,
        frame: &RgbImage,
        bar_pair: &Option<shapes::BarPair>,
        scan_x: u32,
        scan_y: u32,
        inv_scale: f32,
        timestamp: Duration,
    ) -> (Option<SkillCheckState>, Option<shapes::BarPair>) {
        let (frame_w, frame_h) = frame.dimensions();
        let mut skill_check: Option<SkillCheckState> = None;
        let mut bar_bounds: Option<(u32, u32, u32, u32)> = None;
        let mut bar_position: Option<f32> = None;
        let mut dot_position: Option<f32> = None;
        let mut progress: Option<f32> = None;
        let mut bar_top_val: Option<f32> = None;
        let mut bar_bottom_val: Option<f32> = None;
        let mut fish_color = [0u8; 3];
        let mut debug_elements: Option<shapes::SkillCheckElements> = None;

        if let Some(pair) = bar_pair {
            tracing::debug!(
                "Pair found: skill area={:.0} corners={:?}, progress area={:.0} corners={:?}",
                pair.skill_bar.area, pair.skill_bar.corners,
                pair.progress_bar.area, pair.progress_bar.corners,
            );
            let skill_corners = &pair.skill_bar.corners;
            let progress_corners = &pair.progress_bar.corners;

            // Combined bounding box across both bars (in scan-image space).
            let all_x: Vec<f32> = skill_corners
                .iter()
                .chain(progress_corners.iter())
                .map(|p| p.x)
                .collect();
            let all_y: Vec<f32> = skill_corners
                .iter()
                .chain(progress_corners.iter())
                .map(|p| p.y)
                .collect();

            let bb_min_x = all_x.iter().cloned().fold(f32::MAX, f32::min);
            let bb_min_y = all_y.iter().cloned().fold(f32::MAX, f32::min);
            let bb_max_x = all_x.iter().cloned().fold(f32::MIN, f32::max);
            let bb_max_y = all_y.iter().cloned().fold(f32::MIN, f32::max);

            // Map back to full-frame coordinates.
            bar_bounds = Some((
                ((bb_min_x * inv_scale) as u32).saturating_add(scan_x),
                ((bb_min_y * inv_scale) as u32).saturating_add(scan_y),
                ((bb_max_x - bb_min_x) * inv_scale).ceil() as u32,
                ((bb_max_y - bb_min_y) * inv_scale).ceil() as u32,
            ));

            // Canonical rectangle dimensions for warping.
            const CANONICAL_W: u32 = 20;
            const CANONICAL_H: u32 = 256;

            // Warp the skill bar to canonical space using RGB (not grayscale).
            // Falls back to bounding-box crop + resize if homography fails.
            let skill_warped =
                if let Some(skill_transform) = perspective::bar_to_canonical(
                    skill_corners,
                    CANONICAL_W,
                    CANONICAL_H,
                ) {
                    skill_transform.warp_rgb(frame)
                } else {
                    tracing::debug!("Skill bar homography failed, using bbox crop fallback");
                    crop_corners_to_canonical(frame, skill_corners, CANONICAL_W, CANONICAL_H)
                };

            // Warp the progress bar to canonical space.
            let progress_warped =
                if let Some(prog_transform) = perspective::bar_to_canonical(
                    progress_corners,
                    CANONICAL_W / 2,
                    CANONICAL_H,
                ) {
                    prog_transform.warp_rgb(frame)
                } else {
                    tracing::debug!("Progress bar homography failed, using bbox crop fallback");
                    crop_corners_to_canonical(frame, progress_corners, CANONICAL_W / 2, CANONICAL_H)
                };

            // Detect internal elements via HSV column scan.
            // Always returns debug strips; analysis_ok indicates if positions are valid.
            let elements =
                shapes::detect_internal_elements_rgb(&skill_warped, &progress_warped);

            // Progress fill is always available (decoupled from skill bar analysis).
            progress = Some(elements.progress_fill);

            if elements.analysis_ok {
                tracing::debug!(
                    "Internal elements: bar_top={:.3} bar_center={:.3} bar_bottom={:.3} dot={:.3} progress={:.3} fish_color={:?}",
                    elements.player_bar_top, elements.player_bar_center, elements.player_bar_bottom,
                    elements.fish_dot_position, elements.progress_fill, elements.fish_dot_color,
                );
                bar_top_val = Some(elements.player_bar_top);
                bar_position = Some(elements.player_bar_center);
                bar_bottom_val = Some(elements.player_bar_bottom);
                dot_position = Some(elements.fish_dot_position);
                fish_color = elements.fish_dot_color;
            } else {
                tracing::debug!(
                    "Skill bar HSV analysis failed, progress_fill={:.3}",
                    elements.progress_fill,
                );
            }
            debug_elements = Some(elements);
        }

        // Update tracker FIRST so smoothed positions are available.
        self.tracker.update(
            bar_position,
            dot_position,
            progress,
            bar_bounds,
            (frame_w, frame_h),
            timestamp,
        );

        // Build result — always emit SkillCheckState when we have a detection
        // so debug strips reach the overlay even if skill bar HSV analysis failed.
        if debug_elements.is_some() || (bar_position.is_some() && dot_position.is_some()) {
            let smoothed_bar = self.tracker.bar_motion.smoothed_position()
                .unwrap_or_else(|| bar_position.unwrap_or(0.0));
            let smoothed_dot = self.tracker.dot_motion.smoothed_position()
                .unwrap_or_else(|| dot_position.unwrap_or(0.0));

            let (bt, bb) = if let Some(raw_center) = bar_position {
                let offset = smoothed_bar - raw_center;
                (
                    bar_top_val.unwrap_or(smoothed_bar) + offset,
                    bar_bottom_val.unwrap_or(smoothed_bar) + offset,
                )
            } else {
                (smoothed_bar, smoothed_bar)
            };

            let (dss, dps, dsgt, dsgb, dsbtr, dsbbr, dsdr, dpgt, dpgb, dpfr) =
                if let Some(ref el) = debug_elements {
                    (
                        el.debug_skill_strip.clone(),
                        el.debug_progress_strip.clone(),
                        el.skill_gauge_top_row,
                        el.skill_gauge_bottom_row,
                        el.skill_bar_top_row,
                        el.skill_bar_bottom_row,
                        el.skill_dot_row,
                        el.progress_gauge_top_row,
                        el.progress_gauge_bottom_row,
                        el.progress_fill_row,
                    )
                } else {
                    (Vec::new(), Vec::new(), 0, 0, 0, 0, 0, 0, 0, 0)
                };

            skill_check = Some(SkillCheckState {
                bar_top: bt.clamp(0.0, 1.0),
                bar_position: smoothed_bar,
                bar_bottom: bb.clamp(0.0, 1.0),
                bar_velocity: self.tracker.bar_motion.velocity(),
                bar_acceleration: self.tracker.bar_motion.acceleration(),
                dot_position: smoothed_dot,
                dot_velocity: self.tracker.dot_motion.velocity(),
                dot_acceleration: self.tracker.dot_motion.acceleration(),
                progress: progress.unwrap_or(0.0),
                fish_color,
                timestamp,
                debug_skill_strip: dss,
                debug_progress_strip: dps,
                debug_skill_gauge_top: dsgt,
                debug_skill_gauge_bottom: dsgb,
                debug_skill_bar_top_row: dsbtr,
                debug_skill_bar_bottom_row: dsbbr,
                debug_skill_dot_row: dsdr,
                debug_progress_gauge_top: dpgt,
                debug_progress_gauge_bottom: dpgb,
                debug_progress_fill_row: dpfr,
            });
        }

        (skill_check, bar_pair.clone())
    }

    /// Return the current frame count (number of frames processed so far).
    #[allow(dead_code)]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Check whether the pipeline is actively tracking the skill-check UI.
    #[allow(dead_code)]
    pub fn is_tracking(&self) -> bool {
        self.tracker.is_tracking()
    }

    /// Reset all tracking state (e.g. after the skill check ends or is lost).
    #[allow(dead_code)]
    pub fn reset_tracking(&mut self) {
        self.tracker.reset();
    }
}

/// Fallback when homography fails: crop the bounding box of the 4 corners
/// from the frame and resize to canonical dimensions. Gives real pixel data
/// instead of a black image.
fn crop_corners_to_canonical(
    frame: &image::RgbImage,
    corners: &[nalgebra::Point2<f32>; 4],
    canonical_w: u32,
    canonical_h: u32,
) -> image::RgbImage {
    let fw = frame.width();
    let fh = frame.height();

    let min_x = corners.iter().map(|c| c.x).fold(f32::MAX, f32::min).max(0.0) as u32;
    let min_y = corners.iter().map(|c| c.y).fold(f32::MAX, f32::min).max(0.0) as u32;
    let max_x = (corners.iter().map(|c| c.x).fold(f32::MIN, f32::max).ceil() as u32).min(fw);
    let max_y = (corners.iter().map(|c| c.y).fold(f32::MIN, f32::max).ceil() as u32).min(fh);

    let crop_w = max_x.saturating_sub(min_x).max(1);
    let crop_h = max_y.saturating_sub(min_y).max(1);

    let cropped = image::imageops::crop_imm(frame, min_x, min_y, crop_w, crop_h).to_image();
    image::imageops::resize(&cropped, canonical_w, canonical_h, image::imageops::FilterType::Triangle)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn default_config() -> VisionConfig {
        VisionConfig::default()
    }

    #[test]
    fn test_pipeline_construction() {
        let pipeline = VisionPipeline::new(default_config());
        assert_eq!(pipeline.frame_count(), 0);
        assert!(!pipeline.is_tracking());
    }

    #[test]
    fn test_pipeline_process_blank_frame() {
        let mut pipeline = VisionPipeline::new(default_config());
        let frame = RgbImage::from_pixel(320, 240, Rgb([0, 0, 0]));
        let result = pipeline.process_frame(&frame, Duration::from_millis(0));
        assert!(!result.bite_detected);
        assert!(result.skill_check.is_none());
        assert_eq!(pipeline.frame_count(), 1);
    }

    #[test]
    fn test_pipeline_process_uniform_frame() {
        let mut pipeline = VisionPipeline::new(default_config());
        let frame = RgbImage::from_pixel(320, 240, Rgb([128, 128, 128]));
        let result = pipeline.process_frame(&frame, Duration::from_millis(33));
        assert!(!result.bite_detected);
        assert!(result.skill_check.is_none());
        assert_eq!(pipeline.frame_count(), 1);
    }

    #[test]
    fn test_pipeline_multiple_frames() {
        let mut pipeline = VisionPipeline::new(default_config());
        let frame = RgbImage::from_pixel(160, 120, Rgb([64, 64, 64]));
        for i in 0..5 {
            let ts = Duration::from_millis(i * 33);
            let _ = pipeline.process_frame(&frame, ts);
        }
        assert_eq!(pipeline.frame_count(), 5);
    }

    #[test]
    fn test_pipeline_reset_tracking() {
        let mut pipeline = VisionPipeline::new(default_config());
        pipeline.reset_tracking();
        assert!(!pipeline.is_tracking());
    }
}
