//! Vision pipeline coordinator -- orchestrates per-frame detection via YOLO.
//!
//! The YOLO object detector is the primary (and only) detection path.
//! This module ties together the detector, perspective correction, internal
//! element analysis, and ROI tracking into a single [`VisionPipeline`] that
//! processes one captured frame at a time and returns a [`VisionResult`].

pub mod biquad;
pub mod bite;
pub mod perspective;
pub mod shapes;
pub mod tracker;
pub mod detector;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use image::RgbImage;
use std::time::{Duration, Instant};

use crate::config::VisionConfig;
use crate::trainer::bar_cnn::BarCnnModel;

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

/// Player bar state (smoothed positions and dynamics).
#[derive(Debug, Clone)]
pub struct BarState {
    /// Top edge (0.0 = bottom, 1.0 = top). Clamped to [0,1].
    pub top: f32,
    /// Center position (0.0 = bottom, 1.0 = top).
    pub position: f32,
    /// Bottom edge (0.0 = bottom, 1.0 = top). Clamped to [0,1].
    pub bottom: f32,
    /// Smoothed velocity (units per second).
    pub velocity: f32,
    /// Smoothed acceleration (units per second²).
    pub acceleration: f32,
}

/// Fish dot state (smoothed position and dynamics).
#[derive(Debug, Clone)]
pub struct FishState {
    /// Position (0.0 = bottom, 1.0 = top).
    pub position: f32,
    /// Smoothed velocity (units per second).
    pub velocity: f32,
    /// Smoothed acceleration (units per second²).
    pub acceleration: f32,
}

/// Raw (unfiltered) positions before biquad filtering, for ghost overlay.
#[derive(Debug, Clone, Default)]
pub struct RawPositions {
    pub bar_position: f32,
    pub bar_top: f32,
    pub bar_bottom: f32,
    pub dot_position: f32,
}

/// Debug data for overlay column strip visualization.
#[derive(Debug, Clone, Default)]
pub struct DebugData {
    /// Per-row RGB from skill bar center column strip.
    pub skill_strip: Vec<[u8; 3]>,
    /// Per-row RGB from progress bar center column strip.
    pub progress_strip: Vec<[u8; 3]>,
    /// Raw row indices in warped image for debug markers.
    pub skill_bar_top_row: u32,
    pub skill_bar_bottom_row: u32,
    pub skill_dot_row: u32,
    pub progress_gauge_top: u32,
    pub progress_gauge_bottom: u32,
    pub progress_fill_row: u32,
    /// Binary green classification mask for progress bar debugging.
    pub progress_green_mask: Vec<[u8; 3]>,
    /// Raw 2D sampled grid for skill bar: `[row][col]` RGB pixels.
    pub skill_grid: Vec<Vec<[u8; 3]>>,
}

/// Skill-check state extracted from a single frame.
///
/// Positions are normalised to `[0.0, 1.0]` where `0.0` is the bottom of the
/// respective gauge and `1.0` is the top.
#[derive(Debug, Clone)]
pub struct SkillCheckState {
    /// Player bar state (position, edges, velocity, acceleration).
    pub bar: BarState,
    /// Fish dot state (position, velocity, acceleration).
    pub fish: FishState,
    /// Progress gauge fill level (0.0 = empty, 1.0 = full).
    pub progress: f32,
    /// Raw (unfiltered) positions for ghost overlay.
    pub raw: RawPositions,
    /// Debug data for overlay column strip visualization.
    pub debug: DebugData,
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
    tracker: tracker::SkillCheckTracker,
    frame_count: u64,
    detector: Option<detector::YoloDetector>,
    last_detection: Option<detector::DetectionResult>,
    /// Bar profiler CNN for bar/fish position inference (replaces classical HSV).
    bar_cnn: Option<BarCnnModel>,
    /// Candle device for bar CNN inference.
    bar_cnn_device: Device,
}

impl VisionPipeline {
    /// Create a new vision pipeline from the given configuration.
    pub fn new(config: VisionConfig) -> Self {
        let tracker = tracker::SkillCheckTracker::new(&config);

        let detector = if config.model_path.as_os_str().is_empty() {
            None
        } else {
            match detector::YoloDetector::load(
                &config.model_path,
                config.model_input_size,
                config.detection_confidence,
                config.bite_confidence,
                config.bar_confidence,
            ) {
                Ok(Some(det)) => {
                    tracing::info!("YOLO detector loaded: {}", config.model_path.display());
                    Some(det)
                }
                Ok(None) => {
                    tracing::warn!(
                        "YOLO model not found at '{}'",
                        config.model_path.display()
                    );
                    None
                }
                Err(e) => {
                    tracing::error!("Failed to load YOLO model: {:#}", e);
                    None
                }
            }
        };

        // Load bar profiler CNN if configured.
        let (bar_cnn, bar_cnn_device) = if !config.bar_cnn_path.as_os_str().is_empty()
            && config.bar_cnn_path.exists()
        {
            let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
            let mut varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
            match BarCnnModel::new(vb) {
                Ok(model) => {
                    match varmap.load(&config.bar_cnn_path) {
                        Ok(()) => {
                            tracing::info!("Bar CNN loaded: {}", config.bar_cnn_path.display());
                            (Some(model), device)
                        }
                        Err(e) => {
                            tracing::error!("Failed to load bar CNN weights: {:#}", e);
                            (None, device)
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Failed to create bar CNN model: {:#}", e);
                    (None, device)
                }
            }
        } else {
            if !config.bar_cnn_path.as_os_str().is_empty() {
                tracing::warn!("Bar CNN model not found at '{}'", config.bar_cnn_path.display());
            }
            (None, Device::Cpu)
        };

        Self {
            tracker,
            frame_count: 0,
            detector,
            last_detection: None,
            bar_cnn,
            bar_cnn_device,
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
                    // SAFETY: just assigned Some on the line above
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

            // Default positions used for training data when CNN hasn't run yet.
            bar_position = Some(0.5);
            dot_position = Some(0.5);
            bar_top_val = Some(0.75);
            bar_bottom_val = Some(0.25);

            // Sample 1D HSV profiles along long edges (no homography needed).
            const PROFILE_ROWS: u32 = 256;
            const SKILL_SAMPLES: u32 = 20;
            const PROGRESS_SAMPLES: u32 = 10;

            let skill_sample = perspective::sample_bar_profile(
                frame, skill_corners, PROFILE_ROWS, SKILL_SAMPLES,
            );
            let progress_sample = perspective::sample_bar_profile(
                frame, progress_corners, PROFILE_ROWS, PROGRESS_SAMPLES,
            );

            // Classical pipeline runs only for progress fill + debug strip data.
            let mut elements = shapes::detect_internal_elements_from_profiles(
                skill_sample.profile, progress_sample.profile,
            );
            progress = Some(elements.progress_fill);

            // Bar/fish detection: CNN only (no classical fallback).
            if let Some(ref model) = self.bar_cnn {
                match Self::grid_to_tensor(&skill_sample.raw_grid, &self.bar_cnn_device) {
                    Ok(img_tensor) => {
                        match crate::trainer::bar_cnn::infer(model, &img_tensor) {
                            Ok([bt, bb, f]) => {
                                let h = skill_sample.raw_grid.len() as f32;

                                tracing::debug!(
                                    "Bar CNN: bt={:.3} bb={:.3} fish={:.3} progress={:.3}",
                                    bt, bb, f, elements.progress_fill,
                                );

                                bar_top_val = Some(bt);
                                bar_position = Some((bt + bb) / 2.0);
                                bar_bottom_val = Some(bb);
                                dot_position = Some(f);

                                // Debug markers: map [0,1] directly to row indices
                                // CNN values are 1.0=top, 0.0=bottom
                                let to_row = |v: f32| {
                                    ((1.0 - v) * (h - 1.0)).round().clamp(0.0, h - 1.0) as u32
                                };
                                elements.skill_bar_top_row = to_row(bt);
                                elements.skill_bar_bottom_row = to_row(bb);
                                elements.skill_dot_row = to_row(f);
                            }
                            Err(e) => {
                                tracing::warn!("Bar CNN inference failed: {:#}", e);
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Bar CNN tensor build failed: {:#}", e);
                    }
                }
            }
            elements.debug_skill_grid = skill_sample.raw_grid;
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

            let (
                d_skill_strip, d_progress_strip,
                d_bar_top_row, d_bar_bottom_row, d_dot_row,
                d_gauge_top, d_gauge_bottom, d_fill_row,
                d_green_mask, d_skill_grid,
            ) = match debug_elements.take() {
                Some(e) => (
                    e.debug_skill_strip, e.debug_progress_strip,
                    e.skill_bar_top_row, e.skill_bar_bottom_row, e.skill_dot_row,
                    e.progress_gauge_top_row, e.progress_gauge_bottom_row, e.progress_fill_row,
                    e.debug_progress_green_mask, e.debug_skill_grid,
                ),
                None => (Vec::new(), Vec::new(), 0, 0, 0, 0, 0, 0, Vec::new(), Vec::new()),
            };
            skill_check = Some(SkillCheckState {
                bar: BarState {
                    top: bt.clamp(0.0, 1.0),
                    position: smoothed_bar,
                    bottom: bb.clamp(0.0, 1.0),
                    velocity: self.tracker.bar_motion.velocity(),
                    acceleration: self.tracker.bar_motion.acceleration(),
                },
                fish: FishState {
                    position: smoothed_dot,
                    velocity: self.tracker.dot_motion.velocity(),
                    acceleration: self.tracker.dot_motion.acceleration(),
                },
                progress: progress.unwrap_or(0.0),
                raw: RawPositions {
                    bar_position: bar_position.unwrap_or(0.0),
                    bar_top: bar_top_val.unwrap_or(0.0),
                    bar_bottom: bar_bottom_val.unwrap_or(0.0),
                    dot_position: dot_position.unwrap_or(0.0),
                },
                debug: DebugData {
                    skill_strip: d_skill_strip,
                    progress_strip: d_progress_strip,
                    skill_bar_top_row: d_bar_top_row,
                    skill_bar_bottom_row: d_bar_bottom_row,
                    skill_dot_row: d_dot_row,
                    progress_gauge_top: d_gauge_top,
                    progress_gauge_bottom: d_gauge_bottom,
                    progress_fill_row: d_fill_row,
                    progress_green_mask: d_green_mask,
                    skill_grid: d_skill_grid,
                },
            });
        }

        (skill_check, bar_pair.clone())
    }

    pub fn set_bite_confidence(&mut self, threshold: f32) {
        if let Some(ref mut det) = self.detector {
            det.set_bite_confidence(threshold);
        }
    }

    pub fn set_bar_confidence(&mut self, threshold: f32) {
        if let Some(ref mut det) = self.detector {
            det.set_bar_confidence(threshold);
        }
    }

    /// Convert a raw 2D RGB grid `[row][col]` into a `(1, 3, H, W)` f32 tensor.
    fn grid_to_tensor(
        grid: &[Vec<[u8; 3]>],
        device: &Device,
    ) -> anyhow::Result<Tensor> {
        let h = grid.len();
        if h == 0 {
            anyhow::bail!("empty grid");
        }
        let w = grid[0].len();
        if w == 0 {
            anyhow::bail!("empty grid row");
        }

        // Build CHW f32 buffer normalized to [0,1]
        let mut chw = vec![0.0f32; 3 * h * w];
        for y in 0..h {
            let row = &grid[y];
            for x in 0..w.min(row.len()) {
                let px = row[x];
                let idx = y * w + x;
                chw[idx] = px[0] as f32 / 255.0;           // R
                chw[h * w + idx] = px[1] as f32 / 255.0;   // G
                chw[2 * h * w + idx] = px[2] as f32 / 255.0; // B
            }
        }

        let tensor = Tensor::from_vec(chw, (1, 3, h, w), device)?;
        Ok(tensor)
    }

    /// Return the current frame count (number of frames processed so far).
    #[cfg(test)]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Check whether the pipeline is actively tracking the skill-check UI.
    #[cfg(test)]
    pub fn is_tracking(&self) -> bool {
        self.tracker.is_tracking()
    }

    /// Reset all tracking state (e.g. after the skill check ends or is lost).
    #[cfg(test)]
    pub fn reset_tracking(&mut self) {
        self.tracker.reset();
    }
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
