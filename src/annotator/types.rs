//! Data types and constants for the annotator module.

use serde::{Deserialize, Serialize};

use crate::config::AnnotatorMode;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// A single annotation (bounding quadrilateral + class).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Annotation {
    pub class: u8,
    pub label: String,
    /// Four corners: TL, TR, BR, BL in pixel coordinates.
    pub corners: [[f64; 2]; 4],
}

/// JSON sidecar format written alongside each image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct LabelSidecar {
    pub width: u32,
    pub height: u32,
    pub annotations: Vec<Annotation>,
}

// ---------------------------------------------------------------------------
// Training mode / Profiler types
// ---------------------------------------------------------------------------

/// Which training workflow is active in the annotator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TrainingMode {
    /// YOLO bounding-box annotation (existing default behavior).
    Detector,
    /// Bar-analysis scalar labeling on 20x256 profile images.
    Profiler,
    /// Gameplay RL training (unimplemented -- greyed out).
    Agent,
}

impl TrainingMode {
    pub(super) fn from_annotator_mode(mode: AnnotatorMode) -> Self {
        match mode {
            AnnotatorMode::Profiler => TrainingMode::Profiler,
            AnnotatorMode::Agent => TrainingMode::Agent,
            AnnotatorMode::Detector => TrainingMode::Detector,
        }
    }
}

/// Label data for a single profiler frame (JSON sidecar).
/// Only the three scalar positions matter for CNN training.
/// Old files may contain extra keys (skill_corners, progress_corners)
/// which are silently ignored on load thanks to default serde behavior.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ProfilerLabel {
    pub bar_top: Option<f32>,
    pub bar_bottom: Option<f32>,
    pub fish: Option<f32>,
    #[serde(skip)]
    pub modified: bool,
}

/// What kind of drag is in progress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DragMode {
    /// Dragging a single corner: (annotation_idx, corner_idx)
    Corner(usize, usize),
    /// Dragging an edge along its orthogonal: (annotation_idx, edge_idx, last_img_x, last_img_y)
    /// Edge i connects corners[i] and corners[(i+1)%4].
    Edge(usize, usize, f64, f64),
    /// Panning an entire quad: (annotation_idx, last_img_x, last_img_y)
    Pan(usize, f64, f64),
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

pub(super) const CLASS_NAMES: [&str; 3] = ["bite", "skillbar", "progressbar"];
pub(super) const CLASS_COLORS: [(f64, f64, f64); 3] = [
    (1.0, 0.2, 0.2), // red = bite
    (0.2, 1.0, 0.2), // green = skillbar
    (0.3, 0.3, 1.0), // blue = progressbar
];
pub(super) const CORNER_RADIUS: f64 = 8.0;
pub(super) const GRAB_RADIUS: f64 = 15.0;

/// Prepare the dataset for training: convert labels, shuffle, split into train/val.
/// The `log` callback receives progress messages for display in the console.
pub(super) const AUG_SUFFIXES: &[&str] = &["_hflip", "_vflip", "_rot90", "_rot180", "_rot270"];
