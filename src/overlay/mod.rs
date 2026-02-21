//! Layer-shell overlay window.
//!
//! Provides a transparent GTK4 overlay that renders debug information
//! (captured frames, game state, detected contours) on top of the desktop
//! using the wlr-layer-shell protocol.

pub mod renderer;

use std::sync::Arc;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// A detected shape to draw as a debug overlay.
#[derive(Clone, Debug)]
pub struct DetectedShape {
    /// Sequence of (x, y) vertices forming the outline.
    pub vertices: Vec<(f64, f64)>,
    /// RGBA colour for the outline (each component 0.0..1.0).
    pub color: (f64, f64, f64, f64),
    /// Optional label drawn next to the first vertex.
    pub label: Option<String>,
}

/// A debug pixel strip (vertical column of colors with markers).
#[derive(Clone, Debug)]
pub struct DebugStrip {
    /// Human-readable label for this strip.
    pub label: String,
    /// Per-row RGB pixel values (index 0 = top of warped image).
    pub pixels: Vec<[u8; 3]>,
    /// Optional second column of pixels drawn side-by-side with the first.
    /// When present, the strip is rendered as two narrow sub-columns.
    pub secondary_pixels: Option<Vec<[u8; 3]>>,
    /// Optional 2D pixel grid: `[row][col]` RGB. When present, rendered as
    /// the full sampled quad instead of the averaged 1D `pixels`.
    pub pixel_grid: Option<Vec<Vec<[u8; 3]>>>,
    /// Horizontal markers overlaid on the strip at specific rows.
    pub markers: Vec<DebugMarker>,
}

/// A single horizontal marker in a debug strip.
#[derive(Clone, Debug)]
pub struct DebugMarker {
    /// Row index in the pixel strip.
    pub row: u32,
    /// RGBA colour for the marker line.
    pub color: (f64, f64, f64, f64),
    /// Optional short label to the right.
    pub label: Option<String>,
}

/// Complete snapshot of everything the overlay should render for one frame.
#[derive(Clone)]
pub struct OverlayState {
    // -- captured frame --
    /// Latest captured frame (RGB8).  `None` means "no frame yet".
    /// Wrapped in Arc to avoid expensive deep copies (~6 MB per frame).
    pub frame: Option<Arc<image::RgbImage>>,

    // -- game state info --
    pub phase: String,
    pub progress: f32,
    pub fps: f32,

    // -- window geometry (screen coords of the game window) --
    pub window_x: f64,
    pub window_y: f64,
    pub window_w: f64,
    pub window_h: f64,
    pub monitor_name: Option<String>,

    // -- inference diagnostics --
    pub inference_ms: f32,
    pub cuda_active: bool,

    // -- debug drawing --
    pub shapes: Vec<DetectedShape>,
    /// Debug pixel strip columns for visualizing internal element detection.
    pub debug_strips: Vec<DebugStrip>,

    // -- brain automation --
    /// Controller phase string (e.g. "SKILL_CHECK"). Empty = no automation.
    pub controller_phase: String,
    /// Active brain name (e.g. "neural"). Empty = no brain.
    pub brain_name: String,
    /// Brain's current action (e.g. "Press"). Empty = no action.
    pub brain_action: String,
    /// Debug info from the brain (inputs, reward, weights).
    pub brain_debug: Option<crate::brain::BrainDebugInfo>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            frame: None,
            phase: "idle".into(),
            progress: 0.0,
            fps: 0.0,
            window_x: 0.0,
            window_y: 0.0,
            window_w: 0.0,
            window_h: 0.0,
            monitor_name: None,
            inference_ms: 0.0,
            cuda_active: false,
            shapes: Vec::new(),
            debug_strips: Vec::new(),
            controller_phase: String::new(),
            brain_name: String::new(),
            brain_action: String::new(),
            brain_debug: None,
        }
    }
}

