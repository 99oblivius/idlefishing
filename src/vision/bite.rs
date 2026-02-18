//! Bite detection types for VRChat fishing mini-game.
//!
//! The bite indicator (exclamation mark / circle) is detected by the YOLO
//! model. This module provides the result struct shared between the detector
//! and the rest of the pipeline.

/// Result of bite detection for a single frame.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BiteDetection {
    /// Whether a bite indicator was detected with sufficient confidence.
    pub detected: bool,
    /// Confidence score in [0.0, 1.0].
    pub confidence: f32,
    /// X coordinate of the detected indicator centre in the input frame.
    pub center_x: u32,
    /// Y coordinate of the detected indicator centre in the input frame.
    pub center_y: u32,
    /// Approximate radius/size of the detected indicator in pixels.
    pub radius: u32,
}

/// Minimum confidence score to accept a bite detection. Filters out weak
/// false positives (e.g. fishing rod tips, scene elements with faint symmetry).
pub const MIN_BITE_CONFIDENCE: f32 = 0.333;
