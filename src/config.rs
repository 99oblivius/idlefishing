use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Main configuration structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub capture: CaptureConfig,
    pub vision: VisionConfig,
    pub controller: ControllerConfig,
    pub pid: PidConfig,
    pub overlay: OverlayConfig,
    pub brain: BrainConfig,
    pub training: TrainingConfig,
}

/// Screen capture configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureConfig {
    /// Capture backend: "pipewire" or "grim"
    pub backend: String,
    /// Restore token from previous portal session (auto-populated)
    pub restore_token: String,
    /// Fallback output name for grim
    pub grim_output: String,
    /// Frame rate target (Hz)
    pub target_fps: u32,
}

/// Vision processing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    // Canny edge detection
    pub canny_low_threshold: f32,
    pub canny_high_threshold: f32,
    pub gaussian_blur_sigma: f32,

    // Hough circle transform (bite detection)
    pub hough_min_radius: u32,
    pub hough_max_radius: u32,
    pub hough_vote_threshold: f32,

    // FRST (Fast Radial Symmetry Transform) for bite detection
    pub frst_alpha: f32,
    pub frst_gradient_threshold: f32,
    pub frst_spread_sigma: f32,

    // Hough line transform (bar detection)
    pub hough_line_rho_resolution: f32,
    pub hough_line_theta_steps: u32,
    pub hough_line_vote_threshold: u32,

    // Shape detection
    pub min_quad_area: f32,
    pub min_aspect_ratio: f32,
    pub max_aspect_ratio: f32,
    pub parallel_angle_tolerance_deg: f32,
    pub parallel_length_tolerance: f32,

    // ROI tracking
    pub roi_padding: f32,
    pub roi_loss_frames: u32,

    // Velocity smoothing (EMA alpha)
    pub velocity_smoothing: f32,
    pub acceleration_smoothing: f32,

    // Optional color hints
    pub color_hints: ColorHintsConfig,

    // YOLO object detection
    /// Path to ONNX model file. Empty string = use classical pipeline.
    pub model_path: String,
    /// Minimum confidence threshold for YOLO detections.
    pub detection_confidence: f32,
    /// Model input size (must match training export).
    pub model_input_size: u32,
}

/// Optional HSV color hints for disambiguation
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ColorHintsConfig {
    /// Progress gauge hue range (optional)
    pub progress_gauge_hue_range: Option<[u32; 2]>,
}

/// Controller state machine configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerConfig {
    /// State machine timeouts (seconds)
    pub waiting_for_bite_timeout: f32,
    pub bite_detected_timeout: f32,
    pub vision_loss_frames: u32,
    pub caught_wait: f32,
    pub lost_cooldown: f32,
}

/// PID controller configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PidConfig {
    pub kp: f32,
    pub ki: f32,
    pub kd: f32,
    pub threshold: f32,
    pub anti_windup_limit: f32,
}

/// Overlay display configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayConfig {
    pub enabled: bool,
    /// Anchor position: "top-left", "top-right", "bottom-left", "bottom-right"
    pub anchor: String,
    pub width: u32,
    pub height: u32,
    /// Window title substring to match for geometry tracking (e.g. "VRChat")
    pub window_title: String,
}

/// AI brain configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainConfig {
    /// Active brain type: "pid", "heuristic", or "neural"
    pub active: String,
    /// Path to neural network model
    pub model_path: String,
}

/// Training configuration for neural network
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub replay_buffer_capacity: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub training_steps_per_sync: u32,
    pub human_override_weight: f32,
}

impl Config {
    /// Load configuration from a TOML file
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {}", path.display()))?;

        let config: Config = toml::from_str(&content)
            .with_context(|| format!("Failed to parse config file: {}", path.display()))?;

        Ok(config)
    }

    /// Load configuration from config.toml, or use defaults if not found
    #[allow(dead_code)]
    pub fn load_or_default() -> Self {
        Self::load("config.toml").unwrap_or_else(|_| {
            eprintln!("Warning: Failed to load config.toml, using defaults");
            Self::default()
        })
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            capture: CaptureConfig::default(),
            vision: VisionConfig::default(),
            controller: ControllerConfig::default(),
            pid: PidConfig::default(),
            overlay: OverlayConfig::default(),
            brain: BrainConfig::default(),
            training: TrainingConfig::default(),
        }
    }
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            backend: "pipewire".to_string(),
            restore_token: String::new(),
            grim_output: String::new(),
            target_fps: 60,
        }
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            // Canny edge detection -- lower thresholds catch soft edges
            // in anti-aliased game graphics
            canny_low_threshold: 20.0,
            canny_high_threshold: 60.0,
            gaussian_blur_sigma: 1.0,

            // Hough circle transform
            hough_min_radius: 15,
            hough_max_radius: 120,
            hough_vote_threshold: 0.4,

            // FRST
            frst_alpha: 2.0,
            frst_gradient_threshold: 10.0,
            frst_spread_sigma: 2.0,

            // Hough line transform
            hough_line_rho_resolution: 1.0,
            hough_line_theta_steps: 180,
            hough_line_vote_threshold: 50,

            // Shape detection
            min_quad_area: 300.0,
            min_aspect_ratio: 3.0,
            max_aspect_ratio: 25.0,
            parallel_angle_tolerance_deg: 10.0,
            parallel_length_tolerance: 0.2,

            // ROI tracking
            roi_padding: 0.2,
            roi_loss_frames: 10,

            // Velocity smoothing
            velocity_smoothing: 0.3,
            acceleration_smoothing: 0.3,

            // Color hints
            color_hints: ColorHintsConfig::default(),

            // YOLO
            model_path: String::new(),
            detection_confidence: 0.25,
            model_input_size: 640,
        }
    }
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            waiting_for_bite_timeout: 30.0,
            bite_detected_timeout: 2.0,
            vision_loss_frames: 10,
            caught_wait: 1.0,
            lost_cooldown: 1.0,
        }
    }
}

impl Default for PidConfig {
    fn default() -> Self {
        Self {
            kp: 2.0,
            ki: 0.1,
            kd: 0.5,
            threshold: 0.0,
            anti_windup_limit: 1.0,
        }
    }
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            anchor: "top-right".to_string(),
            width: 400,
            height: 300,
            window_title: "VRChat".to_string(),
        }
    }
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            active: "heuristic".to_string(),
            model_path: "models/best.pt".to_string(),
        }
    }
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            replay_buffer_capacity: 100000,
            batch_size: 64,
            learning_rate: 0.001,
            training_steps_per_sync: 100,
            human_override_weight: 3.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_config() {
        // Test that we can load the config file
        let config = Config::load("config.toml");
        assert!(config.is_ok(), "Failed to load config.toml: {:?}", config.err());

        let config = config.unwrap();
        assert_eq!(config.capture.backend, "pipewire");
        assert_eq!(config.capture.target_fps, 60);
        assert_eq!(config.vision.canny_low_threshold, 20.0);
        assert_eq!(config.brain.active, "heuristic");
    }

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.capture.backend, "pipewire");
        assert_eq!(config.capture.target_fps, 60);
        assert_eq!(config.vision.canny_low_threshold, 20.0);
        assert_eq!(config.pid.kp, 2.0);
        assert_eq!(config.overlay.enabled, false);
        assert_eq!(config.brain.active, "heuristic");
        assert_eq!(config.training.batch_size, 64);
    }

    #[test]
    fn test_load_or_default() {
        // Should not panic
        let _config = Config::load_or_default();
    }
}
