use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Main configuration structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub capture: CaptureConfig,
    pub vision: VisionConfig,
    pub controller: ControllerConfig,
    pub overlay: OverlayConfig,
    pub brain: BrainConfig,
    pub training: TrainingConfig,
    #[serde(default)]
    pub neural: NeuralConfig,
    #[serde(default)]
    pub annotator: AnnotatorConfig,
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
}

/// Vision processing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    // ROI tracking
    pub roi_padding: f32,
    pub roi_loss_frames: u32,

    // Velocity smoothing (EMA alpha)
    pub velocity_smoothing: f32,
    pub acceleration_smoothing: f32,

    // YOLO object detection
    /// Path to ONNX model file.
    pub model_path: String,
    /// Minimum confidence threshold for YOLO detections.
    pub detection_confidence: f32,
    /// Per-class confidence: bite indicator (overrides detection_confidence when set).
    #[serde(default)]
    pub bite_confidence: Option<f32>,
    /// Per-class confidence: skill/progress bars (overrides detection_confidence when set).
    #[serde(default)]
    pub bar_confidence: Option<f32>,
    /// Model input size (must match training export).
    pub model_input_size: u32,

    /// Path to bar profiler CNN model (safetensors). When set, replaces
    /// classical HSV analysis for bar/fish detection.
    #[serde(default)]
    pub bar_cnn_path: String,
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

/// Overlay display configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayConfig {
    pub enabled: bool,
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
    pub batch_size: usize,
    pub learning_rate: f32,
    pub human_override_weight: f32,
}

/// Neural brain architecture/training configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralConfig {
    /// First hidden layer size
    pub hidden1: usize,
    /// Second hidden layer size
    pub hidden2: usize,
    /// Auto-save interval (seconds)
    pub save_interval_secs: u32,
    /// Discount factor for future rewards
    pub gamma: f32,
    /// GAE lambda for advantage estimation
    pub gae_lambda: f32,
    /// PPO clipping epsilon
    pub clip_epsilon: f32,
    /// Number of PPO optimization epochs per update
    pub ppo_epochs: u32,
    /// Value loss coefficient in combined PPO loss
    pub value_loss_coeff: f32,
    /// Entropy bonus coefficient for exploration
    pub entropy_coeff: f32,
    /// Reward weight for progress delta
    pub progress_reward_weight: f32,
}

impl Default for NeuralConfig {
    fn default() -> Self {
        Self {
            hidden1: 48,
            hidden2: 24,
            save_interval_secs: 60,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_epsilon: 0.2,
            ppo_epochs: 4,
            value_loss_coeff: 0.5,
            entropy_coeff: 0.01,
            progress_reward_weight: 5.0,
        }
    }
}

/// Annotator UI persistent settings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatorConfig {
    /// Active training mode: "detector", "profiler", "agent"
    pub mode: String,

    // Detector training
    pub detector_imgsz: u32,
    pub detector_epochs: u32,
    pub detector_patience: u32,

    // Profiler (bar CNN) training
    pub profiler_epochs: u32,
    pub profiler_learning_rate: f64,
    pub profiler_batch_size: u32,
    pub profiler_val_split: f64,
    #[serde(default = "default_profiler_patience")]
    pub profiler_patience: u32,

    // Profiler UI state
    /// Active scalar: "bar_top", "bar_bottom", "fish"
    pub profiler_active_scalar: String,
    /// Whether onion skin overlay is enabled
    pub profiler_show_onion: bool,
}

impl Default for AnnotatorConfig {
    fn default() -> Self {
        Self {
            mode: "detector".to_string(),
            detector_imgsz: 640,
            detector_epochs: 2000,
            detector_patience: 50,
            profiler_epochs: 200,
            profiler_learning_rate: 0.001,
            profiler_batch_size: 32,
            profiler_val_split: 0.15,
            profiler_patience: 30,
            profiler_active_scalar: "fish".to_string(),
            profiler_show_onion: true,
        }
    }
}

fn default_profiler_patience() -> u32 {
    30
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

    /// Save configuration to a TOML file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        let content = toml::to_string_pretty(self)
            .with_context(|| "Failed to serialize config to TOML")?;
        std::fs::write(path, content)
            .with_context(|| format!("Failed to write config file: {}", path.display()))?;
        Ok(())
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
            overlay: OverlayConfig::default(),
            brain: BrainConfig::default(),
            training: TrainingConfig::default(),
            neural: NeuralConfig::default(),
            annotator: AnnotatorConfig::default(),
        }
    }
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            backend: "pipewire".to_string(),
            restore_token: String::new(),
            grim_output: String::new(),
        }
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            // ROI tracking
            roi_padding: 0.2,
            roi_loss_frames: 10,

            // Velocity smoothing
            velocity_smoothing: 0.3,
            acceleration_smoothing: 0.3,

            // YOLO
            model_path: String::new(),
            detection_confidence: 0.25,
            bite_confidence: None,
            bar_confidence: None,
            model_input_size: 640,

            // Bar profiler CNN
            bar_cnn_path: String::new(),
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

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            window_title: "VRChat".to_string(),
        }
    }
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            active: "heuristic".to_string(),
            model_path: "models/brains/brain.safetensors".to_string(),
        }
    }
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            batch_size: 64,
            learning_rate: 0.0003,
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
    }

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.capture.backend, "pipewire");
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
