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
    #[serde(default)]
    pub simulation: SimulationConfig,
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

    // Velocity smoothing (EMA alpha) — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub velocity_smoothing: f32,
    #[serde(default)]
    pub acceleration_smoothing: f32,

    // Smoothing level 0-100%. 0% = raw CNN output, 100% = maximum smoothing.
    #[serde(default = "default_smoothing")]
    pub smoothing: f32,

    // Butterworth low-pass filter cutoff (Hz) — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub filter_cutoff_hz: f32,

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
#[serde(default)]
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
    /// Penalty for switching actions (press↔release) each frame
    pub action_switch_penalty: f32,
    /// Penalty for wrong bar acceleration direction when fish is outside bar
    pub wrong_direction_penalty: f32,
    /// Minimum frames to hold an action before allowing a switch
    pub min_hold_frames: u32,
    /// Disable live PPO updates (inference-only mode, preserves pre-trained weights)
    pub freeze_weights: bool,
}

impl Default for NeuralConfig {
    fn default() -> Self {
        Self {
            hidden1: 32,
            hidden2: 16,
            save_interval_secs: 60,
            gamma: 0.95,
            gae_lambda: 0.95,
            clip_epsilon: 0.2,
            ppo_epochs: 4,
            value_loss_coeff: 0.5,
            entropy_coeff: 0.04,
            progress_reward_weight: 5.0,
            action_switch_penalty: 0.15,
            wrong_direction_penalty: 0.3,
            min_hold_frames: 4,
            freeze_weights: true,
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

/// Simulation pre-training configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SimulationConfig {
    // Physics
    pub gravity: f32,
    pub thrust: f32,
    pub damping: f32,
    pub max_velocity: f32,
    /// Bounce recovery factor (0..1): fraction of velocity retained after hitting boundary
    pub bounce: f32,

    // Fish behavior — pick random target, ease in/out over random duration
    /// Duration of each fish movement (how long to travel from start to target)
    pub fish_min_trip_secs: f32,
    pub fish_max_trip_secs: f32,
    /// Pause at target before picking a new destination
    #[serde(default = "default_fish_min_pause")]
    pub fish_min_pause_secs: f32,
    #[serde(default = "default_fish_max_pause")]
    pub fish_max_pause_secs: f32,
    /// Minimum distance (0..1 normalized) the fish moves per trip
    #[serde(default = "default_fish_min_move")]
    pub fish_min_move: f32,
    /// Maximum distance (0..1 normalized) the fish moves per trip
    #[serde(default = "default_fish_max_move")]
    pub fish_max_move: f32,

    // Bar
    pub bar_size: f32,

    // Progress
    pub progress_gain: f32,
    pub progress_drain: f32,
    pub catch_threshold: f32,

    // Training
    pub num_episodes: u32,
    pub max_steps_per_episode: u32,
    pub target_reward: f32,
    pub target_window: u32,
    pub steps_per_second: f32,

    // Sim realism
    /// Input delay in frames (action buffer to simulate real-world latency)
    pub input_lag_frames: u32,
    /// Observation noise std dev (gaussian noise added to reported positions)
    pub observation_noise: f32,
    /// Unified noise level scaling factor (default 1.0). Scales all derivative noise proportionally.
    #[serde(default = "default_noise_level")]
    pub noise_level: f32,
    /// Noise std on velocity signals — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub velocity_noise: f32,
    /// Noise std on acceleration signals — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub acceleration_noise: f32,
    /// Noise std on progress reading
    pub progress_noise: f32,
    /// Temporal correlation 0.0=white noise, 0.95=very sticky
    pub noise_correlation: f32,
    /// Probability of outlier spike per frame
    pub noise_spike_prob: f32,
    /// Magnitude multiplier for spikes
    pub noise_spike_scale: f32,
    /// CNN output quantization step
    pub noise_quantization: f32,
    /// Probability of repeating previous detection (sticky frame)
    pub noise_sticky_prob: f32,
    /// EMA alpha for position smoothing — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub ema_position_alpha: f32,
    /// EMA alpha for velocity smoothing — legacy, ignored at runtime
    #[serde(default)]
    pub ema_velocity_alpha: f32,
    /// EMA alpha for acceleration smoothing — legacy, ignored at runtime
    #[serde(default)]
    pub ema_acceleration_alpha: f32,

    /// Butterworth low-pass filter cutoff (Hz) — legacy, ignored at runtime (kept for config compat)
    #[serde(default)]
    pub filter_cutoff_hz: f32,

    // Reward shaping (pure progress-based, independent of raw inputs)
    /// Multiplier on positive progress delta per step
    pub reward_progress_gain: f32,
    /// Multiplier on negative progress delta per step (should be larger than gain)
    pub reward_progress_loss: f32,
    /// Bonus on catch, scaled by (1 - steps/max_steps) for speed
    pub reward_catch_bonus: f32,
    /// Penalty on fail (progress hit 0)
    pub reward_fail_penalty: f32,

    // GA (genetic algorithm) pre-training
    pub ga_population: u32,
    pub ga_generations: u32,
    pub ga_eval_episodes: u32,
    pub ga_elitism: u32,
    pub ga_mutation_rate: f32,
    pub ga_mutation_scale: f32,
    pub ga_crossover_rate: f32,
    /// Fraction of population replaced with random genomes each generation (anti-stagnation)
    pub ga_immigrant_rate: f32,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            // Physics values are per-second (scaled by dt = 1/fps in the sim)
            gravity: 0.12,         // was 0.004/frame @ 30fps
            thrust: 0.21,          // was 0.007/frame @ 30fps
            damping: 1.5,          // was 0.05/frame @ 30fps
            max_velocity: 1.2,     // was 0.04/frame @ 30fps
            bounce: 0.3,
            fish_min_trip_secs: 0.5,
            fish_max_trip_secs: 3.0,
            fish_min_pause_secs: 0.0,
            fish_max_pause_secs: 0.5,
            fish_min_move: 0.05,
            fish_max_move: 0.9,
            bar_size: 0.25,
            progress_gain: 0.09,   // was 0.003/frame @ 30fps
            progress_drain: 0.03,  // was 0.001/frame @ 30fps
            catch_threshold: 0.95,
            num_episodes: 500,
            max_steps_per_episode: 1200, // 20s @ 60fps
            target_reward: 0.8,
            target_window: 50,
            steps_per_second: 60.0,
            input_lag_frames: 2,
            observation_noise: 0.01,
            noise_level: 1.0,
            velocity_noise: 0.0,
            acceleration_noise: 0.0,
            progress_noise: 0.02,
            noise_correlation: 0.7,
            noise_spike_prob: 0.02,
            noise_spike_scale: 5.0,
            noise_quantization: 0.004,
            noise_sticky_prob: 0.05,
            ema_position_alpha: 0.3,
            ema_velocity_alpha: 0.15,
            ema_acceleration_alpha: 0.10,
            filter_cutoff_hz: 0.0,
            reward_progress_gain: 10.0,
            reward_progress_loss: 20.0,
            reward_catch_bonus: 5.0,
            reward_fail_penalty: -3.0,
            ga_population: 100,
            ga_generations: 200,
            ga_eval_episodes: 5,
            ga_elitism: 5,
            ga_mutation_rate: 0.1,
            ga_mutation_scale: 0.3,
            ga_crossover_rate: 0.7,
            ga_immigrant_rate: 0.05,
        }
    }
}

fn default_profiler_patience() -> u32 {
    30
}

fn default_smoothing() -> f32 {
    50.0
}

fn default_noise_level() -> f32 {
    1.0
}

/// Map smoothing percentage [0, 100] to Butterworth cutoff Hz.
/// 0% = near-Nyquist (raw signal), 100% = 1.0 Hz (heavy smoothing).
/// Log-linear interpolation for perceptually even control.
pub fn smoothing_to_cutoff_hz(smoothing_pct: f32, sample_rate: f32) -> f32 {
    let pct = smoothing_pct.clamp(0.0, 100.0) / 100.0;
    let high = sample_rate * 0.45; // ~27 Hz at 60fps
    let low = 1.0_f32;
    (high.ln() + pct * (low.ln() - high.ln())).exp()
}

fn default_fish_min_pause() -> f32 {
    0.0
}

fn default_fish_max_pause() -> f32 {
    0.5
}

fn default_fish_min_move() -> f32 {
    0.05
}

fn default_fish_max_move() -> f32 {
    0.9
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
            simulation: SimulationConfig::default(),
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

            // Velocity smoothing (legacy)
            velocity_smoothing: 0.15,
            acceleration_smoothing: 0.10,

            // Smoothing
            smoothing: 50.0,
            filter_cutoff_hz: 0.0,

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
