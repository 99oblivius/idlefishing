//! Brain trait and selection logic.

pub mod heuristic;
pub mod pid;
pub mod neural;
pub mod model_sync;
pub mod override_detector;

/// Action the brain can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Press,
    Release,
}

/// State vector for the skill check. All positions normalized to [0,1]
/// within the respective gauge bounds.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct SkillCheckInput {
    pub bar_top: f32,
    pub bar_position: f32,
    pub bar_bottom: f32,
    pub bar_velocity: f32,
    pub bar_acceleration: f32,
    pub dot_position: f32,
    pub dot_velocity: f32,
    pub dot_acceleration: f32,
    pub progress: f32,
}

impl SkillCheckInput {
    /// Convert to a fixed-size array for neural net input.
    #[allow(dead_code)]
    pub fn to_array(&self) -> [f32; 9] {
        [
            self.bar_top,
            self.bar_position,
            self.bar_bottom,
            self.bar_velocity,
            self.bar_acceleration,
            self.dot_position,
            self.dot_velocity,
            self.dot_acceleration,
            self.progress,
        ]
    }
}

/// A single weight matrix layer for debug visualization.
#[derive(Clone, Debug)]
pub struct WeightLayer {
    /// Layer label (e.g. "fc1").
    pub label: String,
    /// Number of input neurons (columns).
    pub cols: usize,
    /// Number of output neurons (rows).
    pub rows: usize,
    /// Row-major weight values.
    pub data: Vec<f32>,
}

/// Activations for one layer of the network.
#[derive(Clone, Debug)]
pub struct LayerActivations {
    pub label: String,
    pub values: Vec<f32>,
}

/// Debug snapshot from the brain for overlay visualization.
#[derive(Clone, Debug, Default)]
pub struct BrainDebugInfo {
    /// Sigmoid output probability (0..1).
    pub prob: f32,
    /// Current reward signal.
    pub reward: f32,
    /// Whether shadow mode is active.
    pub shadow: bool,
    /// Cumulative training steps.
    pub training_steps: u64,
    /// Last training loss.
    pub last_loss: f32,
    /// Weight matrices for heatmap visualization.
    pub weights: Vec<WeightLayer>,
    /// Per-layer node activations for network diagram.
    pub activations: Vec<LayerActivations>,
}

/// Trait for skill check controllers.
pub trait Brain: Send {
    fn decide(&mut self, state: &SkillCheckInput) -> Action;
    fn name(&self) -> &str;

    /// Whether the brain is in shadow mode (human has taken over this round).
    /// When true, the runtime should NOT send the brain's actions to the game.
    fn is_shadow(&self) -> bool { false }

    /// Called when the skill check round ends. Resets shadow mode etc.
    fn end_round(&mut self) {}

    /// Debug info for overlay visualization. Returns None by default.
    fn debug_info(&self) -> Option<BrainDebugInfo> { None }
}

/// Create the active brain from configuration.
/// Returns `None` if brain is disabled (active != "neural").
pub fn create_brain(
    config: &crate::config::Config,
    human_override_rx: Option<std::sync::mpsc::Receiver<bool>>,
) -> Option<Box<dyn Brain>> {
    if config.brain.active == "neural" {
        let mut brain = neural::NeuralBrain::new(
            &config.brain,
            &config.neural,
            &config.training,
        );
        // Prefer GTK click override; fall back to evdev mouse
        if let Some(rx) = human_override_rx {
            brain.set_human_override_rx(rx);
        } else if let Some((_det, rx)) = override_detector::OverrideDetector::spawn() {
            brain.set_human_override_rx(rx);
        }
        Some(Box::new(brain))
    } else {
        None
    }
}
