//! Brain trait and selection logic.

pub mod neural;
pub mod override_detector;
pub mod simulation;

/// Action the brain can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Press,
    Release,
}

/// State vector for the skill check. All positions normalized to [0,1]
/// within the respective gauge bounds.
#[derive(Debug, Clone, Copy)]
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

/// Activations for one layer of the network.
#[derive(Clone, Debug)]
pub struct LayerActivations {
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
    /// Per-layer node activations for network diagram.
    pub activations: Vec<LayerActivations>,
}

/// Live data snapshot shared between runtime and annotator UI.
/// Written by the game loop each frame, read by a glib timer in the annotator.
#[derive(Clone, Debug, Default)]
pub struct AgentLiveData {
    pub bar_position: f32,
    pub bar_top: f32,
    pub bar_bottom: f32,
    pub bar_velocity: f32,
    pub bar_acceleration: f32,
    pub fish_position: f32,
    pub fish_velocity: f32,
    pub fish_acceleration: f32,
    pub progress: f32,
    pub action_pressing: bool,
    pub brain_prob: f32,
    pub controller_phase: String,
    pub fps: f32,
    pub inference_ms: f32,
    // Raw (unfiltered) positions for ghost overlay
    pub raw_bar_position: f32,
    pub raw_bar_top: f32,
    pub raw_bar_bottom: f32,
    pub raw_dot_position: f32,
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

    /// Notify the brain of human input state. Activates shadow mode on first
    /// press and records human actions for DAgger training.
    fn notify_human_input(&mut self, _pressed: bool) {}
}

/// Create the active brain from configuration.
/// Returns `None` if brain is disabled (active != "neural").
pub fn create_brain(
    config: &crate::config::Config,
) -> Option<Box<dyn Brain>> {
    if config.brain.active == crate::config::BrainActive::Neural {
        let brain = neural::NeuralBrain::new(
            &config.brain,
            &config.neural,
            &config.training,
        );
        Some(Box::new(brain))
    } else {
        None
    }
}
