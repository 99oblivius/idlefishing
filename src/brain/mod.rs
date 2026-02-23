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

/// Number of derived input features for the neural network.
pub(crate) const INPUT_DIM: usize = 10;

/// Build the 10-element feature vector from the skill check state.
///
/// Features:
///  0. gap              — fish position minus bar center (error signal)
///  1. signed_edge_dist — signed distance from fish to nearest bar edge
///                        (positive = inside, negative = outside)
///  2. bar_position     — absolute bar center (boundary awareness)
///  3. bar_velocity     — bar momentum (thrust/gravity inertia)
///  4. bar_acceleration — bar acceleration (thrust response feedback)
///  5. dot_position     — absolute fish position (bounded-range prediction)
///  6. dot_velocity     — fish movement direction/speed
///  7. dot_acceleration — fish acceleration (direction change prediction)
///  8. bar_size         — catch zone width (precision requirement)
///  9. progress         — game progress (strategy adaptation)
pub(crate) fn build_features(state: &SkillCheckInput) -> [f32; INPUT_DIM] {
    let gap = state.dot_position - state.bar_position;
    let bar_size = (state.bar_top - state.bar_bottom).max(1e-6);

    let signed_edge_dist = if fish_inside_bar(state.dot_position, state.bar_bottom, state.bar_top) {
        let to_top = state.bar_top - state.dot_position;
        let to_bottom = state.dot_position - state.bar_bottom;
        to_top.min(to_bottom)
    } else {
        let to_top = (state.dot_position - state.bar_top).abs();
        let to_bottom = (state.dot_position - state.bar_bottom).abs();
        -to_top.min(to_bottom)
    };

    let bar_vel = (state.bar_velocity / 5.0).tanh();
    let bar_acc = (state.bar_acceleration / 10.0).tanh();
    let dot_vel = (state.dot_velocity / 5.0).tanh();
    let dot_acc = (state.dot_acceleration / 10.0).tanh();

    [
        gap,
        signed_edge_dist,
        state.bar_position,
        bar_vel,
        bar_acc,
        state.dot_position,
        dot_vel,
        dot_acc,
        bar_size,
        state.progress,
    ]
}

/// Check whether the fish dot is inside the player's bar.
#[inline]
pub(crate) fn fish_inside_bar(fish: f32, bar_bottom: f32, bar_top: f32) -> bool {
    fish >= bar_bottom && fish <= bar_top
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
