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

/// Trait for skill check controllers.
pub trait Brain: Send {
    fn decide(&mut self, state: &SkillCheckInput) -> Action;
    fn name(&self) -> &str;
}
