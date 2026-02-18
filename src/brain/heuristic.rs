//! Heuristic baseline controller.
//!
//! The simplest possible skill-check controller: press when the bar
//! is below the dot, release when above. Useful as a baseline to
//! compare against the PID and neural controllers.

use crate::brain::{Action, Brain, SkillCheckInput};

/// Simple threshold-based heuristic controller.
pub struct HeuristicBrain;

impl HeuristicBrain {
    pub fn new() -> Self {
        Self
    }
}

impl Default for HeuristicBrain {
    fn default() -> Self {
        Self::new()
    }
}

impl Brain for HeuristicBrain {
    fn decide(&mut self, state: &SkillCheckInput) -> Action {
        if state.bar_position < state.dot_position {
            Action::Press
        } else {
            Action::Release
        }
    }

    fn name(&self) -> &str {
        "heuristic"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_state(bar: f32, dot: f32) -> SkillCheckInput {
        SkillCheckInput {
            bar_top: bar + 0.1,
            bar_position: bar,
            bar_bottom: bar - 0.1,
            bar_velocity: 0.0,
            bar_acceleration: 0.0,
            dot_position: dot,
            dot_velocity: 0.0,
            dot_acceleration: 0.0,
            progress: 0.5,
        }
    }

    #[test]
    fn test_press_when_below() {
        let mut brain = HeuristicBrain::new();
        assert_eq!(brain.decide(&make_state(0.3, 0.7)), Action::Press);
    }

    #[test]
    fn test_release_when_above() {
        let mut brain = HeuristicBrain::new();
        assert_eq!(brain.decide(&make_state(0.7, 0.3)), Action::Release);
    }

    #[test]
    fn test_release_when_equal() {
        let mut brain = HeuristicBrain::new();
        assert_eq!(brain.decide(&make_state(0.5, 0.5)), Action::Release);
    }
}
