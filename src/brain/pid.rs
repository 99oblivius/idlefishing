//! PID controller implementing the Brain trait.
//!
//! Uses a standard PID loop with anti-windup on the integral term
//! and a low-pass (EMA) filter on the derivative term. The continuous
//! output is thresholded into a binary Press/Release action.

use crate::brain::{Action, Brain, SkillCheckInput};
use crate::config::PidConfig;

/// PID controller for the fishing skill check.
pub struct PidBrain {
    kp: f32,
    ki: f32,
    kd: f32,
    threshold: f32,
    anti_windup_limit: f32,

    /// Accumulated integral term.
    integral: f32,
    /// Previous error (for derivative calculation).
    prev_error: f32,
    /// Filtered derivative value (EMA).
    filtered_derivative: f32,
    /// Whether this is the first call (no valid prev_error yet).
    first_tick: bool,
}

impl PidBrain {
    /// Create a new PID controller from configuration.
    pub fn new(config: &PidConfig) -> Self {
        Self {
            kp: config.kp,
            ki: config.ki,
            kd: config.kd,
            threshold: config.threshold,
            anti_windup_limit: config.anti_windup_limit,
            integral: 0.0,
            prev_error: 0.0,
            filtered_derivative: 0.0,
            first_tick: true,
        }
    }

    /// Reset internal state (useful between episodes).
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.integral = 0.0;
        self.prev_error = 0.0;
        self.filtered_derivative = 0.0;
        self.first_tick = true;
    }
}

/// EMA alpha for derivative low-pass filter.
const DERIVATIVE_FILTER_ALPHA: f32 = 0.1;

impl Brain for PidBrain {
    fn decide(&mut self, state: &SkillCheckInput) -> Action {
        // Error: positive when bar is below dot (need to press/go up).
        let error = state.dot_position - state.bar_position;

        // --- Integral with anti-windup ---
        self.integral += error;
        self.integral = self.integral.clamp(
            -self.anti_windup_limit,
            self.anti_windup_limit,
        );

        // --- Derivative with EMA low-pass filter ---
        let raw_derivative = if self.first_tick {
            self.first_tick = false;
            0.0
        } else {
            error - self.prev_error
        };

        self.filtered_derivative = DERIVATIVE_FILTER_ALPHA * raw_derivative
            + (1.0 - DERIVATIVE_FILTER_ALPHA) * self.filtered_derivative;

        self.prev_error = error;

        // --- PID output ---
        let output = self.kp * error
            + self.ki * self.integral
            + self.kd * self.filtered_derivative;

        if output > self.threshold {
            Action::Press
        } else {
            Action::Release
        }
    }

    fn name(&self) -> &str {
        "pid"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PidConfig;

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
    fn test_press_when_bar_below_dot() {
        let config = PidConfig::default();
        let mut brain = PidBrain::new(&config);
        let action = brain.decide(&make_state(0.2, 0.8));
        assert_eq!(action, Action::Press);
    }

    #[test]
    fn test_release_when_bar_above_dot() {
        let config = PidConfig::default();
        let mut brain = PidBrain::new(&config);
        let action = brain.decide(&make_state(0.8, 0.2));
        assert_eq!(action, Action::Release);
    }

    #[test]
    fn test_anti_windup_clamps_integral() {
        let config = PidConfig {
            kp: 0.0,
            ki: 1.0,
            kd: 0.0,
            threshold: 0.0,
            anti_windup_limit: 0.5,
        };
        let mut brain = PidBrain::new(&config);

        // Drive integral high with repeated large errors.
        for _ in 0..100 {
            brain.decide(&make_state(0.0, 1.0));
        }

        assert!(brain.integral <= 0.5 + f32::EPSILON);
        assert!(brain.integral >= -0.5 - f32::EPSILON);
    }

    #[test]
    fn test_reset_clears_state() {
        let config = PidConfig::default();
        let mut brain = PidBrain::new(&config);
        brain.decide(&make_state(0.2, 0.8));
        brain.reset();
        assert_eq!(brain.integral, 0.0);
        assert_eq!(brain.prev_error, 0.0);
        assert_eq!(brain.filtered_derivative, 0.0);
        assert!(brain.first_tick);
    }
}
