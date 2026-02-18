//! Reward computation for reinforcement learning transitions.
//!
//! The reward signal combines three components:
//! 1. **Overlap ratio** - how well the bar aligns with the dot (continuous).
//! 2. **Progress delta** - bonus for progress increase, penalty for decrease.
//! 3. **Episode completion** - large bonus when progress reaches 1.0.

use crate::brain::SkillCheckInput;

/// Configuration for reward computation weights.
pub struct RewardConfig {
    /// Bonus multiplier for each unit of progress increase.
    pub progress_increase_bonus: f32,
    /// Penalty multiplier for each unit of progress decrease.
    pub progress_decrease_penalty: f32,
    /// One-time bonus when the episode completes (progress >= 1.0).
    pub episode_completion_bonus: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            progress_increase_bonus: 1.0,
            progress_decrease_penalty: 5.0,
            episode_completion_bonus: 100.0,
        }
    }
}

/// Compute reward for a single state transition.
///
/// Returns a scalar reward value combining overlap quality,
/// progress change, and episode completion signals.
pub fn compute_reward(
    state: &SkillCheckInput,
    next_state: &SkillCheckInput,
    config: &RewardConfig,
) -> f32 {
    // --- Overlap ratio ---
    // Measures how well the bar is aligned with the dot.
    // 1.0 when perfectly aligned, 0.0 when maximally apart.
    let distance = (next_state.dot_position - next_state.bar_position).abs();
    let overlap = (1.0 - distance).clamp(0.0, 1.0);

    // --- Progress delta ---
    let progress_delta = next_state.progress - state.progress;
    let progress_reward = if progress_delta > 0.0 {
        progress_delta * config.progress_increase_bonus
    } else {
        // progress_delta is negative, so this produces a negative reward.
        progress_delta * config.progress_decrease_penalty
    };

    // --- Episode completion bonus ---
    let completion_bonus = if next_state.progress >= 1.0 {
        config.episode_completion_bonus
    } else {
        0.0
    };

    overlap + progress_reward + completion_bonus
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_state(bar: f32, dot: f32, progress: f32) -> SkillCheckInput {
        SkillCheckInput {
            bar_top: bar + 0.1,
            bar_position: bar,
            bar_bottom: bar - 0.1,
            bar_velocity: 0.0,
            bar_acceleration: 0.0,
            dot_position: dot,
            dot_velocity: 0.0,
            dot_acceleration: 0.0,
            progress,
        }
    }

    #[test]
    fn test_perfect_overlap_reward() {
        let config = RewardConfig::default();
        let s = make_state(0.5, 0.5, 0.5);
        let ns = make_state(0.5, 0.5, 0.5);
        let r = compute_reward(&s, &ns, &config);
        // overlap = 1.0, no progress change, no completion
        assert!((r - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_zero_overlap_reward() {
        let config = RewardConfig::default();
        let s = make_state(0.0, 1.0, 0.5);
        let ns = make_state(0.0, 1.0, 0.5);
        let r = compute_reward(&s, &ns, &config);
        // overlap = 0.0, no progress change
        assert!((r - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_progress_increase_bonus() {
        let config = RewardConfig::default();
        let s = make_state(0.5, 0.5, 0.4);
        let ns = make_state(0.5, 0.5, 0.6);
        let r = compute_reward(&s, &ns, &config);
        // overlap = 1.0, progress delta = +0.2 * 1.0 = 0.2
        assert!((r - 1.2).abs() < 1e-5);
    }

    #[test]
    fn test_progress_decrease_penalty() {
        let config = RewardConfig::default();
        let s = make_state(0.5, 0.5, 0.6);
        let ns = make_state(0.5, 0.5, 0.4);
        let r = compute_reward(&s, &ns, &config);
        // overlap = 1.0, progress delta = -0.2 * 5.0 = -1.0
        assert!((r - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_completion_bonus() {
        let config = RewardConfig::default();
        let s = make_state(0.5, 0.5, 0.95);
        let ns = make_state(0.5, 0.5, 1.0);
        let r = compute_reward(&s, &ns, &config);
        // overlap = 1.0, progress delta = +0.05 * 1.0 = 0.05, completion = 100.0
        assert!((r - 101.05).abs() < 1e-3);
    }
}
