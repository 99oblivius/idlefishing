//! State machine main loop.

pub mod states;

use std::time::{Duration, Instant};
use states::*;
use crate::config::ControllerConfig;
use tracing::info;

/// The main fishing state machine controller.
pub struct FishingController {
    phase: FishingPhase,
    phase_entered: Instant,
    config: ControllerConfig,
    vision_loss_count: u32,
    stats: ControllerStats,
    // Internal sub-state tracking
    cast_delay_done: bool,
    caught_stage: CaughtStage,
}

/// Internal sub-states for the Caught phase
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaughtStage {
    WaitingFirst,
    Collecting,
    WaitingSecond,
}

pub struct ControllerStats {
    pub casts: u32,
    pub bites: u32,
    pub catches: u32,
    pub losses: u32,
}

impl FishingController {
    pub fn new(config: ControllerConfig) -> Self {
        Self {
            phase: FishingPhase::Idle,
            phase_entered: Instant::now(),
            config,
            vision_loss_count: 0,
            stats: ControllerStats {
                casts: 0,
                bites: 0,
                catches: 0,
                losses: 0,
            },
            cast_delay_done: false,
            caught_stage: CaughtStage::WaitingFirst,
        }
    }

    /// Get current phase.
    pub fn phase(&self) -> FishingPhase {
        self.phase
    }

    /// Get stats.
    pub fn stats(&self) -> &ControllerStats {
        &self.stats
    }

    /// Update the state machine with vision signals.
    /// Returns the action to take (if any).
    pub fn update(&mut self, signals: &VisionSignals) -> Option<Action> {
        let elapsed = self.phase_entered.elapsed();

        match self.phase {
            FishingPhase::Idle => self.update_idle(elapsed),
            FishingPhase::WaitingForBite => self.update_waiting_for_bite(signals, elapsed),
            FishingPhase::BiteDetected => self.update_bite_detected(signals, elapsed),
            FishingPhase::SkillCheck => self.update_skill_check(signals, elapsed),
            FishingPhase::Caught => self.update_caught(elapsed),
            FishingPhase::Lost => self.update_lost(elapsed),
        }
    }

    /// Transition to a new phase.
    fn transition(&mut self, new_phase: FishingPhase, reason: &str) {
        if self.phase != new_phase {
            info!("State transition: {} -> {} ({})", self.phase, new_phase, reason);
            self.phase = new_phase;
            self.phase_entered = Instant::now();
            self.vision_loss_count = 0;

            // Reset internal states on phase change
            self.cast_delay_done = false;
            self.caught_stage = CaughtStage::WaitingFirst;
        }
    }

    /// IDLE state: Send Press to cast, transition to WAITING_FOR_BITE after a small delay.
    fn update_idle(&mut self, elapsed: Duration) -> Option<Action> {
        if !self.cast_delay_done {
            self.cast_delay_done = true;
            self.stats.casts += 1;
            info!("Casting fishing line (cast #{})", self.stats.casts);
            return Some(Action::Press);
        }

        // Wait a small delay (100ms) before transitioning
        if elapsed >= Duration::from_millis(100) {
            self.transition(FishingPhase::WaitingForBite, "Cast complete");
        }

        None
    }

    /// WAITING_FOR_BITE state: If bite_detected -> BITE_DETECTED. If timeout -> IDLE.
    fn update_waiting_for_bite(&mut self, signals: &VisionSignals, elapsed: Duration) -> Option<Action> {
        if signals.bite_detected {
            self.stats.bites += 1;
            self.transition(FishingPhase::BiteDetected, "Bite detected");
            return None;
        }

        let timeout = Duration::from_secs_f32(self.config.waiting_for_bite_timeout);
        if elapsed >= timeout {
            self.transition(FishingPhase::Idle, "Bite timeout");
        }

        None
    }

    /// BITE_DETECTED state: Send Press to hook. If skill_check_active -> SKILL_CHECK. If timeout -> LOST.
    fn update_bite_detected(&mut self, signals: &VisionSignals, elapsed: Duration) -> Option<Action> {
        // Hook the fish immediately
        if !self.cast_delay_done {
            self.cast_delay_done = true;
            info!("Hooking fish");
            return Some(Action::Press);
        }

        // Check if skill check has started
        if signals.skill_check_active {
            self.transition(FishingPhase::SkillCheck, "Skill check started");
            return None;
        }

        // Timeout if skill check doesn't start
        let timeout = Duration::from_secs_f32(self.config.bite_detected_timeout);
        if elapsed >= timeout {
            self.stats.losses += 1;
            self.transition(FishingPhase::Lost, "Skill check failed to start");
        }

        None
    }

    /// SKILL_CHECK state: Delegate to brain. If progress >= 1.0 -> CAUGHT. If progress <= 0.0 -> LOST.
    /// If vision lost for N frames -> LOST.
    fn update_skill_check(&mut self, signals: &VisionSignals, _elapsed: Duration) -> Option<Action> {
        // Check for vision loss
        if !signals.skill_check_active {
            self.vision_loss_count += 1;
            if self.vision_loss_count >= self.config.vision_loss_frames {
                self.stats.losses += 1;
                self.transition(FishingPhase::Lost, "Vision lost during skill check");
                return None;
            }
        } else {
            self.vision_loss_count = 0;
        }

        // Check progress if available
        if let Some(progress) = signals.progress {
            if progress >= 1.0 {
                self.stats.catches += 1;
                self.transition(FishingPhase::Caught, "Fish caught");
                return None;
            } else if progress <= 0.0 {
                self.stats.losses += 1;
                self.transition(FishingPhase::Lost, "Progress depleted");
                return None;
            }
        }

        // Brain handles the actual control during skill check
        // Return None here - caller should query brain for action
        None
    }

    /// CAUGHT state: Wait caught_wait seconds, send Press to collect, wait again, -> IDLE.
    fn update_caught(&mut self, elapsed: Duration) -> Option<Action> {
        let wait_duration = Duration::from_secs_f32(self.config.caught_wait);

        match self.caught_stage {
            CaughtStage::WaitingFirst => {
                if elapsed >= wait_duration {
                    info!("Collecting caught fish");
                    self.caught_stage = CaughtStage::Collecting;
                    return Some(Action::Press);
                }
            }
            CaughtStage::Collecting => {
                // Wait a small delay after pressing
                if elapsed >= wait_duration + Duration::from_millis(100) {
                    self.caught_stage = CaughtStage::WaitingSecond;
                }
            }
            CaughtStage::WaitingSecond => {
                if elapsed >= wait_duration * 2 {
                    self.transition(FishingPhase::Idle, "Fish collected");
                }
            }
        }

        None
    }

    /// LOST state: Wait lost_cooldown seconds, -> IDLE.
    fn update_lost(&mut self, elapsed: Duration) -> Option<Action> {
        let cooldown = Duration::from_secs_f32(self.config.lost_cooldown);

        if elapsed >= cooldown {
            self.transition(FishingPhase::Idle, "Cooldown complete");
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_controller_new() {
        let config = ControllerConfig::default();
        let controller = FishingController::new(config);
        assert_eq!(controller.phase(), FishingPhase::Idle);
        assert_eq!(controller.stats().casts, 0);
    }

    #[test]
    fn test_idle_to_waiting() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);
        let signals = VisionSignals {
            bite_detected: false,
            skill_check_active: false,
            bar_position: None,
            dot_position: None,
            progress: None,
        };

        // First update should cast
        let action = controller.update(&signals);
        assert_eq!(action, Some(Action::Press));
        assert_eq!(controller.stats().casts, 1);

        // Wait for transition
        std::thread::sleep(Duration::from_millis(150));
        controller.update(&signals);
        assert_eq!(controller.phase(), FishingPhase::WaitingForBite);
    }

    #[test]
    fn test_bite_detection() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);

        // Get to waiting for bite state
        controller.transition(FishingPhase::WaitingForBite, "test");

        let signals = VisionSignals {
            bite_detected: true,
            skill_check_active: false,
            bar_position: None,
            dot_position: None,
            progress: None,
        };

        controller.update(&signals);
        assert_eq!(controller.phase(), FishingPhase::BiteDetected);
        assert_eq!(controller.stats().bites, 1);
    }

    #[test]
    fn test_skill_check_win() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);

        controller.transition(FishingPhase::SkillCheck, "test");

        let signals = VisionSignals {
            bite_detected: false,
            skill_check_active: true,
            bar_position: Some(0.5),
            dot_position: Some(0.5),
            progress: Some(1.0),
        };

        controller.update(&signals);
        assert_eq!(controller.phase(), FishingPhase::Caught);
        assert_eq!(controller.stats().catches, 1);
    }

    #[test]
    fn test_skill_check_lose() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);

        controller.transition(FishingPhase::SkillCheck, "test");

        let signals = VisionSignals {
            bite_detected: false,
            skill_check_active: true,
            bar_position: Some(0.5),
            dot_position: Some(0.5),
            progress: Some(0.0),
        };

        controller.update(&signals);
        assert_eq!(controller.phase(), FishingPhase::Lost);
        assert_eq!(controller.stats().losses, 1);
    }
}
