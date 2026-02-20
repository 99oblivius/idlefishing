//! State machine main loop.
//!
//! Flow:
//!   IDLE ──click(cast)──→ WAITING_FOR_BITE
//!     ↑                       │ bite!
//!     │ 30s timeout           ↓
//!     │                   BITE_DETECTED ──click(hook)
//!     │                       │ bars appear (up to 1s)
//!     ├── 1s, no bars ────────┘
//!     │                   SKILL_CHECK (brain plays)
//!     │                       │ bars gone >1s
//!     │                       ├── progress ≤ 20%: recast
//!     │                       └── progress > 20%:
//!     │                   CAUGHT ──click(collect)
//!     │                       │ 500ms
//!     └───────────────────────┘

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
    stats: ControllerStats,
    /// Whether the entry action (cast/hook/collect click) has been sent.
    action_sent: bool,
    /// Last seen progress during SKILL_CHECK.
    last_progress: f32,
    /// When skill bars first went missing during SKILL_CHECK.
    vision_lost_at: Option<Instant>,
    /// Set by the runtime when releasing the mouse on SkillCheck→Lost
    /// (the release acts as a game cast, so Lost should skip to WaitingForBite).
    release_was_cast: bool,
}

/// Duration the skill bars must be absent before declaring end-of-minigame.
const VISION_LOSS_TIMEOUT: Duration = Duration::from_secs(1);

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
            stats: ControllerStats {
                casts: 0,
                bites: 0,
                catches: 0,
                losses: 0,
            },
            action_sent: false,
            last_progress: 0.0,
            vision_lost_at: None,
            release_was_cast: false,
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
            FishingPhase::SkillCheck => self.update_skill_check(signals),
            FishingPhase::Caught => self.update_caught(elapsed),
            FishingPhase::Lost => self.update_lost(elapsed),
        }
    }

    /// Notify the controller that releasing the mouse on SkillCheck exit
    /// acted as a game cast (so Lost should skip straight to WaitingForBite).
    pub fn notify_release_cast(&mut self) {
        self.release_was_cast = true;
        self.stats.casts += 1;
        info!("Release-on-exit counted as cast #{}", self.stats.casts);
    }

    /// Transition to a new phase.
    fn transition(&mut self, new_phase: FishingPhase, reason: &str) {
        if self.phase != new_phase {
            info!("{} → {} ({})", self.phase, new_phase, reason);
            self.phase = new_phase;
            self.phase_entered = Instant::now();
            self.action_sent = false;
            self.last_progress = 0.0;
            self.vision_lost_at = None;
            self.release_was_cast = false;
        }
    }

    // ----- per-phase handlers ------------------------------------------------

    /// IDLE: cast immediately, then → WAITING_FOR_BITE.
    /// Cooldown before reaching IDLE is handled by Caught/Lost phases.
    fn update_idle(&mut self, elapsed: Duration) -> Option<Action> {
        if !self.action_sent {
            self.action_sent = true;
            self.stats.casts += 1;
            info!("Casting (cast #{})", self.stats.casts);
            return Some(Action::Press);
        }
        if elapsed >= Duration::from_millis(100) {
            self.transition(FishingPhase::WaitingForBite, "cast complete");
        }
        None
    }

    /// WAITING_FOR_BITE: wait for a bite, recast if none within 15s.
    fn update_waiting_for_bite(&mut self, signals: &VisionSignals, elapsed: Duration) -> Option<Action> {
        if signals.bite_detected {
            self.stats.bites += 1;
            self.transition(FishingPhase::BiteDetected, "bite!");
        } else if elapsed >= Duration::from_secs(15) {
            info!("No bite in 15s — recasting");
            self.transition(FishingPhase::Idle, "no bite timeout, recasting");
        }
        None
    }

    /// BITE_DETECTED: click to hook, wait up to 1s for skill bars.
    /// If bars don't appear → recast.
    fn update_bite_detected(&mut self, signals: &VisionSignals, elapsed: Duration) -> Option<Action> {
        if !self.action_sent {
            self.action_sent = true;
            info!("Hooking fish");
            return Some(Action::Press);
        }
        if signals.skill_check_active {
            self.transition(FishingPhase::SkillCheck, "skill bars appeared");
            return None;
        }
        let timeout = Duration::from_secs_f32(self.config.bite_detected_timeout);
        if elapsed >= timeout {
            info!("Skill bars never appeared, recasting");
            self.transition(FishingPhase::Idle, "no bars, recasting");
        }
        None
    }

    /// SKILL_CHECK: brain plays.  When bars are absent for >1s, decide
    /// catch vs loss based on the last-seen progress (threshold 20%).
    fn update_skill_check(&mut self, signals: &VisionSignals) -> Option<Action> {
        // Track progress whenever visible
        if let Some(progress) = signals.progress {
            self.last_progress = progress;
        }

        if signals.skill_check_active {
            // Bars visible — reset the loss timer
            self.vision_lost_at = None;
        } else {
            // Bars gone — start or check the timer
            let lost_at = *self.vision_lost_at.get_or_insert_with(Instant::now);
            if lost_at.elapsed() >= VISION_LOSS_TIMEOUT {
                if self.last_progress > 0.2 {
                    self.stats.catches += 1;
                    info!("Bars gone, progress {:.0}% — caught!", self.last_progress * 100.0);
                    self.transition(FishingPhase::Caught, "fish caught");
                } else {
                    self.stats.losses += 1;
                    info!("Bars gone, progress {:.0}% — lost", self.last_progress * 100.0);
                    self.transition(FishingPhase::Lost, "fish lost");
                }
            }
        }

        // Brain handles press/release — caller queries brain separately
        None
    }

    /// CAUGHT: click to collect, wait 500ms, → recast.
    fn update_caught(&mut self, elapsed: Duration) -> Option<Action> {
        if !self.action_sent {
            self.action_sent = true;
            info!("Collecting fish");
            return Some(Action::Press);
        }
        if elapsed >= Duration::from_millis(500) {
            self.transition(FishingPhase::Idle, "collected, recasting");
        }
        None
    }

    /// LOST: wait 500ms cooldown, → recast (or skip to WaitingForBite if
    /// the mouse release on skill-check exit already cast the rod).
    fn update_lost(&mut self, elapsed: Duration) -> Option<Action> {
        if elapsed >= Duration::from_millis(500) {
            if self.release_was_cast {
                info!("Release already cast — skipping to wait for bite");
                self.transition(FishingPhase::WaitingForBite, "release cast, waiting");
            } else {
                self.transition(FishingPhase::Idle, "cooldown done, recasting");
            }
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

        // Wait for transition (100ms for cast to register)
        std::thread::sleep(Duration::from_millis(120));
        controller.update(&signals);
        assert_eq!(controller.phase(), FishingPhase::WaitingForBite);
    }

    #[test]
    fn test_bite_detection() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);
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
    fn test_skill_check_catch() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);
        controller.transition(FishingPhase::SkillCheck, "test");

        // Play with good progress
        let active = VisionSignals {
            bite_detected: false,
            skill_check_active: true,
            bar_position: Some(0.5),
            dot_position: Some(0.5),
            progress: Some(0.8),
        };
        controller.update(&active);

        // Bars disappear
        let gone = VisionSignals {
            bite_detected: false,
            skill_check_active: false,
            bar_position: None,
            dot_position: None,
            progress: None,
        };
        controller.update(&gone);
        // Still in SKILL_CHECK — haven't waited 1s yet
        assert_eq!(controller.phase(), FishingPhase::SkillCheck);

        // Wait the full timeout
        std::thread::sleep(Duration::from_millis(1050));
        controller.update(&gone);
        assert_eq!(controller.phase(), FishingPhase::Caught);
        assert_eq!(controller.stats().catches, 1);
    }

    #[test]
    fn test_skill_check_loss() {
        let config = ControllerConfig::default();
        let mut controller = FishingController::new(config);
        controller.transition(FishingPhase::SkillCheck, "test");

        // Play with low progress
        let active = VisionSignals {
            bite_detected: false,
            skill_check_active: true,
            bar_position: Some(0.5),
            dot_position: Some(0.5),
            progress: Some(0.1),
        };
        controller.update(&active);

        // Bars disappear
        let gone = VisionSignals {
            bite_detected: false,
            skill_check_active: false,
            bar_position: None,
            dot_position: None,
            progress: None,
        };
        controller.update(&gone);

        // Wait the full timeout
        std::thread::sleep(Duration::from_millis(1050));
        controller.update(&gone);
        // Low progress → LOST phase (1s cooldown before recast)
        assert_eq!(controller.phase(), FishingPhase::Lost);
        assert_eq!(controller.stats().losses, 1);
    }

    #[test]
    fn test_bite_timeout_recasts() {
        let mut config = ControllerConfig::default();
        config.bite_detected_timeout = 0.1; // 100ms for test speed
        let mut controller = FishingController::new(config);
        controller.transition(FishingPhase::BiteDetected, "test");
        controller.action_sent = true; // skip hook click

        let signals = VisionSignals {
            bite_detected: false,
            skill_check_active: false,
            bar_position: None,
            dot_position: None,
            progress: None,
        };

        std::thread::sleep(Duration::from_millis(150));
        controller.update(&signals);
        // Should go straight to IDLE (recast), not LOST
        assert_eq!(controller.phase(), FishingPhase::Idle);
    }
}
