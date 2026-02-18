//! State definitions and transitions.

/// The fishing game phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FishingPhase {
    Idle,
    WaitingForBite,
    BiteDetected,
    SkillCheck,
    Caught,
    Lost,
}

impl std::fmt::Display for FishingPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => write!(f, "IDLE"),
            Self::WaitingForBite => write!(f, "WAITING_FOR_BITE"),
            Self::BiteDetected => write!(f, "BITE_DETECTED"),
            Self::SkillCheck => write!(f, "SKILL_CHECK"),
            Self::Caught => write!(f, "CAUGHT"),
            Self::Lost => write!(f, "LOST"),
        }
    }
}

/// Actions the controller can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Action {
    Press,
    Release,
}

/// Input signals from the vision pipeline.
#[allow(dead_code)]
pub struct VisionSignals {
    pub bite_detected: bool,
    pub skill_check_active: bool,
    pub bar_position: Option<f32>,
    pub dot_position: Option<f32>,
    pub progress: Option<f32>,
}

/// Transition result from a state update.
#[allow(dead_code)]
pub struct StateTransition {
    pub new_phase: FishingPhase,
    pub action: Option<Action>,
    pub reason: &'static str,
}
