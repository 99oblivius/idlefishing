//! ROI tracking, velocity/acceleration estimation.

use std::collections::VecDeque;
use std::time::Duration;

/// Region of Interest for focused processing
#[derive(Debug, Clone)]
pub struct Roi {
    #[allow(dead_code)]
    pub x: u32,
    #[allow(dead_code)]
    pub y: u32,
    #[allow(dead_code)]
    pub width: u32,
    #[allow(dead_code)]
    pub height: u32,
}

/// Tracks the ROI around detected skill check bars
pub struct RoiTracker {
    current_roi: Option<Roi>,
    loss_counter: u32,
    max_loss_frames: u32,
    padding: f32,
}

impl RoiTracker {
    /// Create a new ROI tracker
    ///
    /// # Arguments
    /// * `max_loss_frames` - Number of consecutive frames without detection before falling back to full-frame scan
    /// * `padding` - Padding around detected bars as fraction of bounding box size (e.g., 0.2 = 20% margin)
    pub fn new(max_loss_frames: u32, padding: f32) -> Self {
        Self {
            current_roi: None,
            loss_counter: 0,
            max_loss_frames,
            padding,
        }
    }

    /// Update ROI based on detected bar pair bounding box
    ///
    /// If bars found: update/create ROI around them with padding.
    /// If bars not found: increment loss counter.
    /// Returns current ROI to use for next frame (None = full frame scan).
    ///
    /// # Arguments
    /// * `bar_bounds` - Bounding box (x, y, width, height) of detected bars, or None if not found
    /// * `frame_width` - Width of the full frame
    /// * `frame_height` - Height of the full frame
    pub fn update(
        &mut self,
        bar_bounds: Option<(u32, u32, u32, u32)>,
        frame_width: u32,
        frame_height: u32,
    ) -> Option<Roi> {
        match bar_bounds {
            Some((x, y, width, height)) => {
                // Bars detected - reset loss counter and create/update ROI
                self.loss_counter = 0;

                // Calculate padding in pixels
                let pad_x = (width as f32 * self.padding) as u32;
                let pad_y = (height as f32 * self.padding) as u32;

                // Create ROI with padding, clamped to frame boundaries
                let roi_x = x.saturating_sub(pad_x);
                let roi_y = y.saturating_sub(pad_y);
                let roi_width = (width + 2 * pad_x).min(frame_width - roi_x);
                let roi_height = (height + 2 * pad_y).min(frame_height - roi_y);

                self.current_roi = Some(Roi {
                    x: roi_x,
                    y: roi_y,
                    width: roi_width,
                    height: roi_height,
                });

                self.current_roi.clone()
            }
            None => {
                // Bars not found
                self.loss_counter += 1;

                if self.loss_counter >= self.max_loss_frames {
                    // Too many consecutive losses - reset to full-frame scan
                    self.current_roi = None;
                    None
                } else {
                    // Still within tolerance - keep using current ROI
                    self.current_roi.clone()
                }
            }
        }
    }

    /// Check if ROI is currently locked (tracking)
    pub fn is_locked(&self) -> bool {
        self.current_roi.is_some()
    }

    /// Force reset to full-frame scan
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.current_roi = None;
        self.loss_counter = 0;
    }
}

/// Estimates velocity and acceleration from position history
pub struct MotionEstimator {
    history: VecDeque<(f32, Duration)>, // (position, timestamp)
    max_history: usize,
    velocity: f32,
    acceleration: f32,
    smoothed_position: f32,
    velocity_alpha: f32,  // EMA smoothing for velocity
    accel_alpha: f32,     // EMA smoothing for acceleration
    last_velocity: f32,   // For acceleration calculation
    has_position: bool,
}

impl MotionEstimator {
    /// Create a new motion estimator
    ///
    /// # Arguments
    /// * `max_history` - Maximum number of position samples to retain
    /// * `velocity_alpha` - EMA smoothing factor for velocity (0.0 = no update, 1.0 = no smoothing)
    /// * `accel_alpha` - EMA smoothing factor for acceleration (0.0 = no update, 1.0 = no smoothing)
    pub fn new(max_history: usize, velocity_alpha: f32, accel_alpha: f32) -> Self {
        Self {
            history: VecDeque::with_capacity(max_history),
            max_history,
            velocity: 0.0,
            acceleration: 0.0,
            smoothed_position: 0.0,
            velocity_alpha,
            accel_alpha,
            last_velocity: 0.0,
            has_position: false,
        }
    }

    /// Record a new position measurement at the given timestamp
    ///
    /// Updates velocity and acceleration estimates using finite differences and EMA smoothing.
    ///
    /// # Arguments
    /// * `position` - The position measurement (e.g., bar center x-coordinate)
    /// * `timestamp` - The time when this measurement was taken
    pub fn update(&mut self, position: f32, timestamp: Duration) {
        // EMA smooth the position to reduce frame-to-frame jitter
        if self.has_position {
            self.smoothed_position = self.velocity_alpha * position
                + (1.0 - self.velocity_alpha) * self.smoothed_position;
        } else {
            self.smoothed_position = position;
            self.has_position = true;
        }

        // Add new measurement
        self.history.push_back((position, timestamp));

        // Maintain max history size
        while self.history.len() > self.max_history {
            self.history.pop_front();
        }

        // Need at least 2 samples to compute velocity
        if self.history.len() >= 2 {
            let (pos_current, time_current) = self.history[self.history.len() - 1];
            let (pos_prev, time_prev) = self.history[self.history.len() - 2];

            let dt = time_current.saturating_sub(time_prev).as_secs_f32();

            if dt > 0.0 {
                // Compute instantaneous velocity
                let instant_velocity = (pos_current - pos_prev) / dt;

                // Apply EMA smoothing
                self.velocity = self.velocity_alpha * instant_velocity
                    + (1.0 - self.velocity_alpha) * self.velocity;

                // Compute acceleration from velocity change
                let instant_accel = (self.velocity - self.last_velocity) / dt;

                // Apply EMA smoothing to acceleration
                self.acceleration = self.accel_alpha * instant_accel
                    + (1.0 - self.accel_alpha) * self.acceleration;

                // Update last velocity for next acceleration calculation
                self.last_velocity = self.velocity;
            }
        }
    }

    /// Get current smoothed velocity estimate
    pub fn velocity(&self) -> f32 {
        self.velocity
    }

    /// Get current smoothed acceleration estimate
    #[allow(dead_code)]
    pub fn acceleration(&self) -> f32 {
        self.acceleration
    }

    /// Get the EMA-smoothed position (reduces jitter from YOLO keypoints).
    pub fn smoothed_position(&self) -> Option<f32> {
        if self.has_position { Some(self.smoothed_position) } else { None }
    }

    /// Get the last known position
    #[allow(dead_code)]
    pub fn last_position(&self) -> Option<f32> {
        self.history.back().map(|(pos, _)| *pos)
    }

    /// Reset the estimator (e.g., on tracking loss)
    pub fn reset(&mut self) {
        self.history.clear();
        self.velocity = 0.0;
        self.acceleration = 0.0;
        self.smoothed_position = 0.0;
        self.last_velocity = 0.0;
        self.has_position = false;
    }
}

/// Combined tracker for skill check detection
pub struct SkillCheckTracker {
    pub roi_tracker: RoiTracker,
    pub bar_motion: MotionEstimator,
    pub dot_motion: MotionEstimator,
    pub progress_history: VecDeque<f32>,
}

impl SkillCheckTracker {
    /// Create a new skill check tracker from configuration
    pub fn new(config: &crate::config::VisionConfig) -> Self {
        let max_history = 60; // Store up to 1 second of history at 60 FPS

        Self {
            roi_tracker: RoiTracker::new(config.roi_loss_frames, config.roi_padding),
            bar_motion: MotionEstimator::new(
                max_history,
                config.velocity_smoothing,
                config.acceleration_smoothing,
            ),
            dot_motion: MotionEstimator::new(
                max_history,
                config.velocity_smoothing,
                config.acceleration_smoothing,
            ),
            progress_history: VecDeque::with_capacity(max_history),
        }
    }

    /// Update all tracking state for a new frame
    ///
    /// # Arguments
    /// * `bar_position` - Detected bar position (e.g., center x-coordinate), or None if not found
    /// * `dot_position` - Detected dot position (e.g., center x-coordinate), or None if not found
    /// * `progress` - Detected progress value (0.0 to 1.0), or None if not found
    /// * `bar_bounds` - Bounding box of detected bars (x, y, width, height), or None if not found
    /// * `frame_dims` - Dimensions of the frame (width, height)
    /// * `timestamp` - Timestamp of this frame
    pub fn update(
        &mut self,
        bar_position: Option<f32>,
        dot_position: Option<f32>,
        progress: Option<f32>,
        bar_bounds: Option<(u32, u32, u32, u32)>,
        frame_dims: (u32, u32),
        timestamp: Duration,
    ) {
        // Update ROI tracker
        let (frame_width, frame_height) = frame_dims;
        self.roi_tracker.update(bar_bounds, frame_width, frame_height);

        // Update motion estimators if positions are available
        if let Some(pos) = bar_position {
            self.bar_motion.update(pos, timestamp);
        }

        if let Some(pos) = dot_position {
            self.dot_motion.update(pos, timestamp);
        }

        // Update progress history
        if let Some(prog) = progress {
            self.progress_history.push_back(prog);
            // Maintain max history size (same as motion estimators)
            while self.progress_history.len() > 30 {
                self.progress_history.pop_front();
            }
        }

        // If we lost all tracking, reset motion estimators
        if bar_position.is_none() && dot_position.is_none() && bar_bounds.is_none() {
            // Don't reset immediately - let the ROI tracker handle loss tolerance
            // Only reset if ROI tracker has given up
            if !self.roi_tracker.is_locked() {
                self.bar_motion.reset();
                self.dot_motion.reset();
                self.progress_history.clear();
            }
        }
    }

    /// Get the current ROI for the next frame
    #[allow(dead_code)]
    pub fn get_roi(&self) -> Option<&Roi> {
        self.roi_tracker.current_roi.as_ref()
    }

    /// Check if we're actively tracking the skill check
    #[allow(dead_code)]
    pub fn is_tracking(&self) -> bool {
        self.roi_tracker.is_locked()
            || self.bar_motion.last_position().is_some()
            || self.dot_motion.last_position().is_some()
    }

    /// Reset all tracking state
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.roi_tracker.reset();
        self.bar_motion.reset();
        self.dot_motion.reset();
        self.progress_history.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roi_tracker_basic() {
        let mut tracker = RoiTracker::new(3, 0.2);

        // Initially not locked
        assert!(!tracker.is_locked());

        // Detect bars - should create ROI
        let roi = tracker.update(Some((100, 100, 200, 50)), 1920, 1080);
        assert!(roi.is_some());
        assert!(tracker.is_locked());

        let roi = roi.unwrap();
        // Should have padding (20% of 200 = 40 pixels on each side)
        assert_eq!(roi.x, 60); // 100 - 40
        assert_eq!(roi.width, 280); // 200 + 2*40
    }

    #[test]
    fn test_roi_tracker_loss() {
        let mut tracker = RoiTracker::new(3, 0.2);

        // Establish tracking
        tracker.update(Some((100, 100, 200, 50)), 1920, 1080);
        assert!(tracker.is_locked());

        // Lose tracking for 2 frames - should still maintain ROI
        let roi = tracker.update(None, 1920, 1080);
        assert!(roi.is_some());
        let roi = tracker.update(None, 1920, 1080);
        assert!(roi.is_some());

        // Third frame of loss - should reset to full-frame
        let roi = tracker.update(None, 1920, 1080);
        assert!(roi.is_none());
        assert!(!tracker.is_locked());
    }

    #[test]
    fn test_roi_tracker_boundary_clamping() {
        let mut tracker = RoiTracker::new(3, 0.5);

        // Detect bars near edge of frame
        let roi = tracker.update(Some((10, 10, 100, 50)), 200, 200);
        assert!(roi.is_some());

        let roi = roi.unwrap();
        // Should be clamped to frame boundaries
        assert_eq!(roi.x, 0); // Can't go negative
        assert!(roi.width <= 200); // Can't exceed frame width
    }

    #[test]
    fn test_motion_estimator_velocity() {
        let mut estimator = MotionEstimator::new(30, 1.0, 1.0); // No smoothing for easier testing

        // Add samples moving at constant velocity
        estimator.update(0.0, Duration::from_millis(0));
        estimator.update(10.0, Duration::from_millis(100)); // 100 pixels/sec

        let velocity = estimator.velocity();
        assert!((velocity - 100.0).abs() < 1.0); // Should be approximately 100 px/s
    }

    #[test]
    fn test_motion_estimator_reset() {
        let mut estimator = MotionEstimator::new(30, 0.5, 0.5);

        estimator.update(0.0, Duration::from_millis(0));
        estimator.update(10.0, Duration::from_millis(100));

        assert!(estimator.velocity() != 0.0);
        assert!(estimator.last_position().is_some());

        estimator.reset();

        assert_eq!(estimator.velocity(), 0.0);
        assert_eq!(estimator.acceleration(), 0.0);
        assert!(estimator.last_position().is_none());
    }

    #[test]
    fn test_skill_check_tracker_integration() {
        let config = crate::config::VisionConfig::default();
        let mut tracker = SkillCheckTracker::new(&config);

        // Initially not tracking
        assert!(!tracker.is_tracking());

        // Update with detection
        tracker.update(
            Some(100.0),                    // bar_position
            Some(150.0),                    // dot_position
            Some(0.5),                      // progress
            Some((100, 100, 200, 50)),      // bar_bounds
            (1920, 1080),                   // frame_dims
            Duration::from_millis(0),       // timestamp
        );

        // Should be tracking now
        assert!(tracker.is_tracking());
        assert!(tracker.get_roi().is_some());

        // Reset should clear everything
        tracker.reset();
        assert!(!tracker.is_tracking());
        assert!(tracker.get_roi().is_none());
    }
}
