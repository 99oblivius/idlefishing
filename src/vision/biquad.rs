//! Second-order Butterworth low-pass filter (Direct Form II Transposed).
//!
//! Designed to replace EMA chains in both the live vision tracker and the
//! simulation observation filter. A single biquad on position produces
//! pre-smoothed derivatives, eliminating the live/sim mismatch where the
//! live pipeline derived velocity from raw deltas while the sim derived
//! from smoothed deltas.

use std::f32::consts::PI;

/// Second-order Butterworth low-pass, Direct Form II Transposed.
pub struct BiquadLowPass {
    // Coefficients (normalized)
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    // Delay line
    z1: f32,
    z2: f32,
    // State
    initialized: bool,
}

impl BiquadLowPass {
    /// Create a new Butterworth low-pass filter.
    ///
    /// `cutoff_hz` is clamped to 0.95 * fs/2 (Nyquist guard).
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let mut filter = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            initialized: false,
        };
        filter.compute_coefficients(cutoff_hz, sample_rate);
        filter
    }

    /// Compute Butterworth biquad coefficients.
    fn compute_coefficients(&mut self, cutoff_hz: f32, sample_rate: f32) {
        // Nyquist guard: clamp cutoff to 95% of Nyquist
        let nyquist = sample_rate / 2.0;
        let fc = cutoff_hz.clamp(0.1, 0.95 * nyquist);

        let omega = 2.0 * PI * fc / sample_rate;
        let cos_omega = omega.cos();
        let sin_omega = omega.sin();

        // Q = 1/sqrt(2) for Butterworth (maximally flat passband)
        let q = core::f32::consts::FRAC_1_SQRT_2;
        let alpha = sin_omega / (2.0 * q);

        let a0 = 1.0 + alpha;
        let one_minus_cos = 1.0 - cos_omega;

        self.b0 = (one_minus_cos / 2.0) / a0;
        self.b1 = one_minus_cos / a0;
        self.b2 = (one_minus_cos / 2.0) / a0;
        self.a1 = (-2.0 * cos_omega) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    /// Filter one sample through the biquad (Direct Form II Transposed).
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Pre-fill the delay line so the first output equals `x0` with zero
    /// transient (steady-state initialization).
    pub fn initialize(&mut self, x0: f32) {
        // For a DC input x0, steady-state output y_ss = x0 (unity DC gain).
        // Solving the DF2T difference equations at steady state:
        //   z2 = x0 * (b2 - a2)
        //   z1 = x0 * (b1 + b2 - a1 - a2)
        // (z1 includes the z2 carry-over term from the recurrence)
        self.z2 = x0 * (self.b2 - self.a2);
        self.z1 = x0 * (self.b1 + self.b2 - self.a1 - self.a2);
        self.initialized = true;
    }

    /// Clear filter state (delay line and initialization flag).
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.initialized = false;
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dc_passthrough() {
        // A low-pass filter should pass DC (constant signal) unchanged.
        let mut f = BiquadLowPass::new(4.0, 60.0);
        f.initialize(0.5);
        for _ in 0..100 {
            let y = f.process(0.5);
            assert!((y - 0.5).abs() < 1e-4, "DC passthrough failed: y={}", y);
        }
    }

    #[test]
    fn test_initialization_no_transient() {
        let mut f = BiquadLowPass::new(4.0, 60.0);
        f.initialize(0.7);
        // First output should be very close to 0.7
        let y = f.process(0.7);
        assert!((y - 0.7).abs() < 1e-4, "Transient on init: y={}", y);
    }

    #[test]
    fn test_attenuates_high_frequency() {
        // Feed a signal alternating between 0 and 1 (Nyquist/2 frequency).
        // The filter should attenuate it heavily.
        let mut f = BiquadLowPass::new(4.0, 60.0);
        f.initialize(0.5);
        let mut last = 0.5_f32;
        for i in 0..200 {
            let x = if i % 2 == 0 { 1.0 } else { 0.0 };
            last = f.process(x);
        }
        // Output should be near 0.5 (the mean), not swinging 0-1
        assert!((last - 0.5).abs() < 0.15, "High freq not attenuated: y={}", last);
    }

    #[test]
    fn test_reset() {
        let mut f = BiquadLowPass::new(4.0, 60.0);
        f.initialize(0.8);
        f.process(0.8);
        f.reset();
        // After reset, processing should start fresh (no initialized state)
        let y = f.process(0.0);
        assert!(y.abs() < 0.01, "Reset didn't clear state: y={}", y);
    }

    #[test]
    fn test_nyquist_guard() {
        // Cutoff at 100Hz with fs=60Hz should be clamped
        let f = BiquadLowPass::new(100.0, 60.0);
        // Filter should still work (not NaN/inf)
        let mut f = f;
        f.initialize(0.5);
        let y = f.process(0.5);
        assert!(y.is_finite(), "Nyquist guard produced non-finite: {}", y);
    }
}
