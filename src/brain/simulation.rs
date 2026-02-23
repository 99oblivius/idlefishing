//! Simulation pre-training: pure-Rust physics simulator for the fishing skill check.
//!
//! Runs thousands of episodes per second to give the PPO brain basic competence
//! (keep bar near fish, respond to gravity, don't spam clicks) before live gameplay.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use rand::Rng;

use rayon::prelude::*;

use crate::brain::neural::NeuralBrain;
use crate::brain::{Brain, SkillCheckInput};
use crate::config::{BrainConfig, NeuralConfig, SimulationConfig, TrainingConfig};

// ---------------------------------------------------------------------------
// ObservationFilter — replicates the live vision pipeline's signal chain
// ---------------------------------------------------------------------------

/// Stateful filter that transforms clean sim state into noisy raw observations.
/// No biquad filtering — the neural net learns to handle noise directly.
///
/// Signal chain per position channel:
///   raw sim position
///     → + correlated noise (IIR low-pass on white noise)
///     → + occasional spike
///     → quantize
///     → occasional sticky (repeat prev detection)
///     → derive velocity from noisy position delta + noise_level jitter
///     → derive acceleration from velocity delta + noise_level jitter
struct ObservationFilter {
    // Per-channel state (bar, fish)
    bar: ChannelState,
    fish: ChannelState,
}

struct ChannelState {
    // Correlated noise state (IIR filter)
    noise_state: f32,
    // Previous raw detection (for sticky frames)
    prev_detection: f32,
    // Noisy position and derivatives (no biquad)
    noisy_position: f32,
    prev_noisy_position: f32,
    velocity: f32,
    prev_velocity: f32,
    acceleration: f32,
    // Whether we've seen at least one observation
    initialized: bool,
}

impl ChannelState {
    fn new() -> Self {
        Self {
            noise_state: 0.0,
            prev_detection: 0.5,
            noisy_position: 0.5,
            prev_noisy_position: 0.5,
            velocity: 0.0,
            prev_velocity: 0.0,
            acceleration: 0.0,
            initialized: false,
        }
    }

    fn reset(&mut self, initial_pos: f32) {
        self.noise_state = 0.0;
        self.prev_detection = initial_pos;
        self.noisy_position = initial_pos;
        self.prev_noisy_position = initial_pos;
        self.velocity = 0.0;
        self.prev_velocity = 0.0;
        self.acceleration = 0.0;
        self.initialized = false;
    }

    /// Process one frame through the noisy pipeline. Returns (position, velocity, acceleration).
    ///
    /// Signal chain: noise injection (steps 1-4)
    /// → derive velocity from noisy position delta + jitter (step 5)
    /// → derive acceleration from velocity delta + jitter (step 6)
    fn process(
        &mut self,
        raw_pos: f32,
        dt: f32,
        cfg: &SimulationConfig,
        rng: &mut impl Rng,
    ) -> (f32, f32, f32) {
        // 1. Correlated noise: IIR low-pass on white noise
        let white = rng.gen_range(-1.0..1.0) * cfg.observation_noise;
        self.noise_state = cfg.noise_correlation * self.noise_state
            + (1.0 - cfg.noise_correlation) * white;
        let mut detection = raw_pos + self.noise_state;

        // 2. Occasional spike
        if rng.gen::<f32>() < cfg.noise_spike_prob {
            detection += rng.gen_range(-1.0..1.0) * cfg.observation_noise * cfg.noise_spike_scale;
        }

        // 3. Quantize (CNN output precision)
        if cfg.noise_quantization > 0.0 {
            detection = (detection / cfg.noise_quantization).round() * cfg.noise_quantization;
        }

        // 4. Sticky frame (repeat previous detection)
        if rng.gen::<f32>() < cfg.noise_sticky_prob {
            detection = self.prev_detection;
        }
        self.prev_detection = detection;

        detection = detection.clamp(0.0, 1.0);

        // Update noisy position
        if !self.initialized {
            self.noisy_position = detection;
            self.prev_noisy_position = detection;
            self.initialized = true;
        } else {
            self.prev_noisy_position = self.noisy_position;
            self.noisy_position = detection;
        }

        // 5. Velocity from noisy position delta + noise_level-scaled jitter
        let raw_vel = if dt > 0.0 {
            (self.noisy_position - self.prev_noisy_position) / dt
        } else {
            0.0
        };
        let vel_jitter = rng.gen_range(-1.0..1.0) * cfg.noise_level * 0.5;
        self.prev_velocity = self.velocity;
        self.velocity = (raw_vel + vel_jitter).clamp(-10.0, 10.0);

        // 6. Acceleration from velocity delta + noise_level-scaled jitter
        let raw_acc = if dt > 0.0 {
            (self.velocity - self.prev_velocity) / dt
        } else {
            0.0
        };
        let acc_jitter = rng.gen_range(-1.0..1.0) * cfg.noise_level * 2.0;
        self.acceleration = (raw_acc + acc_jitter).clamp(-15.0, 15.0);

        (
            self.noisy_position,
            self.velocity,
            self.acceleration,
        )
    }
}

impl ObservationFilter {
    fn new() -> Self {
        Self {
            bar: ChannelState::new(),
            fish: ChannelState::new(),
        }
    }

    fn reset(&mut self, bar_pos: f32, fish_pos: f32) {
        self.bar.reset(bar_pos);
        self.fish.reset(fish_pos);
    }
}

// ---------------------------------------------------------------------------
// SimEnvironment — pure-Rust physics simulator
// ---------------------------------------------------------------------------

pub struct SimEnvironment {
    // Bar state
    pub bar_position: f32,
    pub bar_velocity: f32,
    bar_prev_velocity: f32, // for acceleration calculation

    // Fish state — target-seeking with ease-in/ease-out
    pub fish_position: f32,
    pub fish_velocity: f32,
    fish_prev_velocity: f32, // for acceleration calculation
    fish_start: f32,         // position at start of current trip
    fish_target: f32,        // target position for current trip
    fish_frame: u32,         // current frame within trip
    fish_trip_frames: u32,   // total frames for this trip
    fish_prev_position: f32, // for velocity calculation
    fish_pause_frames: u32,  // frames remaining in pause at target
    fish_pausing: bool,      // whether fish is paused at target

    // Progress
    pub progress: f32,

    // Episode step counter (for speed bonus)
    step_count: u32,

    // Input lag: ring buffer of delayed actions
    action_buffer: Vec<bool>,
    action_write_idx: usize,

    // Observation filter (replicates live vision pipeline)
    obs_filter: ObservationFilter,

    // Config
    cfg: SimulationConfig,
}

impl SimEnvironment {
    pub fn new(cfg: &SimulationConfig) -> Self {
        let lag = cfg.input_lag_frames.max(1) as usize;
        let mut env = Self {
            bar_position: 0.5,
            bar_velocity: 0.0,
            bar_prev_velocity: 0.0,
            fish_position: 0.5,
            fish_velocity: 0.0,
            fish_prev_velocity: 0.0,
            fish_start: 0.5,
            fish_target: 0.5,
            fish_frame: 0,
            fish_trip_frames: 1,
            fish_prev_position: 0.5,
            fish_pause_frames: 0,
            fish_pausing: false,
            progress: 0.0,
            step_count: 0,
            action_buffer: vec![false; lag],
            action_write_idx: 0,
            obs_filter: ObservationFilter::new(),
            cfg: cfg.clone(),
        };
        env.reset();
        env
    }

    fn pick_new_fish_trip(&mut self) {
        let mut rng = rand::thread_rng();
        self.fish_start = self.fish_position;

        // Pick a target within [min_move, max_move] distance from current position,
        // with random direction, clamped to [0.02, 0.98].
        let min_d = self.cfg.fish_min_move.max(0.0);
        let max_d = self.cfg.fish_max_move.max(min_d + 0.01);
        let distance = rng.gen_range(min_d..=max_d);
        let direction = if rng.gen::<bool>() { 1.0 } else { -1.0 };
        self.fish_target = (self.fish_position + direction * distance).clamp(0.02, 0.98);

        let min_frames = (self.cfg.fish_min_trip_secs * self.cfg.steps_per_second).max(1.0) as u32;
        let max_frames = (self.cfg.fish_max_trip_secs * self.cfg.steps_per_second).max(min_frames as f32 + 1.0) as u32;
        self.fish_trip_frames = rng.gen_range(min_frames..=max_frames);
        self.fish_frame = 0;
    }

    pub fn reset(&mut self) {
        self.bar_position = 0.5;
        self.bar_velocity = 0.0;
        self.bar_prev_velocity = 0.0;
        self.fish_position = 0.5;
        self.fish_velocity = 0.0;
        self.fish_prev_velocity = 0.0;
        self.fish_prev_position = self.fish_position;
        self.fish_pause_frames = 0;
        self.fish_pausing = false;
        self.progress = 0.1;
        self.step_count = 0;
        // Reset action buffer
        for a in &mut self.action_buffer {
            *a = false;
        }
        self.action_write_idx = 0;
        self.obs_filter.reset(0.5, 0.5);
        self.pick_new_fish_trip();
    }

    /// Advance one simulation frame. Returns (reward, done).
    /// The `pressing` action is delayed by `input_lag_frames` before affecting physics.
    /// Physics are dt-scaled: config values are per-second, multiplied by dt = 1/fps.
    pub fn step(&mut self, pressing: bool) -> (f32, bool) {
        let dt = 1.0 / self.cfg.steps_per_second;
        self.step_count += 1;

        // --- Input lag: write new action, read delayed action ---
        let delayed_pressing = if self.action_buffer.is_empty() {
            pressing
        } else {
            let read_idx = self.action_write_idx;
            let delayed = self.action_buffer[read_idx];
            self.action_buffer[read_idx] = pressing;
            self.action_write_idx = (self.action_write_idx + 1) % self.action_buffer.len();
            delayed
        };

        // --- Bar physics (dt-scaled) ---
        self.bar_prev_velocity = self.bar_velocity;

        let acceleration = if delayed_pressing {
            self.cfg.thrust * dt
        } else {
            -self.cfg.gravity * dt
        };

        self.bar_velocity += acceleration;
        // Damping: exponential decay scaled by dt (1 - damping*dt approximates e^(-damping*dt))
        self.bar_velocity *= 1.0 - self.cfg.damping * dt;
        self.bar_velocity = self.bar_velocity.clamp(-self.cfg.max_velocity * dt, self.cfg.max_velocity * dt);
        self.bar_position += self.bar_velocity;

        // Bounce off boundaries
        if self.bar_position <= 0.0 {
            self.bar_position = 0.0;
            self.bar_velocity = self.bar_velocity.abs() * self.cfg.bounce;
        } else if self.bar_position >= 1.0 {
            self.bar_position = 1.0;
            self.bar_velocity = -self.bar_velocity.abs() * self.cfg.bounce;
        }

        // --- Fish: ease-in/ease-out toward target, with optional pause ---
        self.fish_prev_position = self.fish_position;

        if self.fish_pausing {
            // Dwelling at target before picking a new trip
            if self.fish_pause_frames > 0 {
                self.fish_pause_frames -= 1;
            } else {
                self.fish_pausing = false;
                self.pick_new_fish_trip();
            }
        } else {
            self.fish_frame += 1;

            if self.fish_frame >= self.fish_trip_frames {
                // Arrived at target — enter pause phase
                self.fish_position = self.fish_target;
                let min_pause = (self.cfg.fish_min_pause_secs * self.cfg.steps_per_second).max(0.0) as u32;
                let max_pause = (self.cfg.fish_max_pause_secs * self.cfg.steps_per_second).max(min_pause as f32) as u32;
                if max_pause > 0 {
                    self.fish_pause_frames = rand::thread_rng().gen_range(min_pause..=max_pause);
                    self.fish_pausing = true;
                } else {
                    self.pick_new_fish_trip();
                }
            } else {
                // Cosine ease-in-out: smoothly accelerate then decelerate
                let t = self.fish_frame as f32 / self.fish_trip_frames as f32;
                let ease = (1.0 - (t * std::f32::consts::PI).cos()) / 2.0;
                self.fish_position = self.fish_start + (self.fish_target - self.fish_start) * ease;
            }
        }

        // Compute velocity from position delta (for SkillCheckInput)
        self.fish_prev_velocity = self.fish_velocity;
        self.fish_velocity = self.fish_position - self.fish_prev_position;

        // --- Check if fish is inside bar ---
        let half_bar = self.cfg.bar_size / 2.0;
        let bar_top = (self.bar_position + half_bar).min(1.0);
        let bar_bottom = (self.bar_position - half_bar).max(0.0);
        let fish_inside = self.fish_position >= bar_bottom && self.fish_position <= bar_top;

        // --- Progress (dt-scaled) ---
        let prev_progress = self.progress;
        if fish_inside {
            self.progress += self.cfg.progress_gain * dt;
        } else {
            self.progress -= self.cfg.progress_drain * dt;
        }
        self.progress = self.progress.clamp(0.0, 1.0);
        let progress_delta = self.progress - prev_progress;

        // --- Reward ---
        // Pure progress-based: independent of raw detection inputs.
        // Asymmetric: losing progress costs more than gaining it rewards.
        let mut reward = if progress_delta > 0.0 {
            progress_delta * self.cfg.reward_progress_gain
        } else {
            progress_delta * self.cfg.reward_progress_loss
        };
        // Done if caught (progress >= threshold) or lost (progress hit 0 after starting)
        let done = self.progress >= self.cfg.catch_threshold || self.progress <= 0.0;
        // Terminal bonuses
        if done {
            if self.progress >= self.cfg.catch_threshold {
                // Speed bonus: faster catch = bigger reward
                let speed = 1.0 - (self.step_count as f32 / self.cfg.max_steps_per_episode as f32);
                reward += self.cfg.reward_catch_bonus * speed;
            } else {
                reward += self.cfg.reward_fail_penalty;
            }
        }

        (reward, done)
    }

    /// Produce a SkillCheckInput matching what the real vision pipeline emits.
    /// Runs raw sim state through the ObservationFilter which adds correlated
    /// noise, spikes, quantization, sticky frames, and EMA smoothing — matching
    /// the live YOLO + Bar CNN + EMA tracker signal chain.
    pub fn to_skill_check_input(&mut self) -> SkillCheckInput {
        let dt = 1.0 / self.cfg.steps_per_second;
        let mut rng = rand::thread_rng();

        let (bar_pos, bar_vel, bar_acc) =
            self.obs_filter.bar.process(self.bar_position, dt, &self.cfg, &mut rng);
        let (fish_pos, fish_vel, fish_acc) =
            self.obs_filter.fish.process(self.fish_position, dt, &self.cfg, &mut rng);

        // Progress gets simple noise (not a derivative signal, no EMA chain)
        let progress_noise = if self.cfg.progress_noise > 0.0 {
            rng.gen_range(-1.0..1.0) * self.cfg.progress_noise
        } else {
            0.0
        };
        let noisy_progress = (self.progress + progress_noise).clamp(0.0, 1.0);

        let half_bar = self.cfg.bar_size / 2.0;
        let bar_top = (bar_pos + half_bar).min(1.0);
        let bar_bottom = (bar_pos - half_bar).max(0.0);
        // Derive center from clamped edges: the live vision CNN cannot see
        // past gauge boundaries, so bar_position near edges reflects the
        // visible midpoint, not the true physics center.
        let bar_center = (bar_top + bar_bottom) / 2.0;

        SkillCheckInput {
            bar_top,
            bar_position: bar_center,
            bar_bottom,
            bar_velocity: bar_vel,
            bar_acceleration: bar_acc,
            dot_position: fish_pos,
            dot_velocity: fish_vel,
            dot_acceleration: fish_acc,
            progress: noisy_progress,
        }
    }
}

// ---------------------------------------------------------------------------
// SimTrainingMsg — progress messages for the UI
// ---------------------------------------------------------------------------

pub enum SimTrainingMsg {
    Log(String),
    Episode {
        episode: u32,
        mean_reward: f32,
        progress_reached: f32,
        clicks: u32,
        policy_loss: f32,
        entropy: f32,
    },
    Complete {
        success: bool,
        episodes_completed: u32,
        final_mean_reward: f32,
        training_time_secs: f64,
        model_path: std::path::PathBuf,
    },
}

// ---------------------------------------------------------------------------
// run_pretraining — background training loop
// ---------------------------------------------------------------------------

pub fn run_pretraining(
    model_path: std::path::PathBuf,
    sim_cfg: SimulationConfig,
    neural_cfg: NeuralConfig,
    training_cfg: TrainingConfig,
    tx: async_channel::Sender<SimTrainingMsg>,
    stop: Arc<AtomicBool>,
) {
    let start_time = Instant::now();

    let brain_config = BrainConfig {
        active: crate::config::BrainActive::Neural,
        model_path: model_path.clone(),
    };
    // Sim pre-training always trains (override freeze_weights)
    let mut sim_neural_cfg = neural_cfg.clone();
    sim_neural_cfg.freeze_weights = false;
    let mut brain = NeuralBrain::new(&brain_config, &sim_neural_cfg, &training_cfg);

    let mut sim = SimEnvironment::new(&sim_cfg);
    let mut reward_history: Vec<f32> = Vec::with_capacity(sim_cfg.num_episodes as usize);

    let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
        "Starting simulation pre-training: {} episodes, max {} steps/ep",
        sim_cfg.num_episodes, sim_cfg.max_steps_per_episode,
    )));

    for episode in 0..sim_cfg.num_episodes {
        if stop.load(Ordering::Relaxed) {
            let _ = tx.send_blocking(SimTrainingMsg::Log("Training stopped by user.".to_string()));
            break;
        }

        sim.reset();
        let mut clicks = 0_u32;
        let mut prev_pressing = false;
        let mut steps = 0_u32;
        let mut frames_inside = 0_u32;

        for _ in 0..sim_cfg.max_steps_per_episode {
            let input = sim.to_skill_check_input();
            let action = brain.decide(&input);
            let pressing = action == crate::brain::Action::Press;

            if pressing && !prev_pressing {
                clicks += 1;
            }
            prev_pressing = pressing;

            let (_, done) = sim.step(pressing);
            steps += 1;

            // Track fish-in-bar fraction (the real performance metric)
            let half = sim_cfg.bar_size / 2.0;
            let bar_top = (sim.bar_position + half).min(1.0);
            let bar_bottom = (sim.bar_position - half).max(0.0);
            if sim.fish_position >= bar_bottom && sim.fish_position <= bar_top {
                frames_inside += 1;
            }

            if done {
                break;
            }
        }

        brain.end_round();

        // Mean reward = fraction of time fish was inside bar (0..1, higher = better)
        let mean_reward = frames_inside as f32 / steps.max(1) as f32;
        reward_history.push(mean_reward);

        // Compute rolling mean for early stop check
        let window = sim_cfg.target_window as usize;
        let rolling_mean = if reward_history.len() >= window {
            let slice = &reward_history[reward_history.len() - window..];
            slice.iter().sum::<f32>() / window as f32
        } else {
            mean_reward
        };

        // Extract loss info from brain debug
        let debug = brain.debug_info().unwrap_or_default();

        let _ = tx.send_blocking(SimTrainingMsg::Episode {
            episode: episode + 1,
            mean_reward,
            progress_reached: sim.progress,
            clicks,
            policy_loss: debug.last_loss,
            entropy: 0.0,
        });

        // Console log every 10 episodes
        if (episode + 1) % 10 == 0 {
            let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
                "\x1b[36mEp {:>4}/{}\x1b[0m  inside={:.1}%  rolling={:.1}%  progress={:.2}  clicks={}  steps={}  loss={:.4}",
                episode + 1, sim_cfg.num_episodes,
                mean_reward * 100.0, rolling_mean * 100.0,
                sim.progress, clicks, steps, debug.last_loss,
            )));
        }

        // Early stop
        if reward_history.len() >= window && rolling_mean >= sim_cfg.target_reward {
            let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
                "\x1b[32mEarly stop: rolling mean {:.3} >= target {:.3}\x1b[0m",
                rolling_mean, sim_cfg.target_reward,
            )));
            break;
        }
    }

    // Save weights
    brain.force_save();
    let elapsed = start_time.elapsed().as_secs_f64();

    let final_mean = if reward_history.is_empty() {
        0.0
    } else {
        let window = sim_cfg.target_window as usize;
        if reward_history.len() >= window {
            let slice = &reward_history[reward_history.len() - window..];
            slice.iter().sum::<f32>() / window as f32
        } else {
            reward_history.iter().sum::<f32>() / reward_history.len() as f32
        }
    };

    let _ = tx.send_blocking(SimTrainingMsg::Complete {
        success: true,
        episodes_completed: reward_history.len() as u32,
        final_mean_reward: final_mean,
        training_time_secs: elapsed,
        model_path,
    });
}

// ---------------------------------------------------------------------------
// Genetic Algorithm pre-training
// ---------------------------------------------------------------------------

/// Total number of floats in the actor portion of the network:
/// fc1_weight[32×10] + fc1_bias[32] + fc2_weight[16×32] + fc2_bias[16] + actor_weight[1×16] + actor_bias[1]
const GA_GENOME_SIZE: usize = 320 + 32 + 512 + 16 + 16 + 1; // = 897

/// Build the 10-element feature vector from SkillCheckInput (mirrors NeuralBrain::build_features).
fn ga_build_features(state: &SkillCheckInput) -> [f32; 10] {
    let gap = state.dot_position - state.bar_position;
    let bar_size = (state.bar_top - state.bar_bottom).max(1e-6);
    let signed_edge_dist = if state.dot_position >= state.bar_bottom
        && state.dot_position <= state.bar_top
    {
        let to_top = state.bar_top - state.dot_position;
        let to_bottom = state.dot_position - state.bar_bottom;
        to_top.min(to_bottom)
    } else {
        let to_top = (state.dot_position - state.bar_top).abs();
        let to_bottom = (state.dot_position - state.bar_bottom).abs();
        -to_top.min(to_bottom)
    };
    // Normalize derivatives with tanh squashing (must match NeuralBrain::build_features)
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

/// Manual forward pass through the actor network using flat genome weights.
/// Returns P(press) in [0, 1].
fn ga_forward(genome: &[f32], input: &[f32; 10]) -> f32 {
    // fc1: 10 → 32 (weight: [32×10], bias: [32])
    let w1 = &genome[0..320];
    let b1 = &genome[320..352];
    let mut h1 = [0.0_f32; 32];
    for i in 0..32 {
        let mut sum = b1[i];
        for j in 0..10 {
            sum += w1[i * 10 + j] * input[j];
        }
        h1[i] = sum.max(0.0); // relu
    }

    // fc2: 32 → 16 (weight: [16×32], bias: [16])
    let w2 = &genome[352..864];
    let b2 = &genome[864..880];
    let mut h2 = [0.0_f32; 16];
    for i in 0..16 {
        let mut sum = b2[i];
        for j in 0..32 {
            sum += w2[i * 32 + j] * h1[j];
        }
        h2[i] = sum.max(0.0); // relu
    }

    // actor: 16 → 1 (weight: [1×16], bias: [1])
    let w3 = &genome[880..896];
    let b3 = genome[896];
    let mut logit = b3;
    for j in 0..16 {
        logit += w3[j] * h2[j];
    }

    // sigmoid
    1.0 / (1.0 + (-logit).exp())
}

/// Evaluate a genome over N episodes, returning composite fitness score.
/// Uses deterministic actions (threshold at 0.5) for consistent evaluation.
/// Fitness = fish-in-bar quality + catch bonus + speed bonus.
fn evaluate_genome(
    genome: &[f32],
    sim_cfg: &SimulationConfig,
    episodes: u32,
) -> f32 {
    let mut total_fitness = 0.0_f32;
    let max_steps = sim_cfg.max_steps_per_episode;

    for _ in 0..episodes {
        let mut sim = SimEnvironment::new(sim_cfg);
        let mut frames_inside = 0_u32;
        let mut steps = 0_u32;
        let mut caught = false;

        for _ in 0..max_steps {
            let input = sim.to_skill_check_input();
            let features = ga_build_features(&input);
            let prob = ga_forward(genome, &features);
            // Deterministic action: threshold at 0.5 (no stochastic sampling)
            let pressing = prob >= 0.5;

            let (_, done) = sim.step(pressing);
            steps += 1;

            // Check fish inside bar
            let half = sim_cfg.bar_size / 2.0;
            let bar_top = (sim.bar_position + half).min(1.0);
            let bar_bottom = (sim.bar_position - half).max(0.0);
            if sim.fish_position >= bar_bottom && sim.fish_position <= bar_top {
                frames_inside += 1;
            }

            if done {
                caught = sim.progress >= sim_cfg.catch_threshold;
                break;
            }
        }

        // Composite fitness:
        // - fish_in_bar: fraction of time fish was inside bar (0..1)
        // - catch bonus + speed bonus for completing the catch quickly
        // - failed episodes (progress hit 0) get only scaled fish_in_bar
        let fish_in_bar = frames_inside as f32 / steps.max(1) as f32;

        let episode_fitness = if caught {
            let speed = 1.0 - (steps as f32 / max_steps as f32);
            0.4 * fish_in_bar + 0.4 + 0.2 * speed
        } else {
            0.4 * fish_in_bar
        };
        total_fitness += episode_fitness;
    }

    total_fitness / episodes as f32
}

/// Run GA pre-training: evolve a population of genomes to maximize fish-in-bar fitness.
pub fn run_ga_pretraining(
    model_path: std::path::PathBuf,
    sim_cfg: SimulationConfig,
    tx: async_channel::Sender<SimTrainingMsg>,
    stop: Arc<AtomicBool>,
) {
    let start_time = Instant::now();
    let pop_size = sim_cfg.ga_population as usize;
    let generations = sim_cfg.ga_generations;
    let eval_episodes = sim_cfg.ga_eval_episodes;
    let elitism = sim_cfg.ga_elitism as usize;
    let mutation_rate = sim_cfg.ga_mutation_rate;
    let mutation_scale = sim_cfg.ga_mutation_scale;
    let crossover_rate = sim_cfg.ga_crossover_rate;

    let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
        "Starting GA pre-training: pop={}, gen={}, eval_ep={}, elitism={}, mut_rate={}, mut_scale={}, cross_rate={}",
        pop_size, generations, eval_episodes, elitism, mutation_rate, mutation_scale, crossover_rate,
    )));

    // Initialize population with Xavier-like random weights
    let mut rng = rand::thread_rng();
    let mut population: Vec<Vec<f32>> = (0..pop_size)
        .map(|_| {
            (0..GA_GENOME_SIZE)
                .map(|_| rng.gen_range(-0.5..0.5))
                .collect()
        })
        .collect();

    let mut best_fitness_ever = 0.0_f32;
    let mut best_genome_ever: Vec<f32> = population[0].clone();
    let mut generations_completed = 0_u32;

    for gen in 0..generations {
        if stop.load(Ordering::Relaxed) {
            let _ = tx.send_blocking(SimTrainingMsg::Log("GA stopped by user.".to_string()));
            break;
        }

        let gen_start = Instant::now();

        // Evaluate all genomes in parallel
        let fitnesses: Vec<f32> = population
            .par_iter()
            .map(|genome| evaluate_genome(genome, &sim_cfg, eval_episodes))
            .collect();

        // Sort by fitness descending
        let mut indexed: Vec<(usize, f32)> = fitnesses.iter().enumerate().map(|(i, &f)| (i, f)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let best = indexed[0].1;
        let worst = indexed[indexed.len() - 1].1;
        let mean = fitnesses.iter().sum::<f32>() / pop_size as f32;
        let variance = fitnesses.iter().map(|&f| (f - mean).powi(2)).sum::<f32>() / pop_size as f32;
        let diversity = variance.sqrt();
        let gen_time = gen_start.elapsed().as_secs_f64();
        generations_completed = gen + 1;

        if best > best_fitness_ever {
            best_fitness_ever = best;
            best_genome_ever = population[indexed[0].0].clone();
        }

        // Report via SimTrainingMsg::Episode (repurposed fields per plan)
        let _ = tx.send_blocking(SimTrainingMsg::Episode {
            episode: gen + 1,
            mean_reward: best,
            progress_reached: mean,
            clicks: 0,
            policy_loss: worst,
            entropy: diversity,
        });

        // Console log
        if (gen + 1) % 5 == 0 || gen == 0 {
            let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
                "\x1b[35mGen {:>4}/{}\x1b[0m  best={:.3}  mean={:.3}  worst={:.3}  div={:.3}  time={:.1}s",
                gen + 1, generations, best, mean, worst, diversity, gen_time,
            )));
        }

        // Early stop
        if best >= sim_cfg.target_reward {
            let _ = tx.send_blocking(SimTrainingMsg::Log(format!(
                "\x1b[32mGA early stop: best fitness {:.3} >= target {:.3}\x1b[0m",
                best, sim_cfg.target_reward,
            )));
            // Save best genome before breaking
            let best_genome = &population[indexed[0].0];
            save_genome_to_model(best_genome, &model_path, &sim_cfg);
            let elapsed = start_time.elapsed().as_secs_f64();
            let _ = tx.send_blocking(SimTrainingMsg::Complete {
                success: true,
                episodes_completed: gen + 1,
                final_mean_reward: best,
                training_time_secs: elapsed,
                model_path,
            });
            return;
        }

        // Adaptive mutation: scale mutation up when diversity drops
        // Reference diversity ~0.1 (healthy population). When diversity drops to 0.01,
        // mutation rate/scale are boosted 3x. Clamped to reasonable bounds.
        let diversity_ref = 0.1_f32;
        let adapt_factor = (diversity_ref / (diversity + 1e-6)).sqrt().clamp(1.0, 3.0);
        let eff_mutation_rate = (mutation_rate * adapt_factor).min(0.5);
        let eff_mutation_scale = mutation_scale * adapt_factor;

        // Build next generation
        let mut next_pop: Vec<Vec<f32>> = Vec::with_capacity(pop_size);

        // Elitism: copy top N unchanged
        for &(idx, _) in indexed.iter().take(elitism) {
            next_pop.push(population[idx].clone());
        }

        // Random immigrants: inject fresh random genomes to prevent stagnation
        let num_immigrants = (pop_size as f32 * sim_cfg.ga_immigrant_rate) as usize;
        for _ in 0..num_immigrants {
            if next_pop.len() >= pop_size {
                break;
            }
            next_pop.push(
                (0..GA_GENOME_SIZE)
                    .map(|_| rng.gen_range(-0.5..0.5))
                    .collect(),
            );
        }

        // Fill rest with crossover + adaptive mutation
        while next_pop.len() < pop_size {
            // Tournament selection (pick 3, take best)
            let parent_a = tournament_select(&population, &fitnesses, 3, &mut rng);
            let parent_b = tournament_select(&population, &fitnesses, 3, &mut rng);

            // Uniform crossover
            let mut child: Vec<f32> = Vec::with_capacity(GA_GENOME_SIZE);
            for i in 0..GA_GENOME_SIZE {
                if rng.gen::<f32>() < crossover_rate {
                    child.push(parent_a[i]);
                } else {
                    child.push(parent_b[i]);
                }
            }

            // Adaptive mutation: gaussian noise with boosted rate/scale when diversity is low
            for gene in &mut child {
                if rng.gen::<f32>() < eff_mutation_rate {
                    *gene += rng.gen_range(-eff_mutation_scale..eff_mutation_scale);
                }
            }

            next_pop.push(child);
        }

        population = next_pop;
    }

    // Save best genome found across all generations
    save_genome_to_model(&best_genome_ever, &model_path, &sim_cfg);

    let elapsed = start_time.elapsed().as_secs_f64();
    let final_best = best_fitness_ever;

    let _ = tx.send_blocking(SimTrainingMsg::Complete {
        success: true,
        episodes_completed: generations_completed,
        final_mean_reward: final_best,
        training_time_secs: elapsed,
        model_path,
    });
}

/// Tournament selection: pick `k` random individuals, return the fittest.
fn tournament_select<'a>(
    population: &'a [Vec<f32>],
    fitnesses: &[f32],
    k: usize,
    rng: &mut impl Rng,
) -> &'a Vec<f32> {
    let mut best_idx = rng.gen_range(0..population.len());
    let mut best_fit = fitnesses[best_idx];
    for _ in 1..k {
        let idx = rng.gen_range(0..population.len());
        if fitnesses[idx] > best_fit {
            best_idx = idx;
            best_fit = fitnesses[idx];
        }
    }
    &population[best_idx]
}

/// Save a flat genome into a NeuralBrain VarMap and write to disk.
fn save_genome_to_model(genome: &[f32], model_path: &std::path::Path, _sim_cfg: &SimulationConfig) {
    use candle_core::{DType, Device, Tensor};

    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);

    // Build a fresh NeuralBrain (allocates VarMap with correct variable names/shapes).
    // Use a temp path so it doesn't load existing weights (we're replacing everything).
    let brain_config = BrainConfig {
        active: crate::config::BrainActive::Neural,
        model_path: model_path.to_path_buf(),
    };
    let neural_cfg = crate::config::NeuralConfig::default();
    let training_cfg = TrainingConfig::default();
    let brain = NeuralBrain::new(&brain_config, &neural_cfg, &training_cfg);

    // VarMap.data() returns an ordered map keyed by variable name.
    // We match by name to avoid relying on iteration order.
    let specs: &[(&str, &[usize], usize, usize)] = &[
        ("fc1.weight", &[32, 10], 0, 320),
        ("fc1.bias",   &[32],     320, 352),
        ("fc2.weight", &[16, 32], 352, 864),
        ("fc2.bias",   &[16],     864, 880),
        ("actor.weight", &[1, 16], 880, 896),
        ("actor.bias",   &[1],     896, 897),
    ];

    {
        let data = brain.varmap().data().lock().unwrap();
        for (name, shape, start, end) in specs {
            if let Some(var) = data.get(*name) {
                let slice = &genome[*start..*end];
                let t = Tensor::from_slice(slice, *shape, &device).unwrap();
                let _ = var.set(&t);
            } else {
                tracing::warn!("GA save: variable '{}' not found in VarMap", name);
            }
        }

        // Zero out critic weights (GA doesn't train critic; PPO will fine-tune)
        if let Some(var) = data.get("critic.weight") {
            let _ = var.set(&Tensor::zeros(&[1, 16], DType::F32, &device).unwrap());
        }
        if let Some(var) = data.get("critic.bias") {
            let _ = var.set(&Tensor::zeros(&[1], DType::F32, &device).unwrap());
        }
    }

    brain.force_save();
    tracing::info!("GA: saved best genome to {}", model_path.display());
}
