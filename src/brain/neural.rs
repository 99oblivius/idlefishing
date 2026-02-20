//! Neural brain: MLP with multi-timescale EMA features and online RL.

use std::sync::mpsc;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap};

use crate::brain::{Action, Brain, BrainDebugInfo, LayerActivations, SkillCheckInput};
use crate::config::{NeuralConfig, TrainingConfig};

/// Number of raw state features from SkillCheckInput.
const RAW_FEATURES: usize = 9;
/// Total input: current + 3 EMA timescales.
const INPUT_DIM: usize = RAW_FEATURES * 4; // 36

/// Frame-rate-independent EMA with configurable time constant.
struct Ema {
    tau: f32,
    values: [f32; RAW_FEATURES],
    initialized: bool,
}

impl Ema {
    fn new(tau: f32) -> Self {
        Self {
            tau,
            values: [0.0; RAW_FEATURES],
            initialized: false,
        }
    }

    /// Update with a new observation. `dt` is seconds since last update.
    fn update(&mut self, current: &[f32; RAW_FEATURES], dt: f32) {
        if !self.initialized {
            self.values = *current;
            self.initialized = true;
            return;
        }
        let alpha = 1.0 - (-dt / self.tau).exp();
        for i in 0..RAW_FEATURES {
            self.values[i] += alpha * (current[i] - self.values[i]);
        }
    }

    fn reset(&mut self) {
        self.initialized = false;
        self.values = [0.0; RAW_FEATURES];
    }
}

/// MLP: 36 → hidden1 (ReLU) → hidden2 (ReLU) → 1 (Sigmoid)
struct Mlp {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl Mlp {
    fn new(hidden1: usize, hidden2: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let fc1 = linear(INPUT_DIM, hidden1, vb.pp("fc1"))?;
        let fc2 = linear(hidden1, hidden2, vb.pp("fc2"))?;
        let fc3 = linear(hidden2, 1, vb.pp("fc3"))?;
        Ok(Self { fc1, fc2, fc3 })
    }

    /// Rebuild Linear layers from the VarMap so they use the latest weights
    /// after SGD updates (candle Linear holds a Tensor snapshot, not a live Var).
    fn sync_from_varmap(&mut self, varmap: &VarMap, device: &Device) {
        let vb = VarBuilder::from_varmap(varmap, DType::F32, device);
        if let Ok(fc1) = linear(INPUT_DIM, self.fc1.weight().dims()[0], vb.pp("fc1")) {
            self.fc1 = fc1;
        }
        if let Ok(fc2) = linear(self.fc1.weight().dims()[0], self.fc2.weight().dims()[0], vb.pp("fc2")) {
            self.fc2 = fc2;
        }
        if let Ok(fc3) = linear(self.fc2.weight().dims()[0], self.fc3.weight().dims()[0], vb.pp("fc3")) {
            self.fc3 = fc3;
        }
    }

    /// Forward pass → probability of pressing (sigmoid output).
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x = self.fc1.forward(x)?.relu()?;
        let x = self.fc2.forward(&x)?.relu()?;
        let x = self.fc3.forward(&x)?;
        // Sigmoid: 1 / (1 + exp(-x))
        let neg_x = x.neg()?;
        let exp_neg = neg_x.exp()?;
        let one = Tensor::ones_like(&exp_neg)?;
        let denom = (&one + &exp_neg)?;
        one.div(&denom)
    }

    /// Forward pass that also returns per-layer activations (post-activation).
    fn forward_with_activations(&self, x: &Tensor) -> candle_core::Result<(Tensor, Vec<Vec<f32>>)> {
        let h1 = self.fc1.forward(x)?.relu()?;
        let h1_vals: Vec<f32> = h1.flatten_all()?.to_vec1()?;

        let h2 = self.fc2.forward(&h1)?.relu()?;
        let h2_vals: Vec<f32> = h2.flatten_all()?.to_vec1()?;

        let out = self.fc3.forward(&h2)?;
        let neg_x = out.neg()?;
        let exp_neg = neg_x.exp()?;
        let one = Tensor::ones_like(&exp_neg)?;
        let denom = (&one + &exp_neg)?;
        let prob = one.div(&denom)?;
        let prob_vals: Vec<f32> = prob.flatten_all()?.to_vec1()?;

        Ok((prob, vec![h1_vals, h2_vals, prob_vals]))
    }
}

/// A single experience for the replay buffer.
struct Experience {
    features: Vec<f32>,
    action: f32,
    reward: f32,
    weight: f32,
}

/// Ring buffer for online RL experiences.
struct ReplayBuffer {
    buffer: Vec<Experience>,
    capacity: usize,
    write_pos: usize,
    len: usize,
}

impl ReplayBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(capacity.min(1024)),
            capacity,
            write_pos: 0,
            len: 0,
        }
    }

    fn push(&mut self, exp: Experience) {
        if self.buffer.len() < self.capacity {
            self.buffer.push(exp);
        } else {
            self.buffer[self.write_pos] = exp;
        }
        self.write_pos = (self.write_pos + 1) % self.capacity;
        self.len = (self.len + 1).min(self.capacity);
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Sample a mini-batch (sequential window from recent experiences).
    fn recent_batch(&self, batch_size: usize) -> &[Experience] {
        let n = batch_size.min(self.len);
        let start = if self.len < self.capacity {
            self.len.saturating_sub(n)
        } else {
            (self.write_pos + self.capacity - n) % self.capacity
        };
        // For simplicity, take contiguous slice (wrapping not needed if buffer < capacity)
        if start + n <= self.buffer.len() {
            &self.buffer[start..start + n]
        } else {
            // Wrap case: just take the last n entries
            &self.buffer[self.buffer.len().saturating_sub(n)..]
        }
    }
}

/// Maximum distance (in normalized [0,1] space) at which punishment saturates.
/// 50 rows out of 256 total.
const MAX_PUNISHMENT_DIST: f32 = 50.0 / 256.0;

/// Neural brain with online RL.
pub struct NeuralBrain {
    device: Device,
    varmap: VarMap,
    mlp: Mlp,
    ema_fast: Ema,
    ema_medium: Ema,
    ema_slow: Ema,
    last_update: Instant,
    replay: ReplayBuffer,
    frame_counter: u32,
    train_interval: u32,
    batch_size: usize,
    learning_rate: f64,
    human_override_weight: f32,
    human_override_rx: Option<mpsc::Receiver<bool>>,
    /// Persistent human press state (true = human is holding the button).
    human_pressing: bool,
    /// Shadow mode: human has intervened this round, brain trains but doesn't
    /// send actions to the game.
    shadow_active: bool,
    model_path: String,
    save_interval_secs: u32,
    last_save: Instant,
    training_steps: u64,
    last_loss: f32,
    last_prob: f32,
    last_reward: f32,
    /// Per-layer activations from the most recent forward pass.
    last_activations: Vec<Vec<f32>>,
    in_skill_check: bool,
}

impl NeuralBrain {
    pub fn new(
        brain_config: &crate::config::BrainConfig,
        neural_config: &NeuralConfig,
        training_config: &TrainingConfig,
    ) -> Self {
        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        tracing::info!("NeuralBrain device: {:?}", device);

        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let mlp = Mlp::new(neural_config.hidden1, neural_config.hidden2, vb)
            .expect("Failed to create MLP");

        // Try to load existing weights
        let model_path = brain_config.model_path.clone();
        if std::path::Path::new(&model_path).exists() {
            match varmap.load(&model_path) {
                Ok(()) => tracing::info!("Loaded brain weights from {}", model_path),
                Err(e) => tracing::warn!("Failed to load brain weights: {:#}", e),
            }
        } else {
            tracing::info!("No existing brain weights at {}, starting fresh", model_path);
        }

        Self {
            device,
            varmap,
            mlp,
            ema_fast: Ema::new(neural_config.ema_fast_tau),
            ema_medium: Ema::new(neural_config.ema_medium_tau),
            ema_slow: Ema::new(neural_config.ema_slow_tau),
            last_update: Instant::now(),
            replay: ReplayBuffer::new(training_config.replay_buffer_capacity),
            frame_counter: 0,
            train_interval: neural_config.train_interval,
            batch_size: training_config.batch_size,
            learning_rate: training_config.learning_rate as f64,
            human_override_weight: training_config.human_override_weight,
            human_override_rx: None,
            human_pressing: false,
            shadow_active: false,
            model_path,
            save_interval_secs: neural_config.save_interval_secs,
            last_save: Instant::now(),
            training_steps: 0,
            last_loss: 0.0,
            last_prob: 0.5,
            last_reward: 0.0,
            last_activations: Vec::new(),
            in_skill_check: false,
        }
    }

    /// Attach a human override receiver (BTN_LEFT presses from evdev).
    pub fn set_human_override_rx(&mut self, rx: mpsc::Receiver<bool>) {
        self.human_override_rx = Some(rx);
    }

    /// Get training stats for display.
    pub fn training_steps(&self) -> u64 {
        self.training_steps
    }

    pub fn last_loss(&self) -> f32 {
        self.last_loss
    }

    /// Build the 36-element feature vector from current + 3 EMAs.
    fn build_features(&self, current: &[f32; RAW_FEATURES]) -> Vec<f32> {
        let mut features = Vec::with_capacity(INPUT_DIM);
        features.extend_from_slice(current);
        features.extend_from_slice(&self.ema_fast.values);
        features.extend_from_slice(&self.ema_medium.values);
        features.extend_from_slice(&self.ema_slow.values);
        features
    }

    /// Run forward pass, return probability and action, and store activations.
    fn forward_pass(&mut self, features: &[f32]) -> (f32, Action) {
        let tensor = match Tensor::from_slice(features, &[1, INPUT_DIM], &self.device) {
            Ok(t) => t,
            Err(_) => return (0.5, Action::Release),
        };
        match self.mlp.forward_with_activations(&tensor) {
            Ok((p, acts)) => {
                let vals: Vec<f32> = p.flatten_all().and_then(|t| t.to_vec1()).unwrap_or_default();
                let prob = vals.first().copied().unwrap_or(0.5);
                // Store: input features + hidden/output activations
                self.last_activations = vec![features.to_vec()];
                self.last_activations.extend(acts);
                let action = if prob > 0.5 { Action::Press } else { Action::Release };
                (prob, action)
            }
            Err(_) => (0.5, Action::Release),
        }
    }

    /// Online RL training step.
    fn train_step(&mut self) {
        if self.replay.len() < self.batch_size.min(8) {
            return;
        }

        let batch = self.replay.recent_batch(self.batch_size);
        let n = batch.len();
        if n == 0 {
            return;
        }

        // Build tensors
        let mut feat_data = Vec::with_capacity(n * INPUT_DIM);
        let mut target_data = Vec::with_capacity(n);
        let mut weight_data = Vec::with_capacity(n);

        for exp in batch {
            feat_data.extend_from_slice(&exp.features);
            // Reward-weighted BCE target:
            // reward > 0 → target = action_taken (reinforce)
            // reward < 0 → target = 1 - action_taken (penalize)
            let target = if exp.reward >= 0.0 {
                exp.action
            } else {
                1.0 - exp.action
            };
            target_data.push(target);
            weight_data.push(exp.weight * exp.reward.abs().sqrt());
        }

        let feat_tensor = match Tensor::from_slice(&feat_data, &[n, INPUT_DIM], &self.device) {
            Ok(t) => t,
            Err(_) => return,
        };
        let target_tensor = match Tensor::from_slice(&target_data, &[n, 1], &self.device) {
            Ok(t) => t,
            Err(_) => return,
        };
        let weight_tensor = match Tensor::from_slice(&weight_data, &[n, 1], &self.device) {
            Ok(t) => t,
            Err(_) => return,
        };

        // Forward pass
        let pred = match self.mlp.forward(&feat_tensor) {
            Ok(p) => p,
            Err(_) => return,
        };

        // BCE loss: -[t * log(p) + (1-t) * log(1-p)]
        // All tensors must have identical shape [n, 1] — candle doesn't auto-broadcast.
        let loss = (|| -> candle_core::Result<Tensor> {
            let one = Tensor::ones(pred.shape(), DType::F32, &self.device)?;
            let eps_full = (&one * 1e-7_f64)?;
            let one_minus_eps = (&one - &eps_full)?;
            let pred_clamped = pred.clamp(&eps_full, &one_minus_eps)?;
            let log_pred = pred_clamped.log()?;
            let one_minus_pred = (&one - &pred_clamped)?;
            let log_one_minus_pred = one_minus_pred.log()?;
            let one_minus_target = (&one - &target_tensor)?;
            let term1 = (&target_tensor * &log_pred)?;
            let term2 = (&one_minus_target * &log_one_minus_pred)?;
            let bce = (term1 + term2)?;
            let weighted = (&bce * &weight_tensor)?;
            weighted.neg()?.mean_all()
        })();

        let loss = match loss {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!("Training loss computation failed: {:#}", e);
                return;
            }
        };

        // Record loss
        if let Ok(loss_val) = loss.to_scalar::<f32>() {
            self.last_loss = loss_val;
        }

        // Backward + SGD step
        if let Err(e) = self.sgd_step(&loss) {
            tracing::warn!("SGD step failed: {:#}", e);
            return;
        }

        self.training_steps += 1;

        // Auto-save
        if self.last_save.elapsed().as_secs() >= self.save_interval_secs as u64 {
            self.save_weights();
            self.last_save = Instant::now();
        }
    }

    /// Manual SGD step using candle's backward pass.
    fn sgd_step(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        let lr = self.learning_rate;
        for var in self.varmap.all_vars().iter() {
            if let Some(grad) = grads.get(var.as_tensor()) {
                let delta = (grad * lr)?.neg()?;
                let updated = (var.as_tensor() + &delta)?;
                var.set(&updated)?;
            }
        }
        Ok(())
    }

    /// Save weights to disk.
    fn save_weights(&self) {
        // Ensure parent directory exists
        if let Some(parent) = std::path::Path::new(&self.model_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match self.varmap.save(&self.model_path) {
            Ok(()) => tracing::debug!("Saved brain weights to {}", self.model_path),
            Err(e) => tracing::warn!("Failed to save brain weights: {:#}", e),
        }
    }

    /// Reset EMAs (call when entering a new skill check).
    pub fn reset_episode(&mut self) {
        self.ema_fast.reset();
        self.ema_medium.reset();
        self.ema_slow.reset();
        self.frame_counter = 0;
        self.in_skill_check = false;
        self.shadow_active = false;
    }

    /// Compute reward based on fish position relative to player bar.
    ///
    /// - Fish inside bar (between bar_bottom and bar_top): +1.0
    /// - Fish outside bar: negative, proportional to distance from nearest
    ///   edge, saturating at -1.0 when distance >= 50/256 rows.
    fn compute_reward(state: &SkillCheckInput) -> f32 {
        let fish = state.dot_position;
        let bar_lo = state.bar_bottom;
        let bar_hi = state.bar_top;

        if fish >= bar_lo && fish <= bar_hi {
            // Fish is inside the player bar
            1.0
        } else {
            // Distance to nearest edge
            let dist = if fish < bar_lo {
                bar_lo - fish
            } else {
                fish - bar_hi
            };
            // Normalize: 0 at edge, 1.0 at MAX_PUNISHMENT_DIST
            let severity = (dist / MAX_PUNISHMENT_DIST).min(1.0);
            -severity
        }
    }
}

impl Brain for NeuralBrain {
    fn decide(&mut self, state: &SkillCheckInput) -> Action {
        let now = Instant::now();
        let dt = now.duration_since(self.last_update).as_secs_f32();
        self.last_update = now;

        if !self.in_skill_check {
            self.in_skill_check = true;
            self.ema_fast.reset();
            self.ema_medium.reset();
            self.ema_slow.reset();
        }

        // Update EMAs
        let current = state.to_array();
        self.ema_fast.update(&current, dt);
        self.ema_medium.update(&current, dt);
        self.ema_slow.update(&current, dt);

        // Build features
        let features = self.build_features(&current);

        // Check for human override — update persistent press state
        if let Some(ref rx) = self.human_override_rx {
            while let Ok(pressed) = rx.try_recv() {
                self.human_pressing = pressed;
                // First human press activates shadow mode for the rest of the round
                if pressed && !self.shadow_active {
                    self.shadow_active = true;
                    tracing::info!("Shadow mode activated — human took over this round");
                }
            }
        }

        // Forward pass — always run so we can train
        let (prob, brain_action) = self.forward_pass(&features);
        self.last_prob = prob;

        // Distance-based reward: fish inside bar = +1, outside = -proportional
        let reward = Self::compute_reward(state);
        self.last_reward = reward;

        if self.shadow_active {
            // Shadow mode: train against human's action (behavioral cloning)
            let human_action = if self.human_pressing { 1.0 } else { 0.0 };
            self.replay.push(Experience {
                features,
                action: human_action,
                reward,
                weight: self.human_override_weight,
            });
        } else {
            // Normal mode: train on our own action
            let action_f32 = if brain_action == Action::Press { 1.0 } else { 0.0 };
            self.replay.push(Experience {
                features,
                action: action_f32,
                reward,
                weight: 1.0,
            });
        }

        // Train periodically
        self.frame_counter += 1;
        if self.frame_counter >= self.train_interval {
            self.frame_counter = 0;
            self.train_step();
            // Sync MLP layers with updated VarMap weights
            self.mlp.sync_from_varmap(&self.varmap, &self.device);
        }

        // Return brain's action (runtime decides whether to send it to game)
        brain_action
    }

    fn name(&self) -> &str {
        if self.shadow_active { "neural (shadow)" } else { "neural" }
    }

    fn is_shadow(&self) -> bool {
        self.shadow_active
    }

    fn debug_info(&self) -> Option<BrainDebugInfo> {
        let labels = ["input(36)", "hidden1(48)", "hidden2(24)", "output(1)"];
        let activations: Vec<LayerActivations> = self.last_activations
            .iter()
            .zip(labels.iter())
            .map(|(vals, &label)| LayerActivations {
                label: label.to_string(),
                values: vals.clone(),
            })
            .collect();

        Some(BrainDebugInfo {
            prob: self.last_prob,
            reward: self.last_reward,
            shadow: self.shadow_active,
            training_steps: self.training_steps,
            last_loss: self.last_loss,
            weights: Vec::new(),
            activations,
        })
    }

    fn end_round(&mut self) {
        if self.shadow_active {
            tracing::info!("Shadow mode ended — round over");
        }
        self.in_skill_check = false;
        self.shadow_active = false;
        self.human_pressing = false;
    }
}
