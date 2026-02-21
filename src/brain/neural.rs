//! Neural brain: shared-trunk actor-critic with PPO training + DAgger human integration.
//!
//! Inputs:  gap (fish−bar), dot_position, bar_position, bar_velocity, dot_velocity
//! Actor:   P(press) via sigmoid — stochastic Bernoulli sampling for exploration.
//! Critic:  V(s) — state value estimate for advantage computation.
//! Training: PPO with clipped surrogate objective, GAE advantages, optional DAgger BC loss.

use std::sync::mpsc;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap};
use rand::Rng;

use crate::brain::{Action, Brain, BrainDebugInfo, LayerActivations, SkillCheckInput};
use crate::config::{NeuralConfig, TrainingConfig};

/// Number of derived input features.
const INPUT_DIM: usize = 5;

// ---------------------------------------------------------------------------
// ActorCritic: shared trunk with separate actor + critic heads
// ---------------------------------------------------------------------------

struct ActorCritic {
    fc1: Linear,
    fc2: Linear,
    actor_head: Linear,
    critic_head: Linear,
}

impl ActorCritic {
    fn new(hidden1: usize, hidden2: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let fc1 = linear(INPUT_DIM, hidden1, vb.pp("fc1"))?;
        let fc2 = linear(hidden1, hidden2, vb.pp("fc2"))?;
        let actor_head = linear(hidden2, 1, vb.pp("actor"))?;
        let critic_head = linear(hidden2, 1, vb.pp("critic"))?;
        Ok(Self { fc1, fc2, actor_head, critic_head })
    }

    /// Rebuild Linear layers from VarMap after SGD updates.
    fn sync_from_varmap(&mut self, varmap: &VarMap, device: &Device) {
        let vb = VarBuilder::from_varmap(varmap, DType::F32, device);
        let h1 = self.fc1.weight().dims()[0];
        let h2 = self.fc2.weight().dims()[0];
        if let Ok(fc1) = linear(INPUT_DIM, h1, vb.pp("fc1")) {
            self.fc1 = fc1;
        }
        if let Ok(fc2) = linear(h1, h2, vb.pp("fc2")) {
            self.fc2 = fc2;
        }
        if let Ok(a) = linear(h2, 1, vb.pp("actor")) {
            self.actor_head = a;
        }
        if let Ok(c) = linear(h2, 1, vb.pp("critic")) {
            self.critic_head = c;
        }
    }

    /// Forward pass returning (action_prob, state_value).
    fn forward(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let x = self.fc1.forward(x)?.relu()?;
        let x = self.fc2.forward(&x)?.relu()?;
        let logit = self.actor_head.forward(&x)?;
        let prob = sigmoid(&logit)?;
        let value = self.critic_head.forward(&x)?;
        Ok((prob, value))
    }

    /// Forward pass with per-layer activations for debug overlay.
    fn forward_with_activations(&self, x: &Tensor) -> candle_core::Result<(f32, f32, Vec<Vec<f32>>)> {
        let h1 = self.fc1.forward(x)?.relu()?;
        let h1_vals: Vec<f32> = h1.flatten_all()?.to_vec1()?;

        let h2 = self.fc2.forward(&h1)?.relu()?;
        let h2_vals: Vec<f32> = h2.flatten_all()?.to_vec1()?;

        let logit = self.actor_head.forward(&h2)?;
        let prob = sigmoid(&logit)?;
        let prob_val: f32 = prob.flatten_all()?.to_vec1::<f32>()?[0];

        let value = self.critic_head.forward(&h2)?;
        let value_val: f32 = value.flatten_all()?.to_vec1::<f32>()?[0];

        // Output layer shows only actor probability (critic is internal)
        Ok((prob_val, value_val, vec![h1_vals, h2_vals, vec![prob_val]]))
    }
}

/// Sigmoid: 1 / (1 + exp(-x))
fn sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    let neg_x = x.neg()?;
    let exp_neg = neg_x.exp()?;
    let one = Tensor::ones_like(&exp_neg)?;
    let denom = (&one + &exp_neg)?;
    one.div(&denom)
}

// ---------------------------------------------------------------------------
// Trajectory buffer for PPO
// ---------------------------------------------------------------------------

struct Transition {
    features: Vec<f32>,
    action: bool,
    log_prob: f32,
    value: f32,
    reward: f32,
    advantage: f32,
    returns: f32,
    is_human_demo: bool,
    human_action: Option<bool>,
}

struct TrajectoryBuffer {
    transitions: Vec<Transition>,
}

impl TrajectoryBuffer {
    fn new() -> Self {
        Self { transitions: Vec::with_capacity(1024) }
    }

    fn push(&mut self, t: Transition) {
        self.transitions.push(t);
    }

    fn len(&self) -> usize {
        self.transitions.len()
    }

    fn clear(&mut self) {
        self.transitions.clear();
    }

    /// Compute GAE advantages and discounted returns in-place.
    fn compute_gae(&mut self, gamma: f32, gae_lambda: f32, last_value: f32) {
        let n = self.transitions.len();
        if n == 0 {
            return;
        }

        let mut gae = 0.0_f32;
        for i in (0..n).rev() {
            let next_value = if i + 1 < n {
                self.transitions[i + 1].value
            } else {
                last_value
            };
            let delta = self.transitions[i].reward + gamma * next_value - self.transitions[i].value;
            gae = delta + gamma * gae_lambda * gae;
            self.transitions[i].advantage = gae;
            self.transitions[i].returns = gae + self.transitions[i].value;
        }
    }
}

// ---------------------------------------------------------------------------
// NeuralBrain
// ---------------------------------------------------------------------------

pub struct NeuralBrain {
    device: Device,
    varmap: VarMap,
    net: ActorCritic,
    trajectory: TrajectoryBuffer,
    learning_rate: f64,
    human_override_rx: Option<mpsc::Receiver<bool>>,
    human_pressing: bool,
    shadow_active: bool,
    model_path: String,
    save_interval_secs: u32,
    last_save: Instant,
    training_steps: u64,
    last_loss: f32,
    last_prob: f32,
    last_value: f32,
    last_reward: f32,
    last_activations: Vec<Vec<f32>>,
    in_skill_check: bool,
    prev_progress: f32,
    // PPO hyperparameters
    gamma: f32,
    gae_lambda: f32,
    clip_epsilon: f32,
    ppo_epochs: u32,
    value_loss_coeff: f32,
    entropy_coeff: f32,
    progress_reward_weight: f32,
    human_override_weight: f32,
}

impl NeuralBrain {
    pub fn new(
        brain_config: &crate::config::BrainConfig,
        neural_config: &NeuralConfig,
        training_config: &TrainingConfig,
    ) -> Self {
        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        tracing::info!("NeuralBrain PPO: {:?}, {}→{}→{}→(actor 1 + critic 1), lr={}",
            device, INPUT_DIM, neural_config.hidden1, neural_config.hidden2,
            training_config.learning_rate);

        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let net = ActorCritic::new(neural_config.hidden1, neural_config.hidden2, vb)
            .expect("Failed to create ActorCritic");

        // Try to load existing weights
        let model_path = brain_config.model_path.clone();
        if std::path::Path::new(&model_path).exists() {
            match varmap.load(&model_path) {
                Ok(()) => tracing::info!("Loaded weights: {}", model_path),
                Err(e) => tracing::warn!("Weights load failed (arch change?): {:#}", e),
            }
        } else {
            tracing::info!("Fresh start, no weights at {}", model_path);
        }

        Self {
            device,
            varmap,
            net,
            trajectory: TrajectoryBuffer::new(),
            learning_rate: training_config.learning_rate as f64,
            human_override_rx: None,
            human_pressing: false,
            shadow_active: false,
            model_path,
            save_interval_secs: neural_config.save_interval_secs,
            last_save: Instant::now(),
            training_steps: 0,
            last_loss: 0.0,
            last_prob: 0.5,
            last_value: 0.0,
            last_reward: 0.0,
            last_activations: Vec::new(),
            in_skill_check: false,
            prev_progress: 0.0,
            gamma: neural_config.gamma,
            gae_lambda: neural_config.gae_lambda,
            clip_epsilon: neural_config.clip_epsilon,
            ppo_epochs: neural_config.ppo_epochs,
            value_loss_coeff: neural_config.value_loss_coeff,
            entropy_coeff: neural_config.entropy_coeff,
            progress_reward_weight: neural_config.progress_reward_weight,
            human_override_weight: training_config.human_override_weight,
        }
    }

    /// Attach a human override receiver (BTN_LEFT presses from evdev).
    pub fn set_human_override_rx(&mut self, rx: mpsc::Receiver<bool>) {
        self.human_override_rx = Some(rx);
    }

    /// Build the 5-element feature vector from the skill check state.
    fn build_features(state: &SkillCheckInput) -> Vec<f32> {
        let gap = state.dot_position - state.bar_position;
        vec![
            gap,
            state.dot_position,
            state.bar_position,
            state.bar_velocity,
            state.dot_velocity,
        ]
    }

    /// Compute reward for the current state.
    fn compute_reward(&self, state: &SkillCheckInput) -> f32 {
        let position_reward = if state.dot_position >= state.bar_bottom
            && state.dot_position <= state.bar_top
        {
            1.0
        } else {
            let dist_to_bottom = (state.dot_position - state.bar_bottom).abs();
            let dist_to_top = (state.dot_position - state.bar_top).abs();
            -dist_to_bottom.min(dist_to_top)
        };

        let progress_reward = (state.progress - self.prev_progress) * self.progress_reward_weight;
        position_reward + progress_reward
    }

    /// PPO update over collected trajectory.
    fn ppo_update(&mut self) {
        let n = self.trajectory.len();
        if n < 2 {
            return;
        }

        // Build tensors from trajectory
        let mut feat_data = Vec::with_capacity(n * INPUT_DIM);
        let mut old_log_probs = Vec::with_capacity(n);
        let mut actions = Vec::with_capacity(n);
        let mut advantages = Vec::with_capacity(n);
        let mut returns = Vec::with_capacity(n);
        let mut human_demo_mask = Vec::with_capacity(n);
        let mut human_targets = Vec::with_capacity(n);

        for t in &self.trajectory.transitions {
            feat_data.extend_from_slice(&t.features);
            old_log_probs.push(t.log_prob);
            actions.push(if t.action { 1.0_f32 } else { 0.0 });
            advantages.push(t.advantage);
            returns.push(t.returns);
            human_demo_mask.push(if t.is_human_demo { 1.0_f32 } else { 0.0 });
            human_targets.push(match t.human_action {
                Some(true) => 1.0_f32,
                Some(false) => 0.0,
                None => 0.0,
            });
        }

        // Normalize advantages
        let adv_mean: f32 = advantages.iter().sum::<f32>() / n as f32;
        let adv_var: f32 = advantages.iter().map(|a| (a - adv_mean).powi(2)).sum::<f32>() / n as f32;
        let adv_std = (adv_var + 1e-8).sqrt();
        for a in &mut advantages {
            *a = (*a - adv_mean) / adv_std;
        }

        let has_human_demos = human_demo_mask.iter().any(|&m| m > 0.0);

        for _epoch in 0..self.ppo_epochs {
            let loss = (|| -> candle_core::Result<Tensor> {
                let feat_t = Tensor::from_slice(&feat_data, &[n, INPUT_DIM], &self.device)?;
                let old_lp_t = Tensor::from_slice(&old_log_probs, &[n, 1], &self.device)?;
                let action_t = Tensor::from_slice(&actions, &[n, 1], &self.device)?;
                let adv_t = Tensor::from_slice(&advantages, &[n, 1], &self.device)?;
                let ret_t = Tensor::from_slice(&returns, &[n, 1], &self.device)?;

                let (prob, value) = self.net.forward(&feat_t)?;

                // Clamp prob to avoid log(0)
                let one = Tensor::ones(prob.shape(), DType::F32, &self.device)?;
                let eps = (&one * 1e-7_f64)?;
                let one_minus_eps = (&one - &eps)?;
                let prob_c = prob.clamp(&eps, &one_minus_eps)?;

                // log π(a|s) = a * log(p) + (1-a) * log(1-p)
                let log_p = prob_c.log()?;
                let log_1mp = (&one - &prob_c)?.log()?;
                let one_minus_a = (&one - &action_t)?;
                let new_log_prob = (&action_t * &log_p)?.add(&(&one_minus_a * &log_1mp)?)?;

                // Ratio = exp(new_log_prob - old_log_prob)
                let ratio = (&new_log_prob - &old_lp_t)?.exp()?;

                // Clipped surrogate
                let clip_lo = (&one * (1.0 - self.clip_epsilon) as f64)?;
                let clip_hi = (&one * (1.0 + self.clip_epsilon) as f64)?;
                let clipped_ratio = ratio.clamp(&clip_lo, &clip_hi)?;
                let surr1 = (&ratio * &adv_t)?;
                let surr2 = (&clipped_ratio * &adv_t)?;
                let policy_loss = surr1.minimum(&surr2)?.mean_all()?.neg()?;

                // Value loss
                let value_diff = (&value - &ret_t)?;
                let value_loss = (&value_diff * &value_diff)?.mean_all()?;

                // Entropy bonus: -[p*log(p) + (1-p)*log(1-p)]
                let ent = (&prob_c * &log_p)?.add(&((&one - &prob_c)? * &log_1mp)?)?.neg()?.mean_all()?;

                // Combined loss = policy + value_coeff * value_loss - entropy_coeff * entropy
                let loss = (&policy_loss
                    + &(&value_loss * self.value_loss_coeff as f64)?)?
                    .sub(&(&ent * self.entropy_coeff as f64)?)?;

                // DAgger behavioral cloning loss
                if has_human_demos {
                    let mask_t = Tensor::from_slice(&human_demo_mask, &[n, 1], &self.device)?;
                    let target_t = Tensor::from_slice(&human_targets, &[n, 1], &self.device)?;

                    // BCE for human demonstrations, masked
                    let bc_term1 = (&target_t * &log_p)?;
                    let one_minus_ht = (&one - &target_t)?;
                    let bc_term2 = (&one_minus_ht * &log_1mp)?;
                    let bc_per_sample = (&bc_term1 + &bc_term2)?.neg()?;
                    let bc_masked = (&bc_per_sample * &mask_t)?;
                    let mask_sum = mask_t.sum_all()?;
                    let bc_loss = bc_masked.sum_all()?.div(&(&mask_sum + 1e-8)?)?;

                    let total = (&loss + &(&bc_loss * self.human_override_weight as f64)?)?;
                    Ok(total)
                } else {
                    Ok(loss)
                }
            })();

            let loss = match loss {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!("PPO loss computation failed: {:#}", e);
                    return;
                }
            };

            if let Ok(loss_val) = loss.to_scalar::<f32>() {
                self.last_loss = loss_val;
            }

            if let Err(e) = self.sgd_step(&loss) {
                tracing::warn!("SGD step failed: {:#}", e);
                return;
            }

            self.net.sync_from_varmap(&self.varmap, &self.device);
            self.training_steps += 1;
        }
    }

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

    fn save_weights(&self) {
        if let Some(parent) = std::path::Path::new(&self.model_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match self.varmap.save(&self.model_path) {
            Ok(()) => tracing::debug!("Saved brain weights to {}", self.model_path),
            Err(e) => tracing::warn!("Failed to save brain weights: {:#}", e),
        }
    }
}

impl Brain for NeuralBrain {
    fn decide(&mut self, state: &SkillCheckInput) -> Action {
        if !self.in_skill_check {
            self.in_skill_check = true;
            self.prev_progress = state.progress;
        }

        let features = Self::build_features(state);

        // Check for human override — latches ON for the rest of the round
        // once the human clicks. Brain stops sending actions so it doesn't
        // interfere with manual inputs. Resets in end_round().
        if let Some(ref rx) = self.human_override_rx {
            while let Ok(pressed) = rx.try_recv() {
                self.human_pressing = pressed;
                if pressed && !self.shadow_active {
                    self.shadow_active = true;
                    tracing::info!("Shadow mode activated (latched for round)");
                }
            }
        }

        // Forward pass with activations
        let tensor = match Tensor::from_slice(&features, &[1, INPUT_DIM], &self.device) {
            Ok(t) => t,
            Err(_) => return Action::Release,
        };

        let (prob, value, acts) = match self.net.forward_with_activations(&tensor) {
            Ok(r) => r,
            Err(_) => return Action::Release,
        };

        self.last_prob = prob;
        self.last_value = value;
        self.last_activations = vec![features.clone()];
        self.last_activations.extend(acts);

        // Compute reward for PREVIOUS transition
        let reward = self.compute_reward(state);
        self.last_reward = reward;
        if let Some(prev) = self.trajectory.transitions.last_mut() {
            prev.reward = reward;
        }

        // Stochastic action selection from Bernoulli(prob)
        let action_bool = rand::thread_rng().gen::<f32>() < prob;
        let action = if action_bool { Action::Press } else { Action::Release };

        // Compute log probability
        let p_clamped = prob.clamp(1e-7, 1.0 - 1e-7);
        let log_prob = if action_bool {
            p_clamped.ln()
        } else {
            (1.0 - p_clamped).ln()
        };

        // Push transition (reward will be filled by next frame or end_round)
        let is_human_demo = self.shadow_active;
        let human_action = if self.shadow_active {
            Some(self.human_pressing)
        } else {
            None
        };

        self.trajectory.push(Transition {
            features,
            action: action_bool,
            log_prob,
            value,
            reward: 0.0, // filled next frame
            advantage: 0.0,
            returns: 0.0,
            is_human_demo,
            human_action,
        });

        self.prev_progress = state.progress;
        action
    }

    fn name(&self) -> &str {
        if self.shadow_active { "neural-ppo (shadow)" } else { "neural-ppo" }
    }

    fn is_shadow(&self) -> bool {
        self.shadow_active
    }

    fn debug_info(&self) -> Option<BrainDebugInfo> {
        let activations: Vec<LayerActivations> = self.last_activations
            .iter()
            .map(|vals| LayerActivations {
                values: vals.clone(),
            })
            .collect();

        Some(BrainDebugInfo {
            prob: self.last_prob,
            reward: self.last_reward,
            shadow: self.shadow_active,
            training_steps: self.training_steps,
            last_loss: self.last_loss,
            activations,
        })
    }

    fn end_round(&mut self) {
        // Fill final transition reward with 0 (terminal)
        // Terminal transition reward already filled by decide().

        if self.trajectory.len() >= 2 {
            // Compute GAE with last_value = 0 (terminal state)
            self.trajectory.compute_gae(self.gamma, self.gae_lambda, 0.0);

            // Run PPO update
            self.ppo_update();

            tracing::info!(
                "PPO update: {} transitions, {} steps total, loss={:.4}",
                self.trajectory.len(),
                self.training_steps,
                self.last_loss,
            );
        }

        // Clear trajectory for next episode
        self.trajectory.clear();

        // Save weights if interval elapsed
        if self.last_save.elapsed().as_secs() >= self.save_interval_secs as u64 {
            self.save_weights();
            self.last_save = Instant::now();
        }

        if self.shadow_active {
            tracing::info!("Shadow mode ended");
        }
        self.in_skill_check = false;
        self.shadow_active = false;
        self.human_pressing = false;
        self.prev_progress = 0.0;
    }
}
