//! Candle-based CNN for bar profiler analysis.
//!
//! Input: `(B, 3, 256, 20)` RGB profile images (normalized to [0,1]).
//! Output: 3 scalars `[bar_top, bar_bottom, fish]` in [0,1].
//!
//! Architecture (~82K params, split heads):
//! ```text
//! Shared backbone:
//!   Conv1:  conv2d(3, 16, 3, stride=2, pad=1)   -> (B, 16, 128, 10) ReLU
//!   Conv2:  conv2d(16, 32, 3, stride=2, pad=1)  -> (B, 32, 64, 5)   ReLU
//!   Conv3:  conv2d(32, 64, 3, stride=2, pad=1)  -> (B, 64, 32, 3)   ReLU
//!   GAP over W only (preserve H for position)   -> (B, 64, 32)
//!   Conv4:  conv1d(64, 32, 3, stride=2, pad=1)  -> (B, 32, 16)      ReLU
//!   Flatten                                      -> (B, 512)
//!
//! Bar head (bar_top, bar_bottom — large high-contrast edges):
//!   Dropout(0.25) -> Linear(512, 32) -> ReLU -> Linear(32, 2)
//!
//! Fish head (fish position — small colored dot, harder):
//!   Dropout(0.25) -> Linear(512, 64) -> ReLU
//!   Dropout(0.25) -> Linear(64, 32)  -> ReLU -> Linear(32, 1)
//!
//! Output: cat([bar_head, fish_head]) -> (B, 3)
//! ```
//!
//! Training uses weighted loss: fish MSE is scaled by [`FISH_LOSS_WEIGHT`]
//! to compensate for the harder task (small target, variable color, overlaps bar).

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, Linear, Module, Optimizer, VarBuilder, VarMap};
use rand::seq::SliceRandom;
use rand::Rng;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Message types for GUI communication
// ---------------------------------------------------------------------------

/// Messages sent from the training thread to the GUI.
pub enum CnnTrainingMsg {
    /// Free-form log line (displayed in console).
    Log(String),
    /// Per-epoch metrics for the training plot.
    Epoch {
        epoch: u32,
        train_loss: f64,
        val_loss: f64,
        mae_bar_top: f64,
        mae_bar_bottom: f64,
        mae_fish: f64,
    },
    /// Training completed (success or failure).
    Complete {
        success: bool,
        epochs_completed: u32,
        best_val_loss: f64,
        training_time_secs: f64,
        final_mae: [f64; 3],
        model_path: String,
    },
}

// ---------------------------------------------------------------------------
// Training configuration
// ---------------------------------------------------------------------------

/// Configuration for a bar CNN training run.
pub struct TrainConfig {
    pub epochs: u32,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub patience: u32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 200,
            learning_rate: 0.001,
            batch_size: 32,
            patience: 30,
        }
    }
}

// ---------------------------------------------------------------------------
// Model definition
// ---------------------------------------------------------------------------

/// Fish loss weight — fish MSE is scaled by this factor during training.
/// The fish dot is a small, variably-colored target that can overlap the bar,
/// making it harder to localize than the large high-contrast bar edges.
const FISH_LOSS_WEIGHT: f32 = 2.0;

/// Bar profiler CNN model with split prediction heads.
pub struct BarCnnModel {
    // Shared backbone
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    conv4: Conv1d,
    dropout: candle_nn::Dropout,
    // Bar head: predicts [bar_top, bar_bottom]
    bar_fc1: Linear,
    bar_fc2: Linear,
    // Fish head: predicts [fish] — deeper for the harder task
    fish_fc1: Linear,
    fish_fc2: Linear,
    fish_fc3: Linear,
}

impl BarCnnModel {
    /// Create a new model with random weights.
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let cfg2d_s2 = Conv2dConfig {
            stride: 2,
            padding: 1,
            ..Default::default()
        };
        let conv1 = candle_nn::conv2d(3, 16, 3, cfg2d_s2, vb.pp("conv1"))?;
        let conv2 = candle_nn::conv2d(16, 32, 3, cfg2d_s2, vb.pp("conv2"))?;
        let conv3 = candle_nn::conv2d(32, 64, 3, cfg2d_s2, vb.pp("conv3"))?;
        // After conv3: (B, 64, 32, 3) -> GAP over W -> (B, 64, 32)
        // Conv1d reduces H while preserving positional information for regression.
        let cfg1d_s2 = Conv1dConfig {
            stride: 2,
            padding: 1,
            ..Default::default()
        };
        let conv4 = candle_nn::conv1d(64, 32, 3, cfg1d_s2, vb.pp("conv4"))?;
        // After conv4: (B, 32, 16) -> flatten -> (B, 512)

        // Bar head: simple — bar edges are large, high-contrast
        let bar_fc1 = candle_nn::linear(512, 32, vb.pp("bar_fc1"))?;
        let bar_fc2 = candle_nn::linear(32, 2, vb.pp("bar_fc2"))?;

        // Fish head: deeper — fish dot is small, variable color, overlaps bar
        let fish_fc1 = candle_nn::linear(512, 64, vb.pp("fish_fc1"))?;
        let fish_fc2 = candle_nn::linear(64, 32, vb.pp("fish_fc2"))?;
        let fish_fc3 = candle_nn::linear(32, 1, vb.pp("fish_fc3"))?;

        let dropout = candle_nn::Dropout::new(0.25);
        Ok(Self {
            conv1, conv2, conv3, conv4, dropout,
            bar_fc1, bar_fc2,
            fish_fc1, fish_fc2, fish_fc3,
        })
    }

    /// Forward pass with training flag controlling dropout.
    ///
    /// Input shape: `(B, 3, 256, W)` where W can be any width.
    /// Output shape: `(B, 3)` as `[bar_top, bar_bottom, fish]`.
    pub fn forward_t(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        // Pad width to next multiple of 8 for symmetric backward-pass output_padding
        let w = x.dim(3)?;
        let target_w = (w + 7) / 8 * 8;
        let x = if target_w > w {
            x.pad_with_zeros(3, 0, target_w - w)?
        } else {
            x.clone()
        };

        // Shared backbone
        let x = self.conv1.forward(&x)?.relu()?;
        let x = self.conv2.forward(&x)?.relu()?;
        let x = self.conv3.forward(&x)?.relu()?;
        let x = x.mean(D::Minus1)?; // GAP over W -> (B, 64, 32)
        let x = self.conv4.forward(&x)?.relu()?; // (B, 32, 16)
        let features = x.flatten(1, 2)?; // (B, 512)

        // Bar head -> (B, 2)
        let bar = self.dropout.forward(&features, train)?;
        let bar = self.bar_fc1.forward(&bar)?.relu()?;
        let bar = self.bar_fc2.forward(&bar)?;

        // Fish head -> (B, 1)
        let fish = self.dropout.forward(&features, train)?;
        let fish = self.fish_fc1.forward(&fish)?.relu()?;
        let fish = self.dropout.forward(&fish, train)?;
        let fish = self.fish_fc2.forward(&fish)?.relu()?;
        let fish = self.fish_fc3.forward(&fish)?;

        // Concatenate [bar_top, bar_bottom, fish] -> (B, 3)
        Ok(Tensor::cat(&[&bar, &fish], 1)?)
    }

    /// Inference forward pass (dropout disabled).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_t(x, false)
    }
}

// ---------------------------------------------------------------------------
// Dataset loading
// ---------------------------------------------------------------------------

/// Load profiler dataset from disk. Returns `(images, labels)` tensors.
///
/// - `images`: `(N, 3, 256, 20)` f32 in [0,1]
/// - `labels`: `(N, 3)` f32 `[bar_top, bar_bottom, fish]`
///
/// Skips frames missing any scalar value.
pub fn load_dataset(
    frames_dir: &Path,
    labels_dir: &Path,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let mut frame_paths: Vec<std::path::PathBuf> = std::fs::read_dir(frames_dir)
        .context("reading frames directory")?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .map_or(false, |ext| ext == "png" || ext == "jpg")
        })
        .map(|e| e.path())
        .collect();
    frame_paths.sort();

    let mut all_images: Vec<Vec<f32>> = Vec::new();
    let mut all_labels: Vec<[f32; 3]> = Vec::new();

    for frame_path in &frame_paths {
        let stem = frame_path.file_stem().unwrap_or_default().to_string_lossy();
        let label_path = labels_dir.join(format!("{}.json", stem));
        if !label_path.exists() {
            continue;
        }

        // Parse label JSON
        let json_str = std::fs::read_to_string(&label_path)
            .with_context(|| format!("reading label {}", label_path.display()))?;
        let label: serde_json::Value = serde_json::from_str(&json_str)
            .with_context(|| format!("parsing label {}", label_path.display()))?;

        let bar_top = label.get("bar_top").and_then(|v| v.as_f64());
        let bar_bottom = label.get("bar_bottom").and_then(|v| v.as_f64());
        let fish = label.get("fish").and_then(|v| v.as_f64());

        // Skip incomplete labels
        let (bt, bb, f) = match (bar_top, bar_bottom, fish) {
            (Some(bt), Some(bb), Some(f)) => (bt as f32, bb as f32, f as f32),
            _ => continue,
        };

        // Load image
        let img = image::open(frame_path)
            .with_context(|| format!("loading image {}", frame_path.display()))?
            .to_rgb8();

        let (w, h) = (img.width(), img.height());
        assert!(
            w > 0 && h > 0,
            "empty image: {}",
            frame_path.display()
        );

        // Convert to CHW f32 normalized to [0,1]
        let mut chw = vec![0.0f32; 3 * (h as usize) * (w as usize)];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let pixel = img.get_pixel(x as u32, y as u32);
                let idx_base = y * w as usize + x;
                chw[idx_base] = pixel[0] as f32 / 255.0;
                chw[(h as usize) * (w as usize) + idx_base] = pixel[1] as f32 / 255.0;
                chw[2 * (h as usize) * (w as usize) + idx_base] = pixel[2] as f32 / 255.0;
            }
        }

        all_images.push(chw);
        all_labels.push([bt, bb, f]);
    }

    let n = all_images.len();
    if n == 0 {
        anyhow::bail!("no valid labeled frames found");
    }

    // Stack into tensors — derive spatial dims from the first loaded image
    let c = 3usize;
    let pixels_per_image = all_images[0].len();
    let img_w = {
        let test_img = image::open(&frame_paths[0])?.to_rgb8();
        test_img.width() as usize
    };
    let img_h = pixels_per_image / c / img_w;

    let flat_images: Vec<f32> = all_images.into_iter().flatten().collect();
    let flat_labels: Vec<f32> = all_labels.iter().flat_map(|l| l.iter().copied()).collect();

    let images = Tensor::from_vec(flat_images, (n, c, img_h, img_w), device)?;
    let labels = Tensor::from_vec(flat_labels, (n, 3), device)?;

    Ok((images, labels))
}

// ---------------------------------------------------------------------------
// Dataset preparation (augmentation + train/val split on disk)
// ---------------------------------------------------------------------------

/// Augmentation suffixes used by prepare_profiler_dataset.
pub const PROFILER_AUG_SUFFIXES: &[&str] = &["_bright", "_dark", "_vshift", "_noise"];

/// Prepare profiler dataset: flatten previous splits, re-split, and augment
/// the training set on disk.
///
/// The originals in the flat `frames/` and `labels/` dirs are never moved —
/// only copied into `{train,val}/` subdirs.
pub fn prepare_profiler_dataset(
    data_dir: &Path,
    val_ratio: f64,
    log: &dyn Fn(&str),
    progress: &dyn Fn(u32, u32, &str),
) -> anyhow::Result<()> {
    let frames_dir = data_dir.join("frames");
    let labels_dir = data_dir.join("labels");

    // Step 1: Delete previous train/val subdirs entirely (they're copies+augmentations).
    for sub in &["train", "val"] {
        let f_sub = frames_dir.join(sub);
        let l_sub = labels_dir.join(sub);
        if f_sub.exists() {
            std::fs::remove_dir_all(&f_sub)?;
            log(&format!("Removed frames/{}/", sub));
        }
        if l_sub.exists() {
            std::fs::remove_dir_all(&l_sub)?;
            log(&format!("Removed labels/{}/", sub));
        }
    }

    // Step 2: Collect flat frames, match to labels, skip incomplete/augmented.
    let mut pairs: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();
    let mut skipped_incomplete = 0u32;
    let mut skipped_aug = 0u32;

    let mut frame_files: Vec<std::path::PathBuf> = std::fs::read_dir(&frames_dir)
        .context("reading frames directory")?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let p = e.path();
            p.is_file() && p.extension().map_or(false, |ext| ext == "png" || ext == "jpg")
        })
        .map(|e| e.path())
        .collect();
    frame_files.sort();

    for frame_path in &frame_files {
        let stem = frame_path.file_stem().unwrap_or_default().to_string_lossy();

        // Skip augmented files
        if PROFILER_AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
            skipped_aug += 1;
            continue;
        }

        let label_path = labels_dir.join(format!("{}.json", stem));
        if !label_path.exists() {
            skipped_incomplete += 1;
            continue;
        }

        // Verify label is complete
        let json_str = std::fs::read_to_string(&label_path)?;
        let label: serde_json::Value = serde_json::from_str(&json_str)?;
        let has_all = label.get("bar_top").and_then(|v| v.as_f64()).is_some()
            && label.get("bar_bottom").and_then(|v| v.as_f64()).is_some()
            && label.get("fish").and_then(|v| v.as_f64()).is_some();
        if !has_all {
            skipped_incomplete += 1;
            continue;
        }

        pairs.push((frame_path.clone(), label_path));
    }

    if skipped_aug > 0 {
        log(&format!("Skipped {} augmented files", skipped_aug));
    }
    if skipped_incomplete > 0 {
        log(&format!("Skipped {} incomplete/unlabeled frames", skipped_incomplete));
    }

    let n = pairs.len();
    if n < 2 {
        anyhow::bail!("Need at least 2 fully-labeled frames, found {}", n);
    }
    log(&format!("Found {} fully-labeled original frames", n));

    // Step 3: Shuffle + split
    let mut rng = rand::thread_rng();
    pairs.shuffle(&mut rng);

    let val_count = (n as f64 * val_ratio).ceil() as usize;
    let val_count = val_count.max(1).min(n - 1);
    let (val_pairs, train_pairs) = pairs.split_at(val_count);

    log(&format!("Split: {} train, {} val", train_pairs.len(), val_pairs.len()));

    // Step 4: Copy originals into subdirs
    for sub in &["train", "val"] {
        std::fs::create_dir_all(frames_dir.join(sub))?;
        std::fs::create_dir_all(labels_dir.join(sub))?;
    }

    let copy_pairs = |pairs: &[(std::path::PathBuf, std::path::PathBuf)], subset: &str| -> anyhow::Result<()> {
        for (frame_path, label_path) in pairs {
            let fname = frame_path.file_name().context("frame path has no file name")?;
            let lname = label_path.file_name().context("label path has no file name")?;
            std::fs::copy(frame_path, frames_dir.join(subset).join(fname))?;
            std::fs::copy(label_path, labels_dir.join(subset).join(lname))?;
        }
        Ok(())
    };

    copy_pairs(train_pairs, "train")?;
    copy_pairs(val_pairs, "val")?;
    log("Copied originals into train/ and val/ subdirs");

    // Step 5: Augment train set only
    let train_frames_dir = frames_dir.join("train");
    let train_labels_dir = labels_dir.join("train");

    let total_augs = train_pairs.len() as u32 * 4; // 4 augmentations per frame
    let mut aug_done = 0u32;
    let mut aug_count = 0u32;

    for (frame_path, label_path) in train_pairs {
        let stem = frame_path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let ext = frame_path.extension().unwrap_or_default().to_string_lossy().to_string();

        let img = image::open(frame_path)
            .with_context(|| format!("opening {} for augmentation", frame_path.display()))?;
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width(), rgb.height());

        // Read label for potential modification
        let label_json = std::fs::read_to_string(label_path)?;
        let label: serde_json::Value = serde_json::from_str(&label_json)?;

        // --- _bright: multiply by 1.15, clamp ---
        {
            aug_done += 1;
            progress(aug_done, total_augs, &format!("Bright: {}", stem));
            let mut bright = rgb.clone();
            for pixel in bright.pixels_mut() {
                pixel[0] = ((pixel[0] as f32 * 1.15).round() as u32).min(255) as u8;
                pixel[1] = ((pixel[1] as f32 * 1.15).round() as u32).min(255) as u8;
                pixel[2] = ((pixel[2] as f32 * 1.15).round() as u32).min(255) as u8;
            }
            bright.save(train_frames_dir.join(format!("{}_bright.{}", stem, ext)))?;
            std::fs::write(
                train_labels_dir.join(format!("{}_bright.json", stem)),
                &label_json,
            )?;
            aug_count += 1;
        }

        // --- _dark: multiply by 0.85, clamp ---
        {
            aug_done += 1;
            progress(aug_done, total_augs, &format!("Dark: {}", stem));
            let mut dark = rgb.clone();
            for pixel in dark.pixels_mut() {
                pixel[0] = (pixel[0] as f32 * 0.85).round() as u8;
                pixel[1] = (pixel[1] as f32 * 0.85).round() as u8;
                pixel[2] = (pixel[2] as f32 * 0.85).round() as u8;
            }
            dark.save(train_frames_dir.join(format!("{}_dark.{}", stem, ext)))?;
            std::fs::write(
                train_labels_dir.join(format!("{}_dark.json", stem)),
                &label_json,
            )?;
            aug_count += 1;
        }

        // --- _vshift: shift vertically by d in [-6,+6], adjust labels ---
        {
            aug_done += 1;
            let d: i32 = rng.gen_range(-6..=6);
            progress(aug_done, total_augs, &format!("VShift({}): {}", d, stem));

            let mut shifted = image::RgbImage::new(w, h);
            for y in 0..h as i32 {
                let src_y = (y - d).clamp(0, h as i32 - 1) as u32;
                for x in 0..w {
                    shifted.put_pixel(x, y as u32, *rgb.get_pixel(x, src_y));
                }
            }
            shifted.save(train_frames_dir.join(format!("{}_vshift.{}", stem, ext)))?;

            // Adjust label values: val = (val - d/H).clamp(0,1)
            // Labels are in [0,1] normalized by image height (256).
            let d_norm = d as f64 / h as f64;
            let mut shifted_label = label.clone();
            for key in &["bar_top", "bar_bottom", "fish"] {
                if let Some(v) = shifted_label.get(key).and_then(|v| v.as_f64()) {
                    shifted_label[key] = serde_json::json!((v - d_norm).clamp(0.0, 1.0));
                }
            }
            std::fs::write(
                train_labels_dir.join(format!("{}_vshift.json", stem)),
                serde_json::to_string(&shifted_label)?,
            )?;
            aug_count += 1;
        }

        // --- _noise: uniform noise in [-12,+12] per channel, clamp ---
        {
            aug_done += 1;
            progress(aug_done, total_augs, &format!("Noise: {}", stem));
            let mut noisy = rgb.clone();
            for pixel in noisy.pixels_mut() {
                for c in 0..3 {
                    let noise: i32 = rng.gen_range(-12..=12);
                    pixel[c] = (pixel[c] as i32 + noise).clamp(0, 255) as u8;
                }
            }
            noisy.save(train_frames_dir.join(format!("{}_noise.{}", stem, ext)))?;
            std::fs::write(
                train_labels_dir.join(format!("{}_noise.json", stem)),
                &label_json,
            )?;
            aug_count += 1;
        }
    }

    log(&format!(
        "Generated {} augmentations (bright, dark, vshift, noise)",
        aug_count
    ));
    log(&format!(
        "Dataset ready: {} train ({} original + {} augmented), {} val",
        train_pairs.len() + aug_count as usize,
        train_pairs.len(),
        aug_count,
        val_pairs.len(),
    ));

    Ok(())
}

// ---------------------------------------------------------------------------
// Training loop
// ---------------------------------------------------------------------------

/// Run the full training loop. Sends progress messages via `tx`.
///
/// Expects pre-split directories (created by `prepare_profiler_dataset`).
/// This function is meant to be called from a background thread.
pub fn train(
    config: TrainConfig,
    train_frames: &Path,
    train_labels: &Path,
    val_frames: &Path,
    val_labels: &Path,
    device: Device,
    tx: &async_channel::Sender<CnnTrainingMsg>,
    stop_flag: Arc<AtomicBool>,
) {
    let send = |msg: CnnTrainingMsg| {
        let _ = tx.send_blocking(msg);
    };

    let start_time = std::time::Instant::now();

    send(CnnTrainingMsg::Log("Loading training set...".to_string()));

    // Load train set
    let (train_img, train_lbl) = match load_dataset(train_frames, train_labels, &device) {
        Ok(data) => data,
        Err(e) => {
            send(CnnTrainingMsg::Log(format!("\x1b[31mError loading train set: {}\x1b[0m", e)));
            send(CnnTrainingMsg::Complete {
                success: false,
                epochs_completed: 0,
                best_val_loss: f64::INFINITY,
                training_time_secs: start_time.elapsed().as_secs_f64(),
                final_mae: [0.0; 3],
                model_path: String::new(),
            });
            return;
        }
    };

    let n_train = train_img.dim(0).unwrap_or(0);
    send(CnnTrainingMsg::Log(format!(
        "Train: {} samples (shape: {:?})",
        n_train, train_img.dims()
    )));

    send(CnnTrainingMsg::Log("Loading validation set...".to_string()));

    // Load val set
    let (val_img, val_lbl) = match load_dataset(val_frames, val_labels, &device) {
        Ok(data) => data,
        Err(e) => {
            send(CnnTrainingMsg::Log(format!("\x1b[31mError loading val set: {}\x1b[0m", e)));
            send(CnnTrainingMsg::Complete {
                success: false,
                epochs_completed: 0,
                best_val_loss: f64::INFINITY,
                training_time_secs: start_time.elapsed().as_secs_f64(),
                final_mae: [0.0; 3],
                model_path: String::new(),
            });
            return;
        }
    };

    let n_val = val_img.dim(0).unwrap_or(0);
    send(CnnTrainingMsg::Log(format!(
        "Val: {} samples (shape: {:?})",
        n_val, val_img.dims()
    )));

    // Create model
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = match BarCnnModel::new(vb) {
        Ok(m) => m,
        Err(e) => {
            send(CnnTrainingMsg::Log(format!("\x1b[31mError creating model: {}\x1b[0m", e)));
            send(CnnTrainingMsg::Complete {
                success: false,
                epochs_completed: 0,
                best_val_loss: f64::INFINITY,
                training_time_secs: start_time.elapsed().as_secs_f64(),
                final_mae: [0.0; 3],
                model_path: String::new(),
            });
            return;
        }
    };

    // Count parameters
    let n_params: usize = varmap
        .all_vars()
        .iter()
        .map(|v| v.elem_count())
        .sum();
    send(CnnTrainingMsg::Log(format!(
        "Model parameters: {} ({:.1}K)",
        n_params,
        n_params as f64 / 1000.0
    )));

    // Optimizer
    let mut opt = match candle_nn::AdamW::new(
        varmap.all_vars(),
        candle_nn::ParamsAdamW {
            lr: config.learning_rate,
            ..Default::default()
        },
    ) {
        Ok(o) => o,
        Err(e) => {
            send(CnnTrainingMsg::Log(format!("\x1b[31mError creating optimizer: {}\x1b[0m", e)));
            send(CnnTrainingMsg::Complete {
                success: false,
                epochs_completed: 0,
                best_val_loss: f64::INFINITY,
                training_time_secs: start_time.elapsed().as_secs_f64(),
                final_mae: [0.0; 3],
                model_path: String::new(),
            });
            return;
        }
    };

    let model_path = "models/bar_cnn.safetensors".to_string();
    let _ = std::fs::create_dir_all("models");

    let mut best_val_loss = f64::INFINITY;
    let mut final_mae = [0.0f64; 3];
    let mut epochs_completed = 0u32;
    let mut epochs_since_improvement = 0u32;

    let lr_min = config.learning_rate * 0.01; // cosine decays to 1% of initial LR
    send(CnnTrainingMsg::Log(format!(
        "Training for {} epochs (lr={} -> {:.6} cosine, batch_size={}, patience={}) ...",
        config.epochs, config.learning_rate, lr_min, config.batch_size, config.patience
    )));
    send(CnnTrainingMsg::Log(format!(
        "Device: {:?}",
        device
    )));

    for epoch in 1..=config.epochs {
        // Check stop flag
        if stop_flag.load(Ordering::Relaxed) {
            send(CnnTrainingMsg::Log("\x1b[33mTraining stopped by user.\x1b[0m".to_string()));
            break;
        }

        // Cosine annealing LR schedule
        let progress = (epoch - 1) as f64 / config.epochs.max(1) as f64;
        let lr = lr_min + 0.5 * (config.learning_rate - lr_min) * (1.0 + (progress * std::f64::consts::PI).cos());
        opt.set_learning_rate(lr);

        // Shuffle training indices
        let mut train_indices: Vec<usize> = (0..n_train).collect();
        {
            let mut rng = rand::thread_rng();
            train_indices.shuffle(&mut rng);
        }

        // Mini-batch training
        let mut epoch_loss_sum = 0.0f64;
        let mut epoch_batches = 0u32;

        for batch_start in (0..n_train).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(n_train);
            let batch_idx: Vec<u32> = train_indices[batch_start..batch_end]
                .iter()
                .map(|&i| i as u32)
                .collect();
            let batch_len = batch_idx.len();

            let idx_t = match Tensor::from_vec(batch_idx, batch_len, &device) {
                Ok(t) => t,
                Err(e) => { tracing::warn!("Batch index tensor failed: {:#}", e); continue; }
            };

            let batch_img = match train_img.index_select(&idx_t, 0) {
                Ok(t) => t,
                Err(e) => { tracing::warn!("Batch image select failed: {:#}", e); continue; }
            };
            let batch_lbl = match train_lbl.index_select(&idx_t, 0) {
                Ok(t) => t,
                Err(e) => { tracing::warn!("Batch label select failed: {:#}", e); continue; }
            };

            // Forward (train=true for dropout)
            let pred = match model.forward_t(&batch_img, true) {
                Ok(p) => p,
                Err(e) => {
                    send(CnnTrainingMsg::Log(format!(
                        "\x1b[31mForward error at epoch {}: {}\x1b[0m", epoch, e
                    )));
                    continue;
                }
            };

            // Weighted MSE loss: fish column scaled by FISH_LOSS_WEIGHT
            let diff = match pred.sub(&batch_lbl) {
                Ok(d) => d,
                Err(e) => { tracing::warn!("Loss diff failed: {:#}", e); continue; }
            };
            let sq = match diff.sqr() {
                Ok(s) => s,
                Err(e) => { tracing::warn!("Loss sqr failed: {:#}", e); continue; }
            };
            let loss = match Tensor::from_vec(
                vec![1.0f32, 1.0, FISH_LOSS_WEIGHT], 3, &device,
            )
                .and_then(|w| sq.broadcast_mul(&w))
                .and_then(|ws| ws.mean_all())
            {
                Ok(l) => l,
                Err(e) => { tracing::warn!("Weighted MSE loss failed: {:#}", e); continue; }
            };

            if let Ok(lv) = loss.to_scalar::<f32>() {
                epoch_loss_sum += lv as f64;
                epoch_batches += 1;
            }

            // Backward + step
            if let Err(e) = opt.backward_step(&loss) {
                send(CnnTrainingMsg::Log(format!(
                    "\x1b[31mBackward error at epoch {}: {}\x1b[0m", epoch, e
                )));
            }
        }

        let train_loss = if epoch_batches > 0 {
            epoch_loss_sum / epoch_batches as f64
        } else {
            0.0
        };

        // Validation (dropout off via forward())
        let (val_loss, mae) = match compute_val_metrics(&model, &val_img, &val_lbl) {
            Ok(v) => v,
            Err(e) => {
                send(CnnTrainingMsg::Log(format!(
                    "\x1b[33mVal error at epoch {}: {}\x1b[0m", epoch, e
                )));
                (0.0, [0.0; 3])
            }
        };

        epochs_completed = epoch;
        final_mae = mae;

        // Save best model + early stopping
        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            epochs_since_improvement = 0;
            if let Err(e) = varmap.save(&model_path) {
                send(CnnTrainingMsg::Log(format!(
                    "\x1b[31mError saving model: {}\x1b[0m", e
                )));
            }
        } else {
            epochs_since_improvement += 1;
        }

        // Log every epoch
        let color = if epochs_since_improvement == 0 {
            "\x1b[32m" // green for new best
        } else {
            ""
        };
        let reset = if !color.is_empty() { "\x1b[0m" } else { "" };
        send(CnnTrainingMsg::Log(format!(
            "{}Epoch {:>4}/{}: train_loss={:.6} val_loss={:.6} MAE=[bt:{:.4} bb:{:.4} f:{:.4}]{}",
            color, epoch, config.epochs, train_loss, val_loss,
            mae[0], mae[1], mae[2], reset
        )));

        send(CnnTrainingMsg::Epoch {
            epoch,
            train_loss,
            val_loss,
            mae_bar_top: mae[0],
            mae_bar_bottom: mae[1],
            mae_fish: mae[2],
        });

        // Early stopping check
        if config.patience > 0 && epochs_since_improvement >= config.patience {
            send(CnnTrainingMsg::Log(format!(
                "\x1b[33mEarly stopping: no improvement for {} epochs.\x1b[0m",
                config.patience
            )));
            break;
        }
    }

    let elapsed = start_time.elapsed().as_secs_f64();
    send(CnnTrainingMsg::Log(format!(
        "\nTraining complete in {:.1}s. Best val loss: {:.6}",
        elapsed, best_val_loss
    )));
    send(CnnTrainingMsg::Log(format!(
        "Final MAE: bar_top={:.4}, bar_bottom={:.4}, fish={:.4}",
        final_mae[0], final_mae[1], final_mae[2]
    )));
    send(CnnTrainingMsg::Log(format!(
        "Model saved to: {}", model_path
    )));

    send(CnnTrainingMsg::Complete {
        success: true,
        epochs_completed,
        best_val_loss,
        training_time_secs: elapsed,
        final_mae,
        model_path,
    });
}

/// Compute validation loss and per-scalar MAE on the full validation set.
fn compute_val_metrics(
    model: &BarCnnModel,
    val_img: &Tensor,
    val_lbl: &Tensor,
) -> Result<(f64, [f64; 3])> {
    let pred = model.forward(val_img)?;
    let diff = pred.sub(val_lbl)?;
    let mse = diff.sqr()?.mean_all()?.to_scalar::<f32>()? as f64;

    // Per-scalar MAE
    let abs_diff = diff.abs()?;
    let mae_all = abs_diff.mean(0)?; // shape (3,)
    let mae_vec: Vec<f32> = mae_all.to_vec1()?;
    let mae = [
        mae_vec.get(0).copied().unwrap_or(0.0) as f64,
        mae_vec.get(1).copied().unwrap_or(0.0) as f64,
        mae_vec.get(2).copied().unwrap_or(0.0) as f64,
    ];

    Ok((mse, mae))
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

/// Run inference on a single image. Returns `[bar_top, bar_bottom, fish]` clamped to [0,1].
pub fn infer(model: &BarCnnModel, image: &Tensor) -> Result<[f32; 3]> {
    // Add batch dimension if needed
    let input = if image.dims().len() == 3 {
        image.unsqueeze(0)?
    } else {
        image.clone()
    };
    let pred = model.forward(&input)?;
    let vals: Vec<f32> = pred.squeeze(0)?.to_vec1()?;
    Ok([
        vals[0].clamp(0.0, 1.0),
        vals[1].clamp(0.0, 1.0),
        vals[2].clamp(0.0, 1.0),
    ])
}

/// Count the number of fully-labeled frames in a labels directory.
/// A frame is fully-labeled if its JSON has non-null bar_top, bar_bottom, and fish.
pub fn count_labeled_frames(labels_dir: &Path) -> usize {
    let entries = match std::fs::read_dir(labels_dir) {
        Ok(e) => e,
        Err(_) => return 0,
    };

    let mut count = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().map_or(false, |ext| ext == "json") {
            if let Ok(content) = std::fs::read_to_string(&path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                    let has_all = val.get("bar_top").and_then(|v| v.as_f64()).is_some()
                        && val.get("bar_bottom").and_then(|v| v.as_f64()).is_some()
                        && val.get("fish").and_then(|v| v.as_f64()).is_some();
                    if has_all {
                        count += 1;
                    }
                }
            }
        }
    }
    count
}
