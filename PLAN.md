# Idle Fishing - Implementation Plan

## Project Overview

Automate a Stardew Valley-style fishing minigame inside VRChat using computer vision and machine learning. The tool captures the screen on Hyprland/Wayland, detects game elements via a YOLO pose model, controls the fishing bar via xdotool mouse injection, provides a layer-shell debug overlay, and uses a GTK4 annotation/training GUI with three modes (detector, profiler, agent).

## Technical Foundation

### Technology Stack

- **Language:** Rust (pure Rust CV + YOLO/ONNX inference + Candle neural network)
- **Compositor:** Hyprland (wlroots-based, Wayland)
- **GPU:** NVIDIA (CUDA available via ONNX Runtime and Candle)
- **Screen Capture:** PipeWire via `ashpd` portal API (SHM buffers); fallback: `grim` subprocess
- **Image Processing:** `image` + `nalgebra` (homography)
- **Object Detection:** YOLOv8-nano-pose via ONNX Runtime with CUDA EP (4-corner keypoint detection)
- **Bar Profiler CNN:** Candle (`candle-core` + `candle-nn`) with CUDA, split-head CNN for bar/fish position regression
- **Neural Controller:** Candle-based ActorCritic with PPO training + DAgger human integration
- **Training:** Ultralytics Python framework (`scripts/train_yolo.py`) for YOLO; Candle for bar CNN and agent brain
- **Input:** xdotool mouse button injection (`mousedown`/`mouseup` to target window)
- **Overlay:** GTK4 + `gtk4-layer-shell` + Cairo for debug drawing
- **Annotation:** GTK4 interactive corrector with three modes: detector (corner annotation), profiler (bar CNN labeling), agent (simulation training)
- **Simulation:** Pure-Rust physics simulator for PPO + GA pre-training
- **Async Runtime:** Tokio (separate thread from GTK4 GLib main loop)
- **Parallelism:** Rayon (GA population evaluation)

### System Requirements

- Linux with Hyprland compositor
- NVIDIA GPU with CUDA support
- PipeWire running as the video/audio server
- `xdg-desktop-portal-hyprland` (for screencast portal)
- VRChat running (target window for xdotool)
- `xdotool` installed (mouse injection)
- `grim` installed (fallback capture)
- Python 3.14+ with ultralytics in `.venv` (for YOLO training only)

---

## Game Mechanics

### State Machine

```
IDLE --> WAITING_FOR_BITE --> BITE_DETECTED --> SKILL_CHECK --> CAUGHT --> IDLE
  ^                                                |               |
  |                                                v               |
  +<-------------- LOST (timeout/escape) <---------+               |
  +<---------------------------------------------------------------+
```

**States:**

1. **IDLE** - Click to cast fishing rod.
2. **WAITING_FOR_BITE** - Watch for exclamation circle (bite indicator detected by YOLO).
3. **BITE_DETECTED** - Click to hook the fish. Must happen within the bite window.
4. **SKILL_CHECK** - The main minigame. YOLO detects bar corners, bar CNN infers positions, brain decides press/release.
5. **CAUGHT** - Click to collect, wait, return to IDLE.
6. **LOST** - Fish escaped or timeout. Cooldown then return to IDLE.

**Error Recovery:**
- Timeout in WAITING_FOR_BITE (30s configurable): return to IDLE, re-cast.
- Timeout in BITE_DETECTED (1s): return to IDLE.
- Vision loss during SKILL_CHECK for >1s: if progress <= 20% recast, else treat as CAUGHT.
- Release on SkillCheck exit acts as a game cast, so Lost can skip to WaitingForBite.

### Skill Check Mechanics

The skill check is a vertical bar minigame rendered **in 3D perspective** within the VRChat world.

**Visual Elements:**
- Two parallel elongated rectangular bars floating in 3D above the bobber:
  - **Skill check bar** (wider, right): contains the fish dot and player bar
  - **Progress gauge** (narrower, left): tracks completion with a fill level
- A dot/fish that moves chaotically (can be any color: black, bright, rainbow)
- A wider white rectangle (player bar) controlled by the player

**3D Perspective:** The bars appear as trapezoids/parallelograms due to camera perspective. The YOLO model detects the 4 corners (TL, TR, BR, BL) of each bar as keypoints, then a DLT homography maps them to canonical upright rectangles for position extraction.

**Win Condition:**
- Progress fills when player bar overlaps fish dot.
- Progress drains when they don't overlap.
- 100% = caught, 0% = escaped.

---

## Architecture

### Threading Model

```
Main Thread:  GTK4 (GLib main loop)
              - Annotator UI (3 modes: detector, profiler, agent)
              - Overlay window (layer-shell, when Run is active)
              - Training dialogs (YOLO, bar CNN, simulation)

Thread 2:     Tokio runtime (multi-threaded)
              - Task A: PipeWire capture loop (blocking thread)
              - Task B: Vision pipeline (dedicated thread with rendezvous channels)
              - Task C: GameLoop struct (stream-driven, wakes on frame changes)
                        Submits frames to vision, collects results,
                        queries window geometry via hyprctl,
                        runs controller state machine + brain decisions,
                        sends actions via InputClient (xdotool),
                        builds OverlayState, sends to GTK4

Thread 3:     Override detector (evdev BTN_LEFT monitor, std::thread)
              Monitors mouse for human left-click override during skill check
```

**Communication:**
- GTK4 <-> Tokio: `async-channel` (GTK4 cannot use Tokio channels)
- Between Tokio tasks: `tokio::sync::watch` (latest-frame), rendezvous channels
- Vision worker: dedicated thread with `std::sync::mpsc` rendezvous pair
- Runtime <-> Annotator: `RuntimeHandles` struct bundles shared `Arc` handles (confidence atomics, profiler capture flag/channel, pipeline ready flag, agent live data)
- Human override: `std::sync::mpsc` channel from evdev thread to game loop

### Data Flow

```
Screen --> [PipeWire capture] --> RGB Frame (watch channel)
                                       |
                                       v
                              [vision worker thread]
                                       |
                              [YOLO ONNX inference]
                              (3 classes: bite, skillbar, progressbar)
                                       |
                                       v
                              [perspective correction]
                              (DLT homography from 4 keypoints)
                                       |
                                       v
                              [bar profile sampling]
                              (bilinear-interpolated strip from quad)
                                       |
                                       v
                              [Bar CNN inference] (Candle)
                              (3 scalars: bar_top, bar_bottom, fish)
                                       |
                                       v
                              [biquad Butterworth smoothing]
                              (position + derived velocity/acceleration)
                                       |
                                       v
                                  VisionResult
                                       |
                              [GameLoop::run()]
                                       |
                              [FishingController::update()]
                              (state machine: 6 phases)
                                       |
                                       v
                              [Brain::decide()]
                              (SkillCheckInput → Action)
                                       |
                                       v
                              [InputClient] --> xdotool --> VRChat
                                       |
                                       v
                              OverlayState --> [GTK4 overlay]
                              AgentLiveData --> [GTK4 annotator]
```

---

## Vision Pipeline

### Detection: YOLO (Only Path)

A YOLOv8-nano-pose model trained on game screenshots detects three classes with 4-corner keypoints each:
- **Class 0: bite** - exclamation circle indicator
- **Class 1: skillbar** - the wider skill check bar
- **Class 2: progressbar** - the narrower progress gauge

Each detection includes a bounding box + 4 keypoints (TL, TR, BR, BL corners with visibility flags). The keypoints feed directly into the homography computation. There is no classical vision fallback -- YOLO is the only detection path.

**Model:** `models/detector.onnx` (YOLOv8-nano-pose, exported from Ultralytics)
**Inference:** ONNX Runtime with CUDA EP (exhaustive conv search, TF32, NHWC, conv bias fusion)
**Input:** 640x640 letterboxed RGB

### Perspective Correction

From the 4 corner keypoints of each bar:
1. Compute 3x3 homography via DLT (Direct Linear Transform) using `nalgebra` SVD
2. Map perspective-distorted corners to canonical upright rectangle
3. Apply same transform to both bars (shared 3D plane)
4. Validate: check area and collinearity constraints

### Bar Profile Sampling

After perspective correction, `sample_bar_profile()` extracts a 20x256 RGB strip from the skill bar quad using bilinear-interpolated lerp along the quad's long edges. This strip is the input to the bar CNN.

### Bar CNN Inference

A Candle-based CNN (~82K params) regresses 3 scalar positions from the 20x256 profile strip:
- **bar_top** and **bar_bottom** (player bar edges) via a shared-backbone bar head
- **fish** position via a deeper fish-specific head

Architecture:
```
Shared backbone:
  Conv2d(3→16, 3x3, stride=2) → Conv2d(16→32) → Conv2d(32→64)
  GAP over width (preserve height) → Conv1d(64→32, stride=2) → Flatten(512)

Bar head:  Dropout(0.25) → Linear(512→32) → ReLU → Linear(32→2)
Fish head: Dropout(0.25) → Linear(512→64) → ReLU → Dropout → Linear(64→32) → ReLU → Linear(32→1)
```

### Smoothing

Biquad second-order Butterworth low-pass filters (Direct Form II Transposed) smooth position signals and produce consistent velocity/acceleration derivatives. These replaced EMA chains, eliminating the live/sim mismatch where live derived velocity from raw deltas while sim derived from smoothed deltas.

Cutoff frequency is configurable via a `smoothing` percentage (0-100%) mapped log-linearly to Hz (27 Hz raw to 1 Hz heavy).

### State Representation

`SkillCheckState` uses nested sub-structs:
- `BarState` — top, position, bottom, velocity, acceleration (smoothed)
- `FishState` — position, velocity, acceleration (smoothed)
- `RawPositions` — unfiltered bar/fish positions for ghost overlay
- `DebugData` — column strips, row indices, green mask, sampled grid for overlay

---

## Neural Controller

### Architecture

Shared-trunk ActorCritic network built with Candle:
- **Input:** 10 derived features from `build_features()`:
  0. gap (fish - bar center), 1. signed_edge_dist, 2. bar_position, 3. bar_velocity (tanh-scaled),
  4. bar_acceleration, 5. dot_position, 6. dot_velocity, 7. dot_acceleration, 8. bar_size, 9. progress
- **Trunk:** Linear(10→H1, ReLU) → Linear(H1→H2, ReLU) (default H1=32, H2=16)
- **Actor head:** Linear(H2→1) → Sigmoid → P(press)
- **Critic head:** Linear(H2→1) → V(s) state value
- **Weights:** Safetensors format (`models/brains/brain.safetensors`)

### Training: PPO with DAgger

Live training during gameplay using Proximal Policy Optimization:
- Trajectory buffer accumulates (state, action, reward, log_prob, value) tuples per skill-check round
- GAE advantage estimation (gamma, lambda configurable)
- Clipped surrogate objective with value loss + entropy bonus
- Optional DAgger: when human overrides (detected via evdev BTN_LEFT), the brain enters shadow mode -- it continues inference but actions are not sent to the game. Human actions are recorded as behavioral cloning targets with weighted BC loss.
- Configurable: `freeze_weights = true` disables live updates (inference-only mode)

### Simulation Pre-Training

Pure-Rust physics simulator (`brain/simulation.rs`, ~965 lines) runs thousands of episodes per second to bootstrap the PPO brain before live gameplay.

**Physics model:**
- Gravity pulls bar down, button press applies thrust upward
- Damping, max velocity, configurable bounce at boundaries
- Fish moves between random targets with ease-in/out over random durations + pauses

**Observation filter:**
- Correlated noise (IIR low-pass on white noise) + occasional spikes
- Quantization, sticky frames (repeat previous detection)
- Velocity/acceleration derived from noisy position deltas
- Configurable noise level, correlation, spike probability

**Training pipeline:**
1. **GA (Genetic Algorithm):** Rayon-parallel population evaluation → tournament selection → crossover + mutation → immigration (anti-stagnation). Finds a reasonable initial weight vector.
2. **PPO refinement:** Fine-tunes the GA-seeded brain with standard PPO on simulated episodes.
3. **Reward shaping:** Progress-based (gain/loss multipliers, catch bonus, fail penalty).

**Configuration:** All physics, noise, reward, and GA parameters are in `SimulationConfig` with sane defaults.

---

## YOLO Training Pipeline

### Dataset Structure

```
training_data/
  dataset.yaml           # kpt_shape: [4, 3], 3 classes
  images/
    train/               # ~85% of images
    val/                 # ~15% of images
  labels/
    train/               # YOLO pose format .txt
    val/
  labels_raw/            # JSON sidecars with raw corner annotations
```

**Label format:** `class cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4`
- 4 keypoints per detection (TL, TR, BR, BL corners)
- Bounding box has 10% padding beyond keypoint extent
- Visibility flag = 2 (visible) for all keypoints

### Data Collection

The GTK4 "Collect" dialog captures training data via evdev mouse buttons:
- Mouse4 (BTN_SIDE): single bite snapshot
- Mouse5 (BTN_EXTRA): 6-frame skillbar sequence over 10 seconds

### Annotation Workflow

The GTK4 annotator (detector mode) provides:
- Interactive corner dragging with magnifier loupe
- Edge dragging (slides both corners along the edge's tangent)
- Whole-quad panning
- Right-click: cycle class on existing quad, or spawn new box on empty space
- New boxes scale with zoom level (always ~60x120 screen pixels)
- Copy/paste annotations between images (Ctrl+C/V)
- Shift+Delete to permanently delete image + labels
- Auto-propagation of annotations to unreviewed images on navigation
- CCW vertex ordering validation
- Exports both JSON sidecars and YOLO `.txt` labels

### Bar Profiler Workflow

The profiler mode provides a labeling pipeline for the bar CNN:
- Captures 20x256 profile strips during live gameplay
- Labels 3 scalar positions (bar_top, bar_bottom, fish) with onion-skin overlay
- Trains the Candle CNN with weighted loss (fish position is harder)
- Per-epoch metrics: train/val loss, MAE per scalar
- Early stopping with patience

### Training Configuration

YOLO training is launched from the GTK4 "Training" dialog or via `python scripts/train_yolo.py`.

**Current augmentation settings** (tuned for HUD elements):
- `mosaic: 0.0` - disabled (stitching breaks HUD context)
- `mixup: 0.0` - disabled (blending breaks HUD context)
- `copy_paste: 0.0` - disabled
- `fliplr: 0.0` / `flipud: 0.0` - disabled (orientation-sensitive)
- `degrees: 15.0` - rotation +/-15deg (mild)
- `scale: 0.3` - scale jitter +/-30%
- `translate: 0.1` - translation +/-10%
- `shear: 4.0` - shear +/-4deg
- `perspective: 0.0004` - perspective warp
- `hsv_h: 0.0` - no hue shift (UI colors meaningful)
- `hsv_s: 0.25` / `hsv_v: 0.25` - mild brightness/saturation for weather variation
- `cos_lr: True` - cosine learning rate with warmup
- `patience: 80` - early stopping

**Training monitor:** The training dialog shows a live 2x2 plot grid (log-scale losses, inverted-log-scale metrics) with a toggle to show console output.

### Latest Training Results

- Model: YOLOv8-nano-pose
- Early stopped at epoch 332/500
- mAP50-95: 0.893 (peaked at 0.899)
- Dataset: ~290 images (85% train / 15% val)

---

## Input System

Mouse button injection into the target VRChat window via `xdotool`:
- **Window targeting:** `xdotool search --name <title>` finds the window ID at startup
- **Press:** `xdotool mousedown --window <id> 1`
- **Release:** `xdotool mouseup --window <id> 1`
- **Click:** Press + 50ms hold + release (for cast/hook/collect)
- **Guard:** `is_pressed` flag prevents duplicate press/release events

---

## Overlay System

GTK4 layer-shell overlay positioned over the VRChat window:
- Layer: Overlay (renders above all windows)
- Click-through via empty Cairo input region
- Positioned via `hyprctl clients -j` window geometry + monitor targeting
- Renders: detected shape outlines, position markers, velocity arrows, state info panel, progress gauge, debug pixel strips, network activation diagram
- 16ms refresh timer polling `async-channel` from game loop
- Toggled via "Overlay" button in annotator toolbar (requires "Run" active)

---

## Implementation Status

### Complete (Phases A-C Done)

| Component | Location |
|-----------|----------|
| PipeWire capture (SHM) | `src/capture/pipewire.rs` |
| Grim fallback capture | `src/capture/grim.rs` |
| YOLO detector (ONNX/CUDA) | `src/vision/detector.rs` |
| Vision pipeline coordinator | `src/vision/mod.rs` |
| Quad detection, internal elements | `src/vision/shapes.rs` |
| DLT homography, bar profile sampling | `src/vision/perspective.rs` |
| ROI + motion tracking | `src/vision/tracker.rs` |
| Bite detection | `src/vision/bite.rs` |
| Biquad Butterworth filter | `src/vision/biquad.rs` |
| Layer-shell overlay | `src/overlay/mod.rs` |
| Cairo debug renderer | `src/overlay/renderer.rs` |
| xdotool input client | `src/input.rs` |
| State machine (6 phases) | `src/controller/mod.rs` |
| FishingPhase, VisionSignals, Action re-export | `src/controller/states.rs` |
| Brain trait, Action enum, build_features() | `src/brain/mod.rs` |
| Neural ActorCritic (PPO + DAgger) | `src/brain/neural.rs` |
| Human override detector (evdev) | `src/brain/override_detector.rs` |
| Simulation pre-training (PPO + GA) | `src/brain/simulation.rs` |
| Bar CNN (Candle, training + inference) | `src/trainer/bar_cnn.rs` |
| Configuration (typed enums, PathBuf paths) | `src/config.rs` |
| GameLoop struct + RuntimeHandles | `src/runtime.rs` |
| GTK4 annotator (3-mode: detector/profiler/agent) | `src/annotator/` (10 submodules) |
| YOLO training script | `scripts/train_yolo.py` |
| Entry point + CUDA preloading | `src/main.rs` |

### Phase A: Wire Up Automation -- DONE

Controller, brain, and input client are instantiated in `runtime.rs`. The `GameLoop` struct wires VisionResult through FishingController, calls Brain::decide() during SKILL_CHECK, and sends press/release via InputClient. Shadow mode with human override detection is operational.

### Phase B: Data Recording -- DONE

PPO trajectory buffer in `neural.rs` records (state, action, reward, log_prob, value) tuples during live gameplay. Shadow mode activates on human BTN_LEFT override (evdev), recording human actions as DAgger behavioral cloning targets.

### Phase C: Neural Controller -- DONE

ActorCritic network with PPO training (Candle, safetensors). Simulation pre-training with GA seed + PPO refinement produces a baseline brain. Live PPO updates during gameplay with optional weight freezing.

### Phase D: Polish -- Done

| Task | Status |
|------|--------|
| Bar CNN pipeline (YOLO corners -> profile strip -> CNN positions) | Done |
| Biquad Butterworth smoothing (replaced EMA chains) | Done |
| Simulation pre-training with realistic noise model | Done |
| Profiler labeling workflow in annotator | Done |
| Agent training UI in annotator | Done |
| Improve YOLO model (more data, harder fish) | Ongoing |

---

## File Structure

```
idlefishing/
├── Cargo.toml
├── Cargo.lock
├── PLAN.md                        # This file
├── config.toml                    # Runtime configuration
├── models/
│   ├── detector.onnx              # Trained YOLO pose model
│   └── brains/
│       └── brain.safetensors      # Trained neural brain weights
├── scripts/
│   ├── train_yolo.py              # YOLO training + ONNX export
│   ├── split_dataset.py           # Dataset splitting utility
│   └── requirements.txt           # Python dependencies
├── src/
│   ├── main.rs                    # Entry point, CUDA preloading, launches annotator
│   ├── config.rs                  # Typed config (enums: CaptureBackend, BrainActive,
│   │                              #   AnnotatorMode, ProfilerScalar; PathBuf paths;
│   │                              #   SimulationConfig, NeuralConfig, AnnotatorConfig)
│   ├── runtime.rs                 # GameLoop struct, RuntimeHandles, capture loop,
│   │                              #   vision worker, controller+brain+input wiring
│   ├── input.rs                   # xdotool mouse button injection (press/release/click)
│   ├── annotator/
│   │   ├── mod.rs                 # GTK4 app build_ui, mode dispatch
│   │   ├── types.rs               # Annotation, LabelSidecar, TrainingMode,
│   │   │                          #   ProfilerLabel, DragMode, constants
│   │   ├── utils.rs               # Geometry, file I/O, YOLO conversion, dataset prep
│   │   ├── charts.rs              # TrainingMetrics, ChartScale, draw_chart,
│   │   │                          #   parse_results_csv
│   │   ├── dialogs.rs             # ANSI helpers, poll channels, training progress
│   │   ├── profiler.rs            # Bar profile labeling workflow
│   │   ├── state.rs               # AnnotatorState struct + impl
│   │   ├── drawing.rs             # GTK4 cairo drawing for all three modes
│   │   ├── detector.rs            # YOLO training and data collection dialogs
│   │   └── agent.rs               # Simulation training and model management
│   ├── capture/
│   │   ├── mod.rs                 # FrameSource trait, backend auto-detection
│   │   ├── pipewire.rs            # PipeWire SHM capture via ashpd
│   │   └── grim.rs                # Fallback: grim subprocess capture
│   ├── vision/
│   │   ├── mod.rs                 # Pipeline coordinator, VisionResult,
│   │   │                          #   SkillCheckState (BarState, FishState,
│   │   │                          #   RawPositions, DebugData)
│   │   ├── detector.rs            # YOLO ONNX Runtime inference (CUDA EP)
│   │   ├── shapes.rs              # Quad detection, internal element detection
│   │   ├── perspective.rs         # DLT homography, sample_bar_profile()
│   │   ├── tracker.rs             # ROI tracking, motion estimation
│   │   ├── bite.rs                # Bite detection
│   │   └── biquad.rs              # Butterworth low-pass filter
│   ├── overlay/
│   │   ├── mod.rs                 # Layer-shell window, GTK4 app, channel receiver
│   │   └── renderer.rs            # Cairo debug drawing
│   ├── controller/
│   │   ├── mod.rs                 # FishingController state machine (6 phases)
│   │   └── states.rs              # FishingPhase enum, VisionSignals, re-exports Action
│   ├── brain/
│   │   ├── mod.rs                 # Brain trait, Action enum, SkillCheckInput,
│   │   │                          #   build_features(), AgentLiveData, create_brain()
│   │   ├── neural.rs              # PPO ActorCritic with DAgger, trajectory buffer
│   │   ├── override_detector.rs   # evdev BTN_LEFT human override monitor
│   │   └── simulation.rs          # SimEnvironment, ObservationFilter,
│   │                              #   PPO + GA pre-training (~965 lines)
│   └── trainer/
│       ├── mod.rs                 # Module declarations
│       └── bar_cnn.rs             # Candle CNN model, training, dataset,
│                                  #   augmentation, inference (~82K params)
├── training_data/
│   ├── dataset.yaml               # YOLO dataset config
│   ├── images/{train,val}/        # ~290 annotated screenshots
│   ├── labels/{train,val}/        # YOLO pose .txt labels
│   └── labels_raw/                # JSON sidecar annotations
├── archives/                      # Dataset snapshots
├── runs/                          # Ultralytics training runs + results.csv
└── debug_out/                     # Vision diagnostic images
```

---

## Dependencies (Cargo.toml)

```toml
[features]
ml = ["tch"]

[dependencies]
# Screen capture
ashpd = { version = "0.9", features = ["pipewire"] }
pipewire = "0.8"

# Image processing
image = "0.25"

# Math
nalgebra = "0.33"

# ML (optional - requires libtorch)
tch = { version = "0.17", optional = true }

# CNN training (candle — native Rust, no Python dependency)
candle-core = { version = "0.9", features = ["cuda"] }
candle-nn = "0.9"
safetensors = "0.4"

# YOLO object detection (requires ONNX Runtime)
ort = { version = "2.0.0-rc.11", features = ["cuda"] }
ndarray = "0.16"
ndarray_017 = { package = "ndarray", version = "0.17" }

# Input device (evdev) for human override detection
evdev = "0.12"

# Overlay
gtk4 = "0.9"
gtk4-layer-shell = "0.4"
cairo-rs = "0.20"

# Async
tokio = { version = "1", features = ["full"] }
async-channel = "2"

# Config
toml = "0.8"
serde = { version = "1", features = ["derive"] }

# Logging
tracing = "0.1"
tracing-subscriber = "0.3"

# Error handling
anyhow = "1"

# Random
rand = "0.8"

# Parallel iteration (GA training)
rayon = "1.10"

# Time
chrono = "0.4"

# Serialization
serde_json = "1"

[dev-dependencies]
criterion = "0.5"
```

---

## Success Metrics

| Milestone | Metric | Target | Status |
|-----------|--------|--------|--------|
| Capture | Latency | <20ms per frame | Achieved |
| YOLO detection | mAP50-95 | >0.85 | Achieved (0.893) |
| YOLO inference | Latency | <10ms with CUDA | Achieved |
| Phase A | End-to-end automation | Catches some fish | Done |
| Phase B | Recording pipeline | PPO trajectory buffer | Done |
| Phase C | Neural net controller | PPO + GA pre-training | Done |
| Phase D | Polish and tooling | Complete | Done |
