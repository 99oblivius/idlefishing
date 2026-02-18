# Idle Fishing - Implementation Plan

## Project Overview

Automate a Stardew Valley-style fishing minigame inside VRChat using computer vision and machine learning. The tool captures the screen on Hyprland/Wayland, detects game elements via a YOLO pose model (with classical CV fallback), controls the fishing bar via VRChat's OSC interface, provides a layer-shell debug overlay, and uses a GTK4 annotation/training GUI.

## Technical Foundation

### Technology Stack

- **Language:** Rust (pure Rust CV + YOLO/ONNX inference)
- **Compositor:** Hyprland (wlroots-based, Wayland)
- **GPU:** NVIDIA (CUDA available via ONNX Runtime)
- **Screen Capture:** PipeWire via `ashpd` portal API (SHM buffers); fallback: `grim` subprocess
- **Image Processing:** `image` + `imageproc` + `palette` (color spaces) + `nalgebra` (homography)
- **Object Detection:** YOLOv8-nano-pose via ONNX Runtime with CUDA EP (4-corner keypoint detection)
- **Training:** Ultralytics Python framework (`scripts/train_yolo.py`), trained model exported to ONNX
- **Input:** VRChat OSC (`/input/UseRight` on UDP localhost:9000) via `rosc`
- **Overlay:** GTK4 + `gtk4-layer-shell` + Cairo for debug drawing
- **Annotation:** GTK4 interactive corrector with zoom/pan/corner-drag/edge-drag
- **RL Framework:** `tch-rs` (PyTorch bindings) - optional, for future neural controller
- **Async Runtime:** Tokio (separate thread from GTK4 GLib main loop)

### System Requirements

- Linux with Hyprland compositor
- NVIDIA GPU with CUDA support
- PipeWire running as the video/audio server
- `xdg-desktop-portal-hyprland` (for screencast portal)
- VRChat running with OSC enabled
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
2. **WAITING_FOR_BITE** - Watch for exclamation circle (detected via FRST radial symmetry with Hough circle fallback).
3. **BITE_DETECTED** - Click to hook the fish. Must happen within the bite window.
4. **SKILL_CHECK** - The main minigame. YOLO detects bars + keypoints, perspective correction normalizes positions, brain decides press/release.
5. **CAUGHT** - 3-stage: wait, click to collect, wait, return to IDLE.
6. **LOST** - Fish escaped or timeout. Cooldown then return to IDLE.

**Error Recovery:**
- Timeout in WAITING_FOR_BITE (30s configurable): return to IDLE, re-cast.
- Timeout in BITE_DETECTED (2s): return to IDLE.
- Vision loss during SKILL_CHECK for N frames (10 configurable): transition to LOST.
- Progress reaches 0: transition to LOST.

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
              - Annotator/corrector UI (default command)
              - Overlay window (layer-shell, when Run is active)
              - Training dialog with live plot

Thread 2:     Tokio runtime (multi-threaded)
              - Task A: PipeWire capture loop (blocking thread)
              - Task B: Vision pipeline (dedicated thread with rendezvous channels)
              - Task C: Game loop (stream-driven, wakes on frame changes)
                        Submits frames to vision, collects results,
                        queries window geometry via hyprctl,
                        builds OverlayState, sends to GTK4

Future:       Controller + Brain integration in game loop
              Training thread (std::thread) for neural controller
```

**Communication:**
- GTK4 <-> Tokio: `async-channel` (GTK4 cannot use Tokio channels)
- Between Tokio tasks: `tokio::sync::watch` (latest-frame), rendezvous channels
- Vision worker: dedicated thread with `std::sync::mpsc` rendezvous pair

### Data Flow

```
Screen --> [PipeWire capture] --> RGB Frame (watch channel)
                                       |
                                       v
                              [vision worker thread]
                                       |
                           +-----------+-----------+
                           |                       |
                    [YOLO fast path]      [classical fallback]
                    (ONNX Runtime)        (FRST + Hough + edges
                                           + 4 bar detectors)
                           |                       |
                           +-----------+-----------+
                                       |
                                       v
                              [perspective correction]
                              (DLT homography from keypoints)
                                       |
                                       v
                              [internal element detection]
                              (HSV column scan: bar, dot, progress)
                                       |
                                       v
                                  VisionResult
                                       |
                              [game loop] --> OverlayState --> [GTK4 overlay]
                                       |
                                       v (future)
                              [controller state machine]
                                       |
                                       v (future)
                                  [brain] --> OSC --> VRChat
```

---

## Vision Pipeline

### Detection: YOLO Fast Path (Primary)

A YOLOv8-nano-pose model trained on game screenshots detects three classes with 4-corner keypoints each:
- **Class 0: bite** - exclamation circle indicator
- **Class 1: skillbar** - the wider skill check bar
- **Class 2: progressbar** - the narrower progress gauge

Each detection includes a bounding box + 4 keypoints (TL, TR, BR, BL corners with visibility flags). The keypoints feed directly into the homography computation.

**Model:** `models/detector.onnx` (YOLOv8-nano-pose, exported from Ultralytics)
**Inference:** ONNX Runtime with CUDA EP (exhaustive conv search, TF32, NHWC, conv bias fusion)
**Input:** 640x640 letterboxed RGB

### Detection: Classical Fallback

When YOLO is unavailable or fails, the classical pipeline runs:

1. **Bite detection:** FRST radial symmetry (primary) → brightness blob (secondary) → Hough circle (tertiary)
2. **Bar detection cascade:** Hough line pairs → edge-based contour quads → brightness-based → color-based
3. **Parallel pair matching:** length similarity, parallelism, adjacency, orientation

### Perspective Correction

From the 4 corner keypoints of each bar:
1. Compute 3x3 homography via DLT (Direct Linear Transform) using `nalgebra` SVD
2. Map perspective-distorted corners to canonical upright rectangle
3. Apply same transform to both bars (shared 3D plane)
4. Validate: check area and collinearity constraints

### Internal Element Detection

After perspective correction, within the canonical bar space:
- **Player bar:** HSV column scan for the widest bright region spanning the bar width
- **Fish dot:** Detection by elimination (subtract background and player bar, find remaining blob)
- **Progress fill:** Horizontal boundary detection between filled and unfilled regions

### Motion Tracking

- `MotionEstimator`: EMA-smoothed position, velocity (finite difference), acceleration
- `SkillCheckTracker`: combines ROI tracking + two motion estimators + progress history
- `RoiTracker`: lock/track/loss with configurable padding and loss frame threshold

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

The `collect` command captures training data via evdev mouse buttons:
- Mouse4 (BTN_SIDE): single bite snapshot
- Mouse5 (BTN_EXTRA): 6-frame skillbar sequence over 10 seconds

Also available via the GTK4 "Collect" dialog with Start/Stop toggle.

### Annotation Workflow

The GTK4 annotator (`correct` command, default) provides:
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

### Training Configuration

Training is launched from the GTK4 "Training" dialog or via `python scripts/train_yolo.py`.

**Current augmentation settings** (tuned for HUD elements):
- `mosaic: 0.0` - disabled (stitching breaks HUD context)
- `mixup: 0.0` - disabled (blending breaks HUD context)
- `copy_paste: 0.0` - disabled
- `fliplr: 0.0` / `flipud: 0.0` - disabled (orientation-sensitive)
- `degrees: 15.0` - rotation ±15° (mild)
- `scale: 0.3` - scale jitter ±30%
- `translate: 0.1` - translation ±10%
- `shear: 4.0` - shear ±4°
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

## VRChat OSC Interface

- **Protocol:** UDP to 127.0.0.1:9000
- **Press:** `/input/UseRight` with `Int(1)`
- **Release:** `/input/UseRight` with `Int(0)`
- **Constraint:** Must send `Int(0)` between consecutive `Int(1)` messages (enforced in `OscClient`)

---

## Overlay System

GTK4 layer-shell overlay positioned over the VRChat window:
- Layer: Overlay (renders above all windows)
- Click-through via empty Cairo input region
- Positioned via `hyprctl clients -j` window geometry + monitor targeting
- Renders: detected shape outlines, position markers, velocity arrows, state info panel, progress gauge, debug pixel strips
- 16ms refresh timer polling `async-channel` from game loop
- Toggled via "Overlay" button in annotator toolbar (requires "Run" active)

---

## Current Implementation Status

### Complete

| Component | Status | Location |
|-----------|--------|----------|
| PipeWire capture (SHM) | Done | `src/capture/pipewire.rs` |
| Grim fallback capture | Done | `src/capture/grim.rs` |
| Canny edge detection | Done | `src/vision/edges.rs` |
| Hough Circle Transform | Done | `src/vision/edges.rs` |
| FRST radial symmetry | Done | `src/vision/radial_symmetry.rs` |
| Hough Line Transform | Done | `src/vision/line_detect.rs` |
| Contour/quad detection | Done | `src/vision/shapes.rs` |
| 4 bar-detection approaches | Done | `src/vision/shapes.rs` |
| Parallel pair matching | Done | `src/vision/shapes.rs` |
| Internal element detection | Done | `src/vision/shapes.rs` |
| DLT homography | Done | `src/vision/perspective.rs` |
| ROI + motion tracking | Done | `src/vision/tracker.rs` |
| Bite detection (3 methods) | Done | `src/vision/bite.rs` |
| Color utilities | Done | `src/vision/color.rs` |
| YOLO detector (ONNX/CUDA) | Done | `src/vision/detector.rs` |
| Vision pipeline coordinator | Done | `src/vision/mod.rs` |
| Layer-shell overlay | Done | `src/overlay/mod.rs` |
| Cairo debug renderer | Done | `src/overlay/renderer.rs` |
| OSC client | Done | `src/osc.rs` |
| State machine (6 states) | Done | `src/controller/mod.rs` |
| PID controller | Done | `src/brain/pid.rs` |
| Heuristic controller | Done | `src/brain/heuristic.rs` |
| Brain trait | Done | `src/brain/mod.rs` |
| Replay buffer | Done | `src/trainer/replay_buffer.rs` |
| Reward computation | Done | `src/trainer/reward.rs` |
| Configuration system | Done | `src/config.rs` |
| Runtime / game loop | Done | `src/runtime.rs` |
| Daemon mode (start/stop/status) | Done | `src/runtime.rs` |
| GTK4 annotator | Done | `src/annotator.rs` |
| Training data collection | Done | `src/annotator.rs` + `src/main.rs` |
| YOLO training script | Done | `scripts/train_yolo.py` |
| Training dialog + live plot | Done | `src/annotator.rs` |
| CLI (7 subcommands) | Done | `src/main.rs` |

### Not Yet Connected

| Gap | Description |
|-----|-------------|
| Controller in game loop | `FishingController` exists but is not invoked in `runtime::game_loop()` |
| Brain in game loop | `Brain::decide()` is not called — system detects but does not automate |
| OSC in game loop | `OscClient` is not instantiated in the runtime |

### Stubbed (Not Started)

| Component | Location | Purpose |
|-----------|----------|---------|
| Neural net inference | `src/brain/neural.rs` | Neural network brain via tch-rs |
| Model weight sync | `src/brain/model_sync.rs` | Arc<RwLock> model swapping |
| Human override detection | `src/brain/override_detector.rs` | Mouse click override during skill check |
| Gameplay recorder | `src/trainer/recorder.rs` | Records (state, action, reward) to disk |
| Dataset management | `src/trainer/dataset.rs` | Loads/weights recorded sessions |
| Training thread | `src/trainer/training_thread.rs` | Background RL training |
| Offline training | `src/trainer/train.rs` | Batch training pipeline |

---

## Remaining Phases

### Phase A: Wire Up Automation (Next)

**Goal:** Connect the existing controller, brain, and OSC into the game loop so the bot actually plays.

**Tasks:**

1. **Instantiate controller + brain + OSC in `runtime::game_loop()`**
   - Create `FishingController`, `OscClient`, and the configured `Brain` (heuristic or PID)
   - After receiving `VisionResult`, feed it into `FishingController::update()`
   - During SKILL_CHECK, call `brain.decide()` and send press/release via `OscClient`
   - Map `VisionResult` fields to `VisionSignals` for the controller

2. **State machine integration testing**
   - Run full loop: IDLE → cast → WAITING_FOR_BITE → bite → SKILL_CHECK → brain control
   - Verify state transitions in logs
   - Tune timeouts against real VRChat gameplay

3. **Add brain selection to GUI**
   - The `--brain` CLI flag already exists; wire it into the annotator's "Run" button
   - Show current brain + state in overlay info panel

**Exit criteria:** Bot automatically casts, detects bites, hooks fish, and controls the skill check bar using PID or heuristic brain. Catches at least some fish end-to-end.

### Phase B: Data Recording and Human-in-the-Middle

**Goal:** Record gameplay for future neural network training.

**Tasks:**

1. **Implement `recorder.rs`** - Record `Transition` structs during live gameplay
2. **Implement `dataset.rs`** - Load/weight recorded sessions for training
3. **Implement `override_detector.rs`** - Detect human mouse clicks during skill check
4. **Add observation mode** - Human plays, system records state/action/reward tuples
5. **Add assisted mode** - Brain controls, human can override via mouse

**Exit criteria:** Can record full fishing sessions. Human overrides are detected and flagged. 1000+ transitions accumulated.

### Phase C: Neural Network Controller

**Goal:** Train and deploy a neural network that outperforms PID.

**Tasks:**

1. **Implement `neural.rs`** - Input(7) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid)
2. **Implement `model_sync.rs`** - Arc<RwLock<CModule>> for concurrent read/write
3. **Implement `training_thread.rs`** - Background thread sampling from replay buffer
4. **Implement `train.rs`** - Offline batch training on accumulated data
5. **Live concurrent training** - Training thread improves model during gameplay

**Exit criteria:** Neural net achieves >60% catch rate on easy fish. Model improves during sessions.

### Phase D: Polish

**Goal:** Production-ready tool.

**Tasks:**

1. **Performance profiling** - Ensure <50ms end-to-end latency
2. **Config hot-reload** - Watch config.toml for changes
3. **Improve YOLO model** - More training data, harder fish patterns
4. **PipeWire restore token** - Auto-persist to config.toml (currently logged but not saved)

---

## File Structure

```
idlefishing/
├── Cargo.toml
├── Cargo.lock
├── PLAN.md                        # This file
├── config.toml                    # Runtime configuration
├── models/
│   └── detector.onnx              # Trained YOLO pose model
├── yolov8n-pose.pt                # Base weights for training
├── scripts/
│   ├── train_yolo.py              # YOLO training + ONNX export
│   ├── split_dataset.py           # Dataset splitting utility
│   ├── training_monitor.py        # Standalone training plot (superseded by GUI)
│   └── requirements.txt           # Python dependencies
├── src/
│   ├── main.rs                    # CLI entry point (7 subcommands), GTK4+Tokio init
│   ├── config.rs                  # Configuration loading (serde + toml)
│   ├── runtime.rs                 # Async runtime, game loop, daemon/IPC
│   ├── annotator.rs               # GTK4 annotation corrector + training dialog
│   ├── osc.rs                     # VRChat OSC UDP client
│   ├── capture/
│   │   ├── mod.rs                 # FrameSource trait, backend auto-detection
│   │   ├── pipewire.rs            # PipeWire SHM capture via ashpd
│   │   └── grim.rs                # Fallback: grim subprocess capture
│   ├── vision/
│   │   ├── mod.rs                 # Pipeline coordinator (YOLO fast path + classical)
│   │   ├── detector.rs            # YOLO ONNX Runtime inference (feature-gated)
│   │   ├── edges.rs               # Canny edges, Hough Circle Transform
│   │   ├── shapes.rs              # Quad detection, parallel pairs, 4 bar detectors
│   │   ├── line_detect.rs         # Hough Line Transform + rectangle reconstruction
│   │   ├── radial_symmetry.rs     # FRST bite detection
│   │   ├── perspective.rs         # DLT homography, perspective correction
│   │   ├── tracker.rs             # ROI tracking, EMA motion estimation
│   │   ├── bite.rs                # Bite detection (FRST + blob + Hough)
│   │   └── color.rs               # HSV utilities for disambiguation
│   ├── overlay/
│   │   ├── mod.rs                 # Layer-shell window, GTK4 app, channel receiver
│   │   └── renderer.rs            # Cairo debug drawing
│   ├── controller/
│   │   ├── mod.rs                 # State machine (6 states + transitions)
│   │   └── states.rs              # State/action/signal definitions
│   ├── brain/
│   │   ├── mod.rs                 # Brain trait, Action enum, SkillCheckInput
│   │   ├── pid.rs                 # PID controller with anti-windup
│   │   ├── heuristic.rs           # Simple rule-based baseline
│   │   ├── neural.rs              # [STUB] Neural net inference
│   │   ├── model_sync.rs          # [STUB] Model weight synchronization
│   │   └── override_detector.rs   # [STUB] Human override detection
│   └── trainer/
│       ├── mod.rs                 # Module declarations
│       ├── replay_buffer.rs       # Thread-safe circular buffer
│       ├── reward.rs              # Reward computation
│       ├── recorder.rs            # [STUB] Gameplay recorder
│       ├── dataset.rs             # [STUB] Dataset management
│       ├── training_thread.rs     # [STUB] Background training thread
│       └── train.rs               # [STUB] Offline training pipeline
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
default = ["yolo"]
ml = ["tch"]
yolo = ["ort", "ndarray_017"]

[dependencies]
# Screen capture
ashpd = { version = "0.9", features = ["pipewire"] }
pipewire = "0.8"

# Image processing
image = "0.25"
imageproc = "0.25"
palette = "0.7"

# Math
nalgebra = "0.33"
ndarray = "0.16"

# ML inference (YOLO, default)
ort = { version = "2.0.0-rc.11", features = ["cuda"], optional = true }
ndarray_017 = { package = "ndarray", version = "0.17", optional = true }

# ML training (neural controller, optional)
tch = { version = "0.17", optional = true }

# Input
rosc = "0.10"
evdev = "0.12"

# UI / Overlay
gtk4 = "0.9"
gtk4-layer-shell = "0.4"
cairo-rs = "0.20"

# Async
tokio = { version = "1", features = ["full"] }
async-channel = "2"

# CLI & Config
clap = { version = "4", features = ["derive"] }
toml = "0.8"
serde = { version = "1", features = ["derive"] }
serde_json = "1"

# Logging & Errors
tracing = "0.1"
tracing-subscriber = "0.3"
anyhow = "1"

# Utilities
rand = "0.8"
chrono = "0.4"
libc = "0.2"
bincode = "1"
```

---

## Success Metrics

| Milestone | Metric | Target |
|-----------|--------|--------|
| Capture | Latency | <20ms per frame |
| YOLO detection | mAP50-95 | >0.85 (achieved: 0.893) |
| YOLO inference | Latency | <10ms with CUDA |
| Classical fallback | Detection rate | >80% of frames |
| Phase A | End-to-end automation | Catches some fish |
| Phase A | PID catch rate (easy) | >50% |
| Phase B | Recording pipeline | 1000+ transitions |
| Phase C | Neural net catch rate | >60% easy fish |
| Phase D | End-to-end latency | <50ms |
