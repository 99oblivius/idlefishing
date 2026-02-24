# IdleFishing

A self-contained machine learning case study that automates a fishing minigame's skill-check mechanic. Built as a learning exercise in real-time computer vision, reinforcement learning, and end-to-end ML pipeline design on Linux/Wayland.

> **This is a case study and portfolio project.** No training data, pretrained models, or tuned parameters are included. The repository contains only source code and is not intended for live use.

![Autofishing example](assets/autofishing-example.webp)

## What This Project Explores

The fishing minigame presents a timing-based skill check: a player-controlled bar must track a moving fish dot on a vertical gauge. This project builds the full pipeline from screen pixels to automated input — spanning object detection, signal processing, neural control, and simulation-based training.

### Vision Pipeline

- **YOLO object detection** (via ONNX Runtime + CUDA) locates the skill bar, progress gauge, and bite indicator in each captured frame
- **Perspective correction** de-skews detected quadrilaterals into canonical coordinate space using homography transforms
- **Bar CNN** — a small convolutional network trained on labeled bar profiles — predicts bar, fish, and progress positions from pixel strips
- **Biquad filtering** smooths noisy position readings into stable position/velocity/acceleration estimates
- **ROI tracking** maintains detection continuity across frames with motion estimation

### Brain (Control Policy)

- **Neural brain** with an actor-critic architecture trained via two complementary methods:
  - **Genetic Algorithm (GA)** pre-training in simulation for broad exploration
  - **Proximal Policy Optimization (PPO)** fine-tuning on live gameplay data
- **Heuristic brain** as a baseline — threshold-based logic for comparison
- **Shadow mode** for human demonstration collection (DAgger-style)

### Simulation Environment

A physics simulation models the skill-check mechanic for offline training — configurable gravity, thrust, damping, bounce, fish movement patterns, and observation noise. This enables thousands of training episodes without touching the game.

![Simulation training with GA fitness curves](assets/pre-training.png)

### Integrated Tooling

The entire workflow is driven from a single GTK4 application with three modes:

**Detector Mode** — Annotate bounding boxes on captured frames, manage datasets with train/val splits and augmentation, launch YOLO training with live loss curves, and collect new training frames from a running game session.

| Data Collection | Training Configuration |
|:-:|:-:|
| ![Collector dialog](assets/detector-collector.png) | ![Training dialog](assets/detector-training.png) |

**Profiler Mode** — Label bar/fish scalar positions on warped profile images, train the bar CNN with configurable hyperparameters, and iterate on position estimation accuracy.

![Profiler CNN training](assets/profiler-training.png)

**Agent Mode** — Configure simulation physics, run GA/PPO training with real-time fitness and loss plots, preview agent behavior in simulation, manage multiple model snapshots, and test live with a click-to-fish overlay.

![Agent model manager](assets/agent-profiles.png)

### Runtime

- **PipeWire screen capture** on Wayland via the XDG Desktop Portal — zero-copy frame acquisition at native refresh rate
- **Wayland overlay** rendered with raw `wayland-client` + `wl_subsurface` compositing — transparent detection visualization drawn directly over the game window
- **Async architecture** — Tokio runtime drives the game loop at capture framerate while vision inference runs on a dedicated thread, fully decoupling display rate from CUDA throughput
- **Virtual input** via `uinput` for automated mouse control

## Architecture

```
src/
  main.rs              — entry point, CUDA library preloading
  config.rs            — typed configuration (TOML, enums, PathBuf)
  capture/             — PipeWire screen capture backend
  vision/              — YOLO detector, perspective, bar CNN, biquad, tracking
  brain/               — neural (actor-critic), heuristic, simulation environment
  controller/          — fishing state machine (idle → cast → skill check → collect)
  runtime.rs           — async game loop (GameLoop struct with extracted methods)
  input.rs             — uinput virtual mouse
  overlay/             — Wayland compositor overlay renderer
  trainer/             — bar CNN training pipeline
  annotator/           — GTK4 UI split into 10 submodules:
    types.rs           — data structures and constants
    utils.rs           — geometry, file I/O, dataset preparation
    charts.rs          — training metric visualization
    dialogs.rs         — ANSI terminal rendering, training progress
    profiler.rs        — bar profile labeling workflow
    state.rs           — annotator UI state management
    drawing.rs         — GTK4 cairo drawing for all three modes
    detector.rs        — YOLO training and data collection dialogs
    agent.rs           — simulation training and model management
    mod.rs             — build_ui entry point and mode dispatch
```

## Requirements

- Linux with Wayland (PipeWire for screen capture)
- Rust toolchain
- NVIDIA GPU with CUDA (for ONNX Runtime and Candle)
- Python environment with Ultralytics (for YOLO training)
- GTK4 development libraries

## Disclaimer

This project is a personal learning exercise in applied machine learning and systems programming. It is provided as source code only — **no training data, pretrained model weights, or game-specific parameters are included**. The repository is intended to demonstrate ML pipeline design, not to provide a working automation tool.
