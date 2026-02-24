//! Runtime module: game loop, capture loop, vision worker.
//!
//! Wires together capture -> vision -> controller -> brain -> input into a
//! cohesive game loop.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use image::RgbImage;
use tokio::sync::watch;

use crate::config::Config;
use crate::overlay::{DebugMarker, DebugStrip, DetectedShape, OverlayState};
use crate::vision::{VisionPipeline, VisionResult};
use crate::brain;
use crate::controller::{FishingController, states::{VisionSignals, FishingPhase}};
use crate::input::InputClient;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// A captured profile frame for the profiler labeling pipeline.
pub struct ProfilerCaptureFrame {
    /// 20×256 RGB profile image.
    pub image: image::RgbImage,
    /// Classical detection: player bar top (0=bottom, 1=top), if available.
    pub detected_bar_top: Option<f32>,
    /// Classical detection: player bar bottom (0=bottom, 1=top), if available.
    pub detected_bar_bottom: Option<f32>,
    /// Classical detection: fish dot position (0=bottom, 1=top), if available.
    pub detected_fish: Option<f32>,
}

/// Shared handles passed from the annotator UI to the runtime pipeline.
pub struct RuntimeHandles {
    pub bite_confidence: Arc<AtomicU32>,
    pub bar_confidence: Arc<AtomicU32>,
    pub profiler_capture_flag: Arc<std::sync::atomic::AtomicBool>,
    pub profiler_capture_tx: Arc<std::sync::Mutex<Option<std::sync::mpsc::SyncSender<ProfilerCaptureFrame>>>>,
    pub human_override_rx: Option<std::sync::mpsc::Receiver<bool>>,
    pub pipeline_ready: Arc<std::sync::atomic::AtomicBool>,
    pub agent_live: Arc<std::sync::Mutex<brain::AgentLiveData>>,
}

/// Main async entry point. Runs on the Tokio runtime thread.
pub async fn run_async(
    config: Config,
    overlay_tx: async_channel::Sender<OverlayState>,
    mut shutdown_rx: watch::Receiver<bool>,
    handles: RuntimeHandles,
) -> Result<()> {
    let RuntimeHandles {
        bite_confidence,
        bar_confidence,
        profiler_capture_flag,
        profiler_capture_tx,
        human_override_rx,
        pipeline_ready,
        agent_live,
    } = handles;
    // Start capture (async -- portal negotiation for PipeWire)
    let mut source = crate::capture::create_capture(&config.capture).await?;

    // Frame channel: watch gives latest-frame semantics
    let (frame_tx, frame_rx) = watch::channel(Arc::new(RgbImage::new(1, 1)));

    // Spawn capture loop on a blocking thread
    let capture_shutdown = shutdown_rx.clone();
    tokio::task::spawn_blocking(move || {
        capture_loop(&mut *source, frame_tx, capture_shutdown, 60);
    });

    // Vision worker on a dedicated std::thread with rendezvous channels
    let (vis_req_tx, vis_req_rx) =
        std::sync::mpsc::sync_channel::<(Arc<RgbImage>, Duration)>(1);
    let (vis_res_tx, vis_res_rx) = std::sync::mpsc::sync_channel::<VisionResult>(1);
    let vision_config = config.vision.clone();
    let bite_conf2 = Arc::clone(&bite_confidence);
    let bar_conf2 = Arc::clone(&bar_confidence);
    std::thread::Builder::new()
        .name("vision-worker".into())
        .spawn(move || {
            vision_worker(vision_config, vis_req_rx, vis_res_tx, bite_conf2, bar_conf2);
        })
        .context("Failed to spawn vision worker thread")?;

    // Create brain, controller, and mouse input client (only when brain is active)
    let mut brain = brain::create_brain(&config);
    let mut controller = brain.as_ref().map(|_| FishingController::new(config.controller.clone()));
    let win_title = config.overlay.window_title.clone();
    let mut input_client = if brain.is_some() {
        match InputClient::new(&win_title) {
            Ok(client) => {
                tracing::info!("Input client ready for window \"{}\"", win_title);
                Some(client)
            }
            Err(e) => {
                tracing::error!("Input client failed — automation disabled: {:#}", e);
                None
            }
        }
    } else {
        None
    };

    // Signal that all components are initialized
    pipeline_ready.store(true, std::sync::atomic::Ordering::Release);
    tracing::info!("Pipeline ready: capture, vision, brain, input all initialized");

    // Run the game loop
    GameLoop::new(
        config,
        frame_rx,
        vis_req_tx,
        vis_res_rx,
        overlay_tx,
        &mut shutdown_rx,
        profiler_capture_flag,
        profiler_capture_tx,
        &mut brain,
        &mut controller,
        &mut input_client,
        human_override_rx,
        agent_live,
    )
    .run()
    .await
}

// ---------------------------------------------------------------------------
// Capture loop (runs on a blocking thread)
// ---------------------------------------------------------------------------

fn capture_loop(
    source: &mut dyn crate::capture::FrameSource,
    frame_tx: watch::Sender<Arc<RgbImage>>,
    shutdown: watch::Receiver<bool>,
    _target_fps: u32,
) {
    // No rate limiting — PipeWire delivers frames at the stream's native
    // rate, and the game loop wakes on frame_rx.changed() so it naturally
    // runs at whatever the source provides.
    loop {
        if *shutdown.borrow() {
            // Signal the capture backend to unblock any pending next_frame().
            source.signal_shutdown();
            break;
        }

        match source.next_frame() {
            Ok(frame) => {
                let _ = frame_tx.send(Arc::new(frame));
            }
            Err(e) => {
                // Check if this error is due to shutdown.
                if *shutdown.borrow() {
                    break;
                }
                tracing::error!("Capture error: {:#}", e);
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
        }
    }

    tracing::info!("Capture loop exited");
}

// ---------------------------------------------------------------------------
// Vision worker (dedicated std::thread)
// ---------------------------------------------------------------------------

fn vision_worker(
    config: crate::config::VisionConfig,
    rx: std::sync::mpsc::Receiver<(Arc<RgbImage>, Duration)>,
    tx: std::sync::mpsc::SyncSender<VisionResult>,
    bite_confidence: Arc<AtomicU32>,
    bar_confidence: Arc<AtomicU32>,
) {
    let mut pipeline = VisionPipeline::new(config.clone());
    let mut last_bite_bits = bite_confidence.load(Ordering::Relaxed);
    let mut last_bar_bits = bar_confidence.load(Ordering::Relaxed);
    while let Ok((frame, timestamp)) = rx.recv() {
        let bite_bits = bite_confidence.load(Ordering::Relaxed);
        if bite_bits != last_bite_bits {
            pipeline.set_bite_confidence(f32::from_bits(bite_bits));
            last_bite_bits = bite_bits;
        }
        let bar_bits = bar_confidence.load(Ordering::Relaxed);
        if bar_bits != last_bar_bits {
            pipeline.set_bar_confidence(f32::from_bits(bar_bits));
            last_bar_bits = bar_bits;
        }
        let result = pipeline.process_frame(&frame, timestamp);
        if tx.send(result).is_err() {
            break;
        }
    }
    tracing::info!("Vision worker exited");
}

// ---------------------------------------------------------------------------
// Game loop
// ---------------------------------------------------------------------------

/// Holds all game loop state, enabling method extraction for readability.
struct GameLoop<'a> {
    // -- Channels & shared state --
    _config: Config,
    frame_rx: watch::Receiver<Arc<RgbImage>>,
    vis_req_tx: std::sync::mpsc::SyncSender<(Arc<RgbImage>, Duration)>,
    vis_res_rx: std::sync::mpsc::Receiver<VisionResult>,
    overlay_tx: async_channel::Sender<OverlayState>,
    shutdown_rx: &'a mut watch::Receiver<bool>,
    profiler_capture_flag: Arc<std::sync::atomic::AtomicBool>,
    profiler_capture_tx: Arc<std::sync::Mutex<Option<std::sync::mpsc::SyncSender<ProfilerCaptureFrame>>>>,
    brain: &'a mut Option<Box<dyn brain::Brain>>,
    controller: &'a mut Option<FishingController>,
    input_client: &'a mut Option<InputClient>,
    human_override_rx: Option<std::sync::mpsc::Receiver<bool>>,
    agent_live: Arc<std::sync::Mutex<brain::AgentLiveData>>,

    // -- Loop-local state --
    start_time: Instant,
    window_title: String,
    frame_count: u64,
    fps_timer: Instant,
    fps_count: u32,
    current_fps: f32,
    last_geom_query: Instant,
    window_geom: Option<WindowGeometry>,
    human_pressing: bool,
    last_vision: Option<VisionResult>,
    vision_frame: Option<Arc<RgbImage>>,
    pending_vision_frame: Option<Arc<RgbImage>>,
}

impl<'a> GameLoop<'a> {
    fn new(
        config: Config,
        frame_rx: watch::Receiver<Arc<RgbImage>>,
        vis_req_tx: std::sync::mpsc::SyncSender<(Arc<RgbImage>, Duration)>,
        vis_res_rx: std::sync::mpsc::Receiver<VisionResult>,
        overlay_tx: async_channel::Sender<OverlayState>,
        shutdown_rx: &'a mut watch::Receiver<bool>,
        profiler_capture_flag: Arc<std::sync::atomic::AtomicBool>,
        profiler_capture_tx: Arc<std::sync::Mutex<Option<std::sync::mpsc::SyncSender<ProfilerCaptureFrame>>>>,
        brain: &'a mut Option<Box<dyn brain::Brain>>,
        controller: &'a mut Option<FishingController>,
        input_client: &'a mut Option<InputClient>,
        human_override_rx: Option<std::sync::mpsc::Receiver<bool>>,
        agent_live: Arc<std::sync::Mutex<brain::AgentLiveData>>,
    ) -> Self {
        let window_title = config.overlay.window_title.clone();
        Self {
            _config: config,
            frame_rx,
            vis_req_tx,
            vis_res_rx,
            overlay_tx,
            shutdown_rx,
            profiler_capture_flag,
            profiler_capture_tx,
            brain,
            controller,
            input_client,
            human_override_rx,
            agent_live,
            start_time: Instant::now(),
            window_title,
            frame_count: 0,
            fps_timer: Instant::now(),
            fps_count: 0,
            current_fps: 0.0,
            last_geom_query: Instant::now() - Duration::from_secs(1),
            window_geom: None,
            human_pressing: false,
            last_vision: None,
            vision_frame: None,
            pending_vision_frame: None,
        }
    }

    /// Acquire the latest frame from the capture stream.
    fn acquire_frame(&mut self) -> (Arc<RgbImage>, Duration) {
        let frame = self.frame_rx.borrow_and_update().clone();
        let timestamp = self.start_time.elapsed();
        self.frame_count += 1;
        (frame, timestamp)
    }

    /// Submit a frame to the vision worker (non-blocking, drops if busy).
    /// Returns `false` if the channel is disconnected.
    fn dispatch_vision(&mut self, frame: &Arc<RgbImage>, timestamp: Duration) -> bool {
        match self.vis_req_tx.try_send((frame.clone(), timestamp)) {
            Ok(()) => {
                self.pending_vision_frame = Some(frame.clone());
            }
            Err(std::sync::mpsc::TrySendError::Full(_)) => {} // worker busy, skip
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                tracing::error!("Vision request channel closed");
                return false;
            }
        }

        // Drain all pending results, keep the freshest one.
        loop {
            match self.vis_res_rx.try_recv() {
                Ok(result) => {
                    self.last_vision = Some(result);
                    self.vision_frame = self.pending_vision_frame.take();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::error!("Vision worker channel closed");
                    break;
                }
            }
        }
        true
    }

    /// Query window geometry (throttled to every ~500ms).
    fn update_window_geometry(&mut self) {
        if self.last_geom_query.elapsed() >= Duration::from_millis(500) {
            self.window_geom = query_game_window(&self.window_title);
            self.last_geom_query = Instant::now();
        }
    }

    /// Update FPS counter and log status once per second.
    fn update_fps(&mut self, frame: &Arc<RgbImage>, vision_result: &VisionResult) {
        self.fps_count += 1;
        let fps_elapsed = self.fps_timer.elapsed();
        if fps_elapsed >= Duration::from_secs(1) {
            self.current_fps = self.fps_count as f32 / fps_elapsed.as_secs_f32();
            self.fps_count = 0;
            self.fps_timer = Instant::now();

            let (gx, gy, gw, gh) = if let Some(ref g) = self.window_geom {
                (g.x, g.y, g.w as i32, g.h as i32)
            } else {
                (0, 0, 0, 0)
            };
            tracing::debug!(
                fps = format!("{:.1}", self.current_fps),
                frame = format!("{}x{}", frame.width(), frame.height()),
                window = format!("{}x{}+{}+{}", gw, gh, gx, gy),
                bite = vision_result.bite_detected,
                bars = vision_result.bar_pair.is_some(),
                inference_ms = format!("{:.1}", vision_result.inference_ms),
                cuda = vision_result.cuda_active,
                vision_ms = format!("{:.1}", vision_result.processing_time.as_secs_f64() * 1000.0),
                "Status"
            );
        }
    }

    /// Sample bar profile images for the profiler labeling pipeline (throttled ~6 FPS).
    fn maybe_capture_profiler(&self, vision_result: &VisionResult, timestamp: Duration) {
        if !self.profiler_capture_flag.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if let (Some(ref pair), Some(ref vframe)) = (&vision_result.bar_pair, &self.vision_frame) {
            static LAST_PROFILER_CAPTURE: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let now_ms = timestamp.as_millis() as u64;
            let last_ms = LAST_PROFILER_CAPTURE.load(std::sync::atomic::Ordering::Relaxed);
            if now_ms.saturating_sub(last_ms) >= 166 {
                LAST_PROFILER_CAPTURE.store(now_ms, std::sync::atomic::Ordering::Relaxed);

                let corners = &pair.skill_bar.corners;
                let corners_arr = [corners[0], corners[1], corners[2], corners[3]];
                let profile_img = crate::vision::perspective::sample_bar_profile_rgb(
                    vframe, &corners_arr, 20, 256,
                );

                let (det_bar_top, det_bar_bottom, det_fish) =
                    if let Some(ref sc) = vision_result.skill_check {
                        (Some(sc.bar.top), Some(sc.bar.bottom), Some(sc.fish.position))
                    } else {
                        (None, None, None)
                    };

                let capture_frame = ProfilerCaptureFrame {
                    image: profile_img,
                    detected_bar_top: det_bar_top,
                    detected_bar_bottom: det_bar_bottom,
                    detected_fish: det_fish,
                };

                if let Ok(guard) = self.profiler_capture_tx.lock() {
                    if let Some(ref tx) = *guard {
                        let _ = tx.try_send(capture_frame);
                    }
                }
            }
        }
    }

    /// Drain human override channel (fish button clicks).
    fn drain_human_override(&mut self) {
        if let Some(ref rx) = self.human_override_rx {
            while let Ok(pressed) = rx.try_recv() {
                self.human_pressing = pressed;
            }
        }
    }

    /// Run the automation tick: controller state machine + brain + human override dispatch.
    /// Returns (ctrl_phase_str, brain_name_str, brain_action_str, brain_debug_info).
    fn tick_automation(
        &mut self,
        vision_result: &VisionResult,
    ) -> (String, String, String, Option<brain::BrainDebugInfo>) {
        let mut ctrl_phase_str = String::new();
        let mut brain_name_str = String::new();
        let mut brain_action_str = String::new();
        let mut brain_debug_info: Option<brain::BrainDebugInfo> = None;

        if let Some(ref mut ctrl) = self.controller {
            let signals = VisionSignals {
                bite_detected: vision_result.bite_detected,
                skill_check_active: vision_result.skill_check.is_some(),
                progress: vision_result.skill_check.as_ref().map(|sc| sc.progress),
            };

            let prev_phase = ctrl.phase();
            let ctrl_action = ctrl.update(&signals);
            let cur_phase = ctrl.phase();
            ctrl_phase_str = cur_phase.to_string();

            let mut ctrl_override = false;
            if let Some(action) = ctrl_action {
                let in_shadow = self.brain.as_ref().map_or(false, |b| b.is_shadow());
                if cur_phase == FishingPhase::SkillCheck && in_shadow {
                    tracing::debug!("Shadow mode: skipping controller action {:?}", action);
                } else if let Some(ref mut client) = self.input_client {
                    tracing::debug!(phase = %cur_phase, ?action, "Controller action");
                    match action {
                        crate::brain::Action::Press => {
                            if cur_phase == FishingPhase::SkillCheck {
                                if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                            } else {
                                if let Err(e) = client.click() { tracing::warn!("click failed: {:#}", e); }
                            }
                        }
                        crate::brain::Action::Release => {
                            if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        }
                    }
                    if cur_phase == FishingPhase::SkillCheck {
                        ctrl_override = true;
                    }
                } else {
                    tracing::warn!(phase = %cur_phase, ?action, "No input client — action dropped");
                }
            }

            if cur_phase != FishingPhase::SkillCheck {
                if self.human_override_rx.is_some() {
                    if self.human_pressing {
                        if let Some(ref mut client) = self.input_client {
                            if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                        }
                    } else {
                        if let Some(ref mut client) = self.input_client {
                            if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        }
                    }
                }
            }

            if cur_phase == FishingPhase::SkillCheck {
                if let Some(ref sc) = vision_result.skill_check {
                    if let Some(ref mut br) = self.brain {
                        if self.human_override_rx.is_some() {
                            br.notify_human_input(self.human_pressing);
                        }

                        brain_name_str = br.name().to_string();

                        let input = brain::SkillCheckInput {
                            bar_top: sc.bar.top,
                            bar_position: sc.bar.position,
                            bar_bottom: sc.bar.bottom,
                            bar_velocity: sc.bar.velocity,
                            bar_acceleration: sc.bar.acceleration,
                            dot_position: sc.fish.position,
                            dot_velocity: sc.fish.velocity,
                            dot_acceleration: sc.fish.acceleration,
                            progress: sc.progress,
                        };

                        let action = br.decide(&input);
                        brain_action_str = format!("{:?}", action);
                        brain_debug_info = br.debug_info();

                        if !ctrl_override {
                            if br.is_shadow() {
                                if let Some(ref mut client) = self.input_client {
                                    if self.human_pressing {
                                        if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                                    } else {
                                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                                    }
                                }
                            } else {
                                if let Some(ref mut client) = self.input_client {
                                    match action {
                                        brain::Action::Press => { if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); } }
                                        brain::Action::Release => { if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); } }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if prev_phase == FishingPhase::SkillCheck && cur_phase != FishingPhase::SkillCheck {
                let was_shadow = self.brain.as_ref().map_or(false, |b| b.is_shadow());

                if let Some(ref mut client) = self.input_client {
                    if client.is_pressed() {
                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        if !was_shadow && cur_phase == FishingPhase::Lost {
                            ctrl.notify_release_cast();
                        }
                    }
                }

                if let Some(ref mut br) = self.brain {
                    br.end_round();
                }

                self.human_pressing = false;
            }
        } else {
            if self.human_override_rx.is_some() {
                if let Some(ref mut client) = self.input_client {
                    if self.human_pressing {
                        if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                    } else {
                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                    }
                }
            }
        }

        (ctrl_phase_str, brain_name_str, brain_action_str, brain_debug_info)
    }

    /// Write the agent live data snapshot for the annotator UI.
    fn update_agent_live(
        &self,
        vision_result: &VisionResult,
        ctrl_phase_str: &str,
        brain_action_str: &str,
        brain_debug_info: &Option<brain::BrainDebugInfo>,
    ) {
        if let Ok(mut live) = self.agent_live.lock() {
            live.fps = self.current_fps;
            live.inference_ms = vision_result.inference_ms;
            live.controller_phase = ctrl_phase_str.to_string();
            if let Some(ref sc) = vision_result.skill_check {
                live.bar_position = sc.bar.position;
                live.bar_top = sc.bar.top;
                live.bar_bottom = sc.bar.bottom;
                live.bar_velocity = sc.bar.velocity;
                live.bar_acceleration = sc.bar.acceleration;
                live.fish_position = sc.fish.position;
                live.fish_velocity = sc.fish.velocity;
                live.fish_acceleration = sc.fish.acceleration;
                live.progress = sc.progress;
                live.brain_prob = brain_debug_info.as_ref().map_or(0.0, |d| d.prob);
                live.action_pressing = brain_action_str == "Press";
                live.raw_bar_position = sc.raw.bar_position;
                live.raw_bar_top = sc.raw.bar_top;
                live.raw_bar_bottom = sc.raw.bar_bottom;
                live.raw_dot_position = sc.raw.dot_position;
            }
        }
    }

    /// Build and send the overlay state (non-blocking).
    fn send_overlay(
        &self,
        vision_result: &VisionResult,
        frame: &Arc<RgbImage>,
        ctrl_phase_str: String,
        brain_name_str: String,
        brain_action_str: String,
        brain_debug_info: Option<brain::BrainDebugInfo>,
    ) {
        let phase = if !ctrl_phase_str.is_empty() {
            ctrl_phase_str.clone()
        } else if vision_result.skill_check.is_some() {
            "bars found".to_string()
        } else if vision_result.bite_detected {
            "bite found".to_string()
        } else {
            "detecting".to_string()
        };

        let mut overlay_state = build_overlay_state(
            vision_result,
            &phase,
            self.current_fps,
            frame,
            self.window_geom.as_ref(),
        );
        overlay_state.controller_phase = ctrl_phase_str;
        overlay_state.brain_name = brain_name_str;
        overlay_state.brain_action = brain_action_str;
        overlay_state.brain_debug = brain_debug_info;
        let _ = self.overlay_tx.try_send(overlay_state);
    }

    /// Main loop: orchestrates frame acquisition, vision, automation, and overlay.
    async fn run(&mut self) -> Result<()> {
        // Mark initial values as seen so that changed() only fires on actual updates.
        let _ = self.shutdown_rx.borrow_and_update();
        let _ = self.frame_rx.borrow_and_update();

        tracing::debug!("Game loop started (stream-driven)");

        loop {
            tokio::select! {
                result = self.frame_rx.changed() => {
                    if result.is_err() {
                        break;
                    }
                },
                result = self.shutdown_rx.changed() => {
                    if result.is_err() || *self.shutdown_rx.borrow_and_update() {
                        break;
                    }
                },
            }

            if *self.shutdown_rx.borrow() {
                break;
            }

            let (frame, timestamp) = self.acquire_frame();

            if !self.dispatch_vision(&frame, timestamp) {
                break;
            }

            // Clone the latest vision result to avoid borrowing self immutably
            // across mutable method calls.
            let vision_result = self.last_vision.clone().unwrap_or_default();

            self.update_window_geometry();
            self.update_fps(&frame, &vision_result);
            self.maybe_capture_profiler(&vision_result, timestamp);
            self.drain_human_override();

            let (ctrl_phase_str, brain_name_str, brain_action_str, brain_debug_info) =
                self.tick_automation(&vision_result);

            self.update_agent_live(&vision_result, &ctrl_phase_str, &brain_action_str, &brain_debug_info);
            self.send_overlay(&vision_result, &frame, ctrl_phase_str, brain_name_str, brain_action_str, brain_debug_info);
        }

        tracing::info!("Game loop shutting down");
        tracing::info!(frames = self.frame_count, "Final statistics");

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Window geometry tracking
// ---------------------------------------------------------------------------

/// Screen position and size of the game window.
struct WindowGeometry {
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    monitor_name: Option<String>,
}

/// Public wrapper: returns (x, y, w, h, monitor_name) for the game window.
pub fn query_game_window_pub(title_substr: &str) -> Option<(i32, i32, i32, i32, Option<String>)> {
    let g = query_game_window(title_substr)?;
    Some((g.x, g.y, g.w as i32, g.h as i32, g.monitor_name))
}

/// Query the game window's screen geometry via `hyprctl clients -j`.
///
/// Finds the first client whose title contains `title_substr` and extracts
/// its `"at"` and `"size"` fields. Returns `None` if hyprctl is unavailable
/// or the window isn't found.
fn query_game_window(title_substr: &str) -> Option<WindowGeometry> {
    let output = std::process::Command::new("hyprctl")
        .args(["clients", "-j"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let clients = json.as_array()?;

    for client in clients {
        let title = client.get("title")?.as_str()?;
        if !title.contains(title_substr) {
            continue;
        }

        let at = client.get("at")?.as_array()?;
        let size = client.get("size")?.as_array()?;
        let monitor_id = client.get("monitor").and_then(|v| v.as_i64());

        let global_x = at.first()?.as_i64()? as i32;
        let global_y = at.get(1)?.as_i64()? as i32;

        // Query monitor info to get output name and convert to local coords
        let (monitor_name, mon_x, mon_y) = if let Some(mon_id) = monitor_id {
            query_monitor_info(mon_id).unwrap_or((None, 0, 0))
        } else {
            (None, 0, 0)
        };

        return Some(WindowGeometry {
            x: global_x - mon_x,
            y: global_y - mon_y,
            w: size.first()?.as_i64()? as u32,
            h: size.get(1)?.as_i64()? as u32,
            monitor_name,
        });
    }

    None
}

/// Query hyprctl for monitor info: returns (output_name, origin_x, origin_y).
fn query_monitor_info(monitor_id: i64) -> Option<(Option<String>, i32, i32)> {
    let output = std::process::Command::new("hyprctl")
        .args(["monitors", "-j"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let monitors = json.as_array()?;

    for mon in monitors {
        if mon.get("id").and_then(|v| v.as_i64()) == Some(monitor_id) {
            let name = mon.get("name").and_then(|v| v.as_str()).map(|s| s.to_string());
            let x = mon.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let y = mon.get("y").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            return Some((name, x, y));
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn build_overlay_state(
    vision: &VisionResult,
    phase: &str,
    fps: f32,
    frame: &Arc<RgbImage>,
    geom: Option<&WindowGeometry>,
) -> OverlayState {
    let sc = vision.skill_check.as_ref();

    // -- Build detected shapes for the overlay --------------------------------
    let mut shapes = Vec::new();

    // Bite circle: approximate with 32-vertex polygon
    if let Some(ref bite) = vision.bite {
        let cx = bite.center_x as f64;
        let cy = bite.center_y as f64;
        let r = bite.radius as f64;
        let n = 32;
        let vertices: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                (cx + r * angle.cos(), cy + r * angle.sin())
            })
            .collect();
        shapes.push(DetectedShape {
            vertices,
            color: (0.0, 1.0, 1.0, 0.9),
            label: Some(format!("bite {:.2}", bite.confidence)),
        });
    }

    // Skill bar and progress bar outlines from bar pair corners
    if let Some(ref pair) = vision.bar_pair {
        let skill_verts: Vec<(f64, f64)> = pair
            .skill_bar
            .corners
            .iter()
            .map(|p| (p.x as f64, p.y as f64))
            .collect();
        shapes.push(DetectedShape {
            vertices: skill_verts,
            color: (1.0, 0.3, 0.3, 0.9),
            label: Some(match pair.skill_confidence {
                Some(c) => format!("skill {:.2}", c),
                None => "skill".into(),
            }),
        });

        let progress_verts: Vec<(f64, f64)> = pair
            .progress_bar
            .corners
            .iter()
            .map(|p| (p.x as f64, p.y as f64))
            .collect();
        shapes.push(DetectedShape {
            vertices: progress_verts,
            color: (0.1, 0.9, 0.3, 0.9),
            label: Some(match pair.progress_confidence {
                Some(c) => format!("progress {:.2}", c),
                None => "progress".into(),
            }),
        });
    }

    // -- Debug: horizontal lines at gauge limits within bars -------------------
    //
    // For each bar, interpolate a horizontal line at normalized position `t`
    // (0.0 = bottom, 1.0 = top) across the full width of the quad.
    // Corners: [TL, TR, BR, BL]
    //   left edge:  BL → TL (t=0 → t=1)
    //   right edge: BR → TR (t=0 → t=1)
    let bar_hline = |corners: &[nalgebra::Point2<f32>; 4], t: f32| -> Vec<(f64, f64)> {
        let lx = corners[3].x as f64 + (corners[0].x - corners[3].x) as f64 * t as f64;
        let ly = corners[3].y as f64 + (corners[0].y - corners[3].y) as f64 * t as f64;
        let rx = corners[2].x as f64 + (corners[1].x - corners[2].x) as f64 * t as f64;
        let ry = corners[2].y as f64 + (corners[1].y - corners[2].y) as f64 * t as f64;
        vec![(lx, ly), (rx, ry)]
    };

    if let (Some(ref pair), Some(ref sc_state)) = (&vision.bar_pair, &vision.skill_check) {
        let sk = &pair.skill_bar.corners;

        // Gauge top & bottom (cyan)
        shapes.push(DetectedShape {
            vertices: bar_hline(sk, 0.0),
            color: (0.0, 1.0, 1.0, 0.7),
            label: None,
        });
        shapes.push(DetectedShape {
            vertices: bar_hline(sk, 1.0),
            color: (0.0, 1.0, 1.0, 0.7),
            label: None,
        });

        // Player bar center (white line)
        shapes.push(DetectedShape {
            vertices: bar_hline(sk, sc_state.bar.position),
            color: (1.0, 1.0, 1.0, 0.9),
            label: None,
        });

        // Fish dot (red line)
        shapes.push(DetectedShape {
            vertices: bar_hline(sk, sc_state.fish.position),
            color: (1.0, 0.2, 0.2, 0.9),
            label: None,
        });

        // Progress bar debug lines
        let pg = &pair.progress_bar.corners;

        // Gauge top & bottom (cyan)
        shapes.push(DetectedShape {
            vertices: bar_hline(pg, 0.0),
            color: (0.0, 1.0, 1.0, 0.7),
            label: None,
        });
        shapes.push(DetectedShape {
            vertices: bar_hline(pg, 1.0),
            color: (0.0, 1.0, 1.0, 0.7),
            label: None,
        });

        // Fill boundary (green line at the progress level)
        if sc_state.progress > 0.0 && sc_state.progress < 1.0 {
            shapes.push(DetectedShape {
                vertices: bar_hline(pg, sc_state.progress),
                color: (0.1, 1.0, 0.3, 0.9),
                label: Some(format!("{:.0}%", sc_state.progress * 100.0)),
            });
        }
    }

    let (wx, wy, ww, wh, monitor_name) = if let Some(g) = geom {
        (g.x as f64, g.y as f64, g.w as f64, g.h as f64, g.monitor_name.clone())
    } else {
        (0.0, 0.0, 0.0, 0.0, None)
    };

    // -- Build debug column strips from skill check state ---------------------
    let debug_strips = if let Some(ref sc_state) = vision.skill_check {
        let mut strips = Vec::new();

        // Skill bar strip
        if !sc_state.debug.skill_strip.is_empty() {
            let mut markers = vec![
                DebugMarker {
                    row: sc_state.debug.skill_bar_top_row,
                    color: (1.0, 1.0, 1.0, 0.9),
                    label: Some("bt".into()),
                },
                DebugMarker {
                    row: sc_state.debug.skill_bar_bottom_row,
                    color: (1.0, 1.0, 1.0, 0.9),
                    label: Some("bb".into()),
                },
                DebugMarker {
                    row: sc_state.debug.skill_dot_row,
                    color: (1.0, 0.2, 1.0, 0.9),
                    label: Some("fish".into()),
                },
            ];
            markers.sort_by_key(|m| m.row);

            let skill_grid = if sc_state.debug.skill_grid.is_empty() {
                None
            } else {
                Some(sc_state.debug.skill_grid.clone())
            };

            strips.push(DebugStrip {
                label: "skill".into(),
                pixels: sc_state.debug.skill_strip.clone(),
                secondary_pixels: None,
                pixel_grid: skill_grid,
                markers,
            });
        }

        // Progress bar strip with green classification mask side-by-side
        if !sc_state.debug.progress_strip.is_empty() {
            let mut markers = vec![
                DebugMarker {
                    row: sc_state.debug.progress_gauge_top,
                    color: (0.0, 1.0, 1.0, 0.9),
                    label: Some("gt".into()),
                },
                DebugMarker {
                    row: sc_state.debug.progress_gauge_bottom,
                    color: (0.0, 1.0, 1.0, 0.9),
                    label: Some("gb".into()),
                },
                DebugMarker {
                    row: sc_state.debug.progress_fill_row,
                    color: (0.1, 1.0, 0.3, 0.9),
                    label: Some(format!("{:.0}%", sc_state.progress * 100.0)),
                },
            ];
            markers.sort_by_key(|m| m.row);

            let secondary = if sc_state.debug.progress_green_mask.is_empty() {
                None
            } else {
                Some(sc_state.debug.progress_green_mask.clone())
            };

            strips.push(DebugStrip {
                label: "prog".into(),
                pixels: sc_state.debug.progress_strip.clone(),
                secondary_pixels: secondary,
                pixel_grid: None,
                markers,
            });
        }

        strips
    } else {
        Vec::new()
    };

    OverlayState {
        frame: Some(Arc::clone(frame)),
        phase: phase.to_string(),
        progress: sc.map(|s| s.progress).unwrap_or(0.0),
        fps,
        window_x: wx,
        window_y: wy,
        window_w: ww,
        window_h: wh,
        monitor_name,
        inference_ms: vision.inference_ms,
        cuda_active: vision.cuda_active,
        shapes,
        debug_strips,
        controller_phase: String::new(),
        brain_name: String::new(),
        brain_action: String::new(),
        brain_debug: None,
    }
}

