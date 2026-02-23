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
    game_loop(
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

async fn game_loop(
    config: Config,
    frame_rx: watch::Receiver<Arc<RgbImage>>,
    vis_req_tx: std::sync::mpsc::SyncSender<(Arc<RgbImage>, Duration)>,
    vis_res_rx: std::sync::mpsc::Receiver<VisionResult>,
    overlay_tx: async_channel::Sender<OverlayState>,
    shutdown_rx: &mut watch::Receiver<bool>,
    profiler_capture_flag: Arc<std::sync::atomic::AtomicBool>,
    profiler_capture_tx: Arc<std::sync::Mutex<Option<std::sync::mpsc::SyncSender<ProfilerCaptureFrame>>>>,
    brain: &mut Option<Box<dyn brain::Brain>>,
    controller: &mut Option<FishingController>,
    input_client: &mut Option<InputClient>,
    human_override_rx: Option<std::sync::mpsc::Receiver<bool>>,
    agent_live: Arc<std::sync::Mutex<brain::AgentLiveData>>,
) -> Result<()> {
    let start_time = Instant::now();

    let window_title = config.overlay.window_title.clone();
    let mut frame_rx = frame_rx;
    let mut frame_count: u64 = 0;
    let mut fps_timer = Instant::now();
    let mut fps_count: u32 = 0;
    let mut current_fps: f32 = 0.0;

    // Window geometry tracking (throttled to ~2Hz)
    let mut last_geom_query = Instant::now() - Duration::from_secs(1);
    let mut window_geom: Option<WindowGeometry> = None;

    // Human override state: tracked locally, dispatched per-phase
    let mut human_pressing = false;

    tracing::debug!("Game loop started (stream-driven)");

    // Last vision result — reused when a new result isn't ready yet.
    // This decouples the display/overlay rate from the inference rate:
    // frames render at PipeWire speed, vision updates whenever CUDA finishes.
    let mut last_vision: Option<VisionResult> = None;

    // The frame that was last successfully submitted to the vision worker.
    // When a vision result arrives, this is the frame it was computed from.
    // Used for profiler capture so corners and pixels are in sync.
    let mut vision_frame: Option<Arc<RgbImage>> = None;
    let mut pending_vision_frame: Option<Arc<RgbImage>> = None;

    // Mark initial values as seen so that changed() only fires on actual updates.
    // Without this, changed() returns immediately every iteration (causing 1000+ fps).
    let _ = shutdown_rx.borrow_and_update();
    let _ = frame_rx.borrow_and_update();

    loop {
        // Wait for a new frame from the capture stream OR a shutdown signal.
        // This makes the game loop run at exactly the PipeWire stream rate.
        tokio::select! {
            result = frame_rx.changed() => {
                if result.is_err() {
                    break; // channel closed
                }
            },
            result = shutdown_rx.changed() => {
                if result.is_err() || *shutdown_rx.borrow_and_update() {
                    break;
                }
            },
        }

        if *shutdown_rx.borrow() {
            break;
        }

        // 1. Get latest frame
        let frame = frame_rx.borrow_and_update().clone();
        let timestamp = start_time.elapsed();
        frame_count += 1;

        // 2. Submit frame to vision worker (non-blocking).
        //    If the worker is still busy, the frame is dropped (try_send Full).
        match vis_req_tx.try_send((frame.clone(), timestamp)) {
            Ok(()) => {
                // Track which frame the worker is processing
                pending_vision_frame = Some(frame.clone());
            }
            Err(std::sync::mpsc::TrySendError::Full(_)) => {} // worker busy, skip
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                tracing::error!("Vision request channel closed");
                break;
            }
        }

        // 3. Collect latest vision result (non-blocking).
        //    Drain all pending results, keep the freshest one.
        loop {
            match vis_res_rx.try_recv() {
                Ok(result) => {
                    last_vision = Some(result);
                    // This result was computed from the pending frame
                    vision_frame = pending_vision_frame.take();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::error!("Vision worker channel closed");
                    break;
                }
            }
        }

        // Use latest vision result, or a default if vision hasn't produced one yet.
        // The controller must still run (cast/hook/collect don't need vision).
        let empty_vision = VisionResult::default();
        let vision_result = last_vision.as_ref().unwrap_or(&empty_vision);

        // 4. Query window geometry (throttled to every ~500ms)
        if last_geom_query.elapsed() >= Duration::from_millis(500) {
            window_geom = query_game_window(&window_title);
            last_geom_query = Instant::now();
        }

        // 5. FPS tracking
        fps_count += 1;
        let fps_elapsed = fps_timer.elapsed();
        if fps_elapsed >= Duration::from_secs(1) {
            current_fps = fps_count as f32 / fps_elapsed.as_secs_f32();
            fps_count = 0;
            fps_timer = Instant::now();

            let (gx, gy, gw, gh) = if let Some(ref g) = window_geom {
                (g.x, g.y, g.w as i32, g.h as i32)
            } else {
                (0, 0, 0, 0)
            };
            tracing::debug!(
                fps = format!("{:.1}", current_fps),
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

        // 5b. Profiler capture: sample bar profile images when flag is set
        // Uses vision_frame (the frame that produced the detection) so corners
        // and pixels are guaranteed in sync — no lag mismatch.
        if profiler_capture_flag.load(std::sync::atomic::Ordering::Relaxed) {
            if let (Some(ref pair), Some(ref vframe)) = (&vision_result.bar_pair, &vision_frame) {
                // Throttle to ~6 FPS (every ~166ms)
                static LAST_PROFILER_CAPTURE: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let now_ms = timestamp.as_millis() as u64;
                let last_ms = LAST_PROFILER_CAPTURE.load(std::sync::atomic::Ordering::Relaxed);
                if now_ms.saturating_sub(last_ms) >= 166 {
                    LAST_PROFILER_CAPTURE.store(now_ms, std::sync::atomic::Ordering::Relaxed);

                    // Sample 20×256 RGB profile from the matched frame
                    let corners = &pair.skill_bar.corners;
                    let corners_arr = [corners[0], corners[1], corners[2], corners[3]];
                    let profile_img = crate::vision::perspective::sample_bar_profile_rgb(
                        vframe, &corners_arr, 20, 256,
                    );

                    // Include classical scalar detections as initial labels
                    let (det_bar_top, det_bar_bottom, det_fish) =
                        if let Some(ref sc) = vision_result.skill_check {
                            (Some(sc.bar_top), Some(sc.bar_bottom), Some(sc.dot_position))
                        } else {
                            (None, None, None)
                        };

                    let capture_frame = ProfilerCaptureFrame {
                        image: profile_img,
                        detected_bar_top: det_bar_top,
                        detected_bar_bottom: det_bar_bottom,
                        detected_fish: det_fish,
                    };

                    // Send through channel (non-blocking, drop if full)
                    if let Ok(guard) = profiler_capture_tx.lock() {
                        if let Some(ref tx) = *guard {
                            let _ = tx.try_send(capture_frame);
                        }
                    }
                }
            }
        }

        // 6. Drain human override channel (fish button clicks)
        if let Some(ref rx) = human_override_rx {
            while let Ok(pressed) = rx.try_recv() {
                human_pressing = pressed;
            }
        }

        // 7. Automation: controller + brain + human override dispatch
        let mut ctrl_phase_str = String::new();
        let mut brain_name_str = String::new();
        let mut brain_action_str = String::new();
        let mut brain_debug_info: Option<brain::BrainDebugInfo> = None;

        if let Some(ref mut ctrl) = controller {
            // Build VisionSignals from VisionResult
            let signals = VisionSignals {
                bite_detected: vision_result.bite_detected,
                skill_check_active: vision_result.skill_check.is_some(),
                progress: vision_result.skill_check.as_ref().map(|sc| sc.progress),
            };

            // Track phase before update to detect transitions
            let prev_phase = ctrl.phase();

            // Update controller state machine
            let ctrl_action = ctrl.update(&signals);
            let cur_phase = ctrl.phase();
            ctrl_phase_str = cur_phase.to_string();

            // Handle controller actions (cast/hook/collect + safety overrides)
            let mut ctrl_override = false;
            if let Some(action) = ctrl_action {
                // During SkillCheck shadow mode, human has full control — skip controller actions
                let in_shadow = brain.as_ref().map_or(false, |b| b.is_shadow());
                if cur_phase == FishingPhase::SkillCheck && in_shadow {
                    tracing::debug!("Shadow mode: skipping controller action {:?}", action);
                } else if let Some(ref mut client) = input_client {
                    tracing::debug!(phase = %cur_phase, ?action, "Controller action");
                    match action {
                        crate::brain::Action::Press => {
                            if cur_phase == FishingPhase::SkillCheck {
                                // During SkillCheck, controller only issues safety releases.
                                // A press here is unexpected — use raw press.
                                if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                            } else {
                                // Cast/hook/collect: atomic click (50ms hold)
                                if let Err(e) = client.click() { tracing::warn!("click failed: {:#}", e); }
                            }
                        }
                        crate::brain::Action::Release => {
                            if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        }
                    }
                    // If controller issued an action during SkillCheck, it's a safety
                    // override — skip the brain's action this frame.
                    if cur_phase == FishingPhase::SkillCheck {
                        ctrl_override = true;
                    }
                } else {
                    tracing::warn!(phase = %cur_phase, ?action, "No input client — action dropped");
                }
            }

            // Human override dispatch: outside SkillCheck, fish button clicks
            // go directly to the game window as press/release events.
            if cur_phase != FishingPhase::SkillCheck {
                if human_override_rx.is_some() {
                    // We already drained above; just apply current state.
                    // Only act when human is actively overriding (pressing the fish button).
                    if human_pressing {
                        if let Some(ref mut client) = input_client {
                            if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                        }
                    } else {
                        // Release only if we were pressing (InputClient idempotency handles this)
                        if let Some(ref mut client) = input_client {
                            if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        }
                    }
                }
            }

            // During SKILL_CHECK, always run the brain (for learning + debug overlay).
            // Only skip sending its action when the controller safety-overrides.
            if cur_phase == FishingPhase::SkillCheck {
                if let Some(ref sc) = vision_result.skill_check {
                    if let Some(ref mut br) = brain {
                        // Notify brain of human input for DAgger training data.
                        // This latches shadow mode on first press.
                        if human_override_rx.is_some() {
                            br.notify_human_input(human_pressing);
                        }

                        brain_name_str = br.name().to_string();

                        let input = brain::SkillCheckInput {
                            bar_top: sc.bar_top,
                            bar_position: sc.bar_position,
                            bar_bottom: sc.bar_bottom,
                            bar_velocity: sc.bar_velocity,
                            bar_acceleration: sc.bar_acceleration,
                            dot_position: sc.dot_position,
                            dot_velocity: sc.dot_velocity,
                            dot_acceleration: sc.dot_acceleration,
                            progress: sc.progress,
                        };

                        let action = br.decide(&input);
                        brain_action_str = format!("{:?}", action);
                        brain_debug_info = br.debug_info();

                        // Dispatch action: human's in shadow mode, brain's otherwise.
                        // InputClient idempotency prevents duplicate press/release.
                        if !ctrl_override {
                            if br.is_shadow() {
                                // Shadow mode: send human's press/release state
                                if let Some(ref mut client) = input_client {
                                    if human_pressing {
                                        if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                                    } else {
                                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                                    }
                                }
                            } else {
                                // Normal mode: send brain's action
                                if let Some(ref mut client) = input_client {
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

            // Detect transition OUT of skill check (fires once)
            if prev_phase == FishingPhase::SkillCheck && cur_phase != FishingPhase::SkillCheck {
                let was_shadow = brain.as_ref().map_or(false, |b| b.is_shadow());

                // Release mouse if anything was pressing (brain or human)
                if let Some(ref mut client) = input_client {
                    if client.is_pressed() {
                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                        if !was_shadow && cur_phase == FishingPhase::Lost {
                            ctrl.notify_release_cast();
                        }
                    }
                }

                // Always reset brain state for next round
                if let Some(ref mut br) = brain {
                    br.end_round();
                }

                // Reset human pressing state after round ends
                human_pressing = false;
            }
        } else {
            // No controller/brain — human override still sends clicks to game
            if human_override_rx.is_some() {
                if let Some(ref mut client) = input_client {
                    if human_pressing {
                        if let Err(e) = client.press() { tracing::warn!("press failed: {:#}", e); }
                    } else {
                        if let Err(e) = client.release() { tracing::warn!("release failed: {:#}", e); }
                    }
                }
            }
        }

        // 8. Build detection-focused status (fallback when no automation)
        let phase = if !ctrl_phase_str.is_empty() {
            ctrl_phase_str.clone()
        } else if vision_result.skill_check.is_some() {
            "bars found".to_string()
        } else if vision_result.bite_detected {
            "bite found".to_string()
        } else {
            "detecting".to_string()
        };

        // 8b. Write agent live data snapshot for annotator UI
        if let Ok(mut live) = agent_live.lock() {
            live.fps = current_fps;
            live.inference_ms = vision_result.inference_ms;
            live.controller_phase = ctrl_phase_str.clone();
            if let Some(ref sc) = vision_result.skill_check {
                live.bar_position = sc.bar_position;
                live.bar_top = sc.bar_top;
                live.bar_bottom = sc.bar_bottom;
                live.bar_velocity = sc.bar_velocity;
                live.bar_acceleration = sc.bar_acceleration;
                live.fish_position = sc.dot_position;
                live.fish_velocity = sc.dot_velocity;
                live.fish_acceleration = sc.dot_acceleration;
                live.progress = sc.progress;
                live.brain_prob = brain_debug_info.as_ref().map_or(0.0, |d| d.prob);
                live.action_pressing = brain_action_str == "Press";
                live.raw_bar_position = sc.raw_bar_position;
                live.raw_bar_top = sc.raw_bar_top;
                live.raw_bar_bottom = sc.raw_bar_bottom;
                live.raw_dot_position = sc.raw_dot_position;
            }
        }

        // 9. Send overlay update (non-blocking)
        let mut overlay_state = build_overlay_state(
            vision_result,
            &phase,
            current_fps,
            &frame,
            window_geom.as_ref(),
        );
        overlay_state.controller_phase = ctrl_phase_str;
        overlay_state.brain_name = brain_name_str;
        overlay_state.brain_action = brain_action_str;
        overlay_state.brain_debug = brain_debug_info;
        let _ = overlay_tx.try_send(overlay_state);
    }

    tracing::info!("Game loop shutting down");
    tracing::info!(frames = frame_count, "Final statistics");

    Ok(())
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
            vertices: bar_hline(sk, sc_state.bar_position),
            color: (1.0, 1.0, 1.0, 0.9),
            label: None,
        });

        // Fish dot (red line)
        shapes.push(DetectedShape {
            vertices: bar_hline(sk, sc_state.dot_position),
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
        if !sc_state.debug_skill_strip.is_empty() {
            let mut markers = vec![
                DebugMarker {
                    row: sc_state.debug_skill_bar_top_row,
                    color: (1.0, 1.0, 1.0, 0.9),
                    label: Some("bt".into()),
                },
                DebugMarker {
                    row: sc_state.debug_skill_bar_bottom_row,
                    color: (1.0, 1.0, 1.0, 0.9),
                    label: Some("bb".into()),
                },
                DebugMarker {
                    row: sc_state.debug_skill_dot_row,
                    color: (1.0, 0.2, 1.0, 0.9),
                    label: Some("fish".into()),
                },
            ];
            markers.sort_by_key(|m| m.row);

            let skill_grid = if sc_state.debug_skill_grid.is_empty() {
                None
            } else {
                Some(sc_state.debug_skill_grid.clone())
            };

            strips.push(DebugStrip {
                label: "skill".into(),
                pixels: sc_state.debug_skill_strip.clone(),
                secondary_pixels: None,
                pixel_grid: skill_grid,
                markers,
            });
        }

        // Progress bar strip with green classification mask side-by-side
        if !sc_state.debug_progress_strip.is_empty() {
            let mut markers = vec![
                DebugMarker {
                    row: sc_state.debug_progress_gauge_top,
                    color: (0.0, 1.0, 1.0, 0.9),
                    label: Some("gt".into()),
                },
                DebugMarker {
                    row: sc_state.debug_progress_gauge_bottom,
                    color: (0.0, 1.0, 1.0, 0.9),
                    label: Some("gb".into()),
                },
                DebugMarker {
                    row: sc_state.debug_progress_fill_row,
                    color: (0.1, 1.0, 0.3, 0.9),
                    label: Some(format!("{:.0}%", sc_state.progress * 100.0)),
                },
            ];
            markers.sort_by_key(|m| m.row);

            let secondary = if sc_state.debug_progress_green_mask.is_empty() {
                None
            } else {
                Some(sc_state.debug_progress_green_mask.clone())
            };

            strips.push(DebugStrip {
                label: "prog".into(),
                pixels: sc_state.debug_progress_strip.clone(),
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

