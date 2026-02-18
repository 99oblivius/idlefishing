use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

mod annotator;
mod brain;
mod capture;
mod config;
mod controller;
mod osc;
mod overlay;
mod runtime;
#[allow(dead_code)]
mod trainer;
mod vision;

#[derive(Parser)]
#[command(name = "idlefishing")]
#[command(about = "VRChat Idle Fishing Bot - Automated fishing assistant", long_about = None)]
struct Cli {
    /// Path to config file
    #[arg(short, long, default_value = "config.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the fishing bot in the foreground (Ctrl+C to stop)
    Run {
        /// Enable the debug overlay
        #[arg(long)]
        overlay: bool,
        /// Brain to use: "heuristic" or "pid"
        #[arg(long)]
        brain: Option<String>,
    },
    /// Start the fishing bot as a background daemon
    Start {
        /// Enable the debug overlay
        #[arg(long)]
        overlay: bool,
        /// Brain to use: "heuristic" or "pid"
        #[arg(long)]
        brain: Option<String>,
    },
    /// Stop a running daemon
    Stop,
    /// Show status of a running daemon
    Status,
    /// Test capture pipeline
    Capture {
        /// Number of frames to capture
        #[arg(short, long, default_value_t = 5)]
        frames: usize,
        /// Output directory for captured frames
        #[arg(short, long, default_value = "captures/")]
        output_dir: PathBuf,
    },
    /// Test vision pipeline on saved images
    Detect {
        /// Input image file(s)
        #[arg(required = true)]
        input: Vec<PathBuf>,
        /// Save debug images (edge map, contours, etc.) to this directory
        #[arg(long, default_value = "debug_out/")]
        debug_dir: PathBuf,
    },
    /// Collect training data - capture frames on mouse button press
    Collect {
        /// Output directory for training images
        #[arg(short, long, default_value = "training_data/images/")]
        output_dir: PathBuf,
        /// evdev device path for mouse (auto-detect if omitted)
        #[arg(long)]
        device: Option<PathBuf>,
    },
    /// Open the annotation corrector to review and fix bounding box labels
    Correct {
        /// Training data directory
        #[arg(short, long, default_value = "training_data/")]
        data_dir: PathBuf,
    },
}

// NOTE: plain fn main(), NOT #[tokio::main].
// GTK4 must own the main thread. Tokio runs on a spawned thread.
fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_target(false)
        .with_thread_ids(false)
        .with_level(true)
        .pretty()
        .init();

    // Preload CUDA 12 libraries from .venv pip packages so ONNX Runtime's
    // CUDA EP can find them via dlopen. Needed when the system ships a newer
    // CUDA version (e.g. 13) than what ort was built against (12).
    #[cfg(feature = "yolo")]
    {
        let venv_nvidia = PathBuf::from(".venv/lib");
        if venv_nvidia.exists() {
            let mut lib_dirs = Vec::new();
            let site_packages: Vec<_> = std::fs::read_dir(&venv_nvidia)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("python"))
                .collect();
            for sp in site_packages {
                let nvidia_dir = sp.path().join("site-packages/nvidia");
                if nvidia_dir.is_dir() {
                    if let Ok(entries) = std::fs::read_dir(&nvidia_dir) {
                        for entry in entries.flatten() {
                            let lib_dir = entry.path().join("lib");
                            if lib_dir.is_dir() {
                                lib_dirs.push(lib_dir.canonicalize().unwrap_or(lib_dir));
                            }
                        }
                    }
                }
            }
            if !lib_dirs.is_empty() {
                // Update LD_LIBRARY_PATH and re-exec so the dynamic linker sees the libs
                let current = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
                let mut new_parts: Vec<String> = lib_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                // Only re-exec if we haven't already (check if paths are already present)
                let already_set = !current.is_empty()
                    && new_parts.iter().all(|p| current.contains(p.as_str()));
                if !already_set {
                    if !current.is_empty() {
                        new_parts.push(current);
                    }
                    let new_ld_path = new_parts.join(":");
                    std::env::set_var("LD_LIBRARY_PATH", &new_ld_path);
                    // Re-exec ourselves so the dynamic linker picks up the new paths
                    let exe = std::env::current_exe().expect("Failed to get current exe");
                    let args: Vec<String> = std::env::args().collect();
                    tracing::info!("Re-launching with venv NVIDIA CUDA libs in LD_LIBRARY_PATH");
                    use std::os::unix::process::CommandExt;
                    let err = std::process::Command::new(&exe)
                        .args(&args[1..])
                        .exec();
                    // .exec() only returns on error
                    tracing::error!("Failed to re-exec: {}", err);
                }
            }
        }
    }

    let cli = Cli::parse();
    let mut config = config::Config::load(cli.config)
        .unwrap_or_else(|_| {
            tracing::warn!("Failed to load config file, using defaults");
            config::Config::default()
        });

    let command = cli.command.unwrap_or(Commands::Correct {
        data_dir: PathBuf::from("training_data/"),
    });

    match command {
        Commands::Run { overlay, brain } => {
            if let Some(b) = brain {
                config.brain.active = b;
            }
            run_foreground(config, overlay)?;
        }
        Commands::Start { overlay, brain } => {
            if runtime::is_daemon_running() {
                anyhow::bail!("Daemon is already running");
            }
            if let Some(b) = brain {
                config.brain.active = b;
            }
            daemonize(config, overlay)?;
        }
        Commands::Stop => {
            runtime::send_stop()?;
        }
        Commands::Status => {
            let status = runtime::query_status()?;
            println!("{}", status);
        }
        Commands::Capture { frames, output_dir } => {
            // Capture test uses a simple Tokio runtime (no GTK4 needed)
            tokio::runtime::Runtime::new()?.block_on(run_capture(frames, output_dir, &config))?;
        }
        Commands::Detect { input, debug_dir } => {
            for path in input {
                run_detect(path, debug_dir.clone(), &config)?;
            }
        }
        Commands::Collect { output_dir, device } => {
            tokio::runtime::Runtime::new()?.block_on(run_collect(output_dir, device, &config))?;
        }
        Commands::Correct { data_dir } => {
            annotator::run_correct(data_dir);
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Run foreground
// ---------------------------------------------------------------------------

fn run_foreground(config: config::Config, enable_overlay: bool) -> Result<()> {
    let show_overlay = enable_overlay || config.overlay.enabled;

    // Create overlay channel
    let (overlay_tx, overlay_rx) = async_channel::bounded::<overlay::OverlayState>(4);

    // Create shutdown signal
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

    // Write PID file for status/stop commands
    runtime::write_pid_file()?;

    // Spawn the Tokio runtime on a background thread
    let config_clone = config.clone();
    let shutdown_tx_clone = shutdown_tx.clone();
    let tokio_handle = std::thread::Builder::new()
        .name("tokio-runtime".into())
        .spawn(move || {
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async {
                // Start IPC server in background
                let ipc_shutdown = shutdown_tx_clone.clone();
                tokio::spawn(async move {
                    if let Err(e) = runtime::start_ipc_server(ipc_shutdown).await {
                        tracing::warn!("IPC server error: {:#}", e);
                    }
                });

                // Install signal handler
                let sig_shutdown = shutdown_tx_clone.clone();
                tokio::spawn(async move {
                    if let Ok(()) = tokio::signal::ctrl_c().await {
                        tracing::info!("Received Ctrl+C, shutting down");
                        let _ = sig_shutdown.send(true);
                    }
                });

                runtime::run_async(config_clone, overlay_tx, shutdown_rx).await
            })
        })
        .context("Failed to spawn Tokio thread")?;

    if show_overlay {
        // GTK4 overlay blocks the main thread
        tracing::info!("Starting with debug overlay");
        overlay::run_overlay(&config.overlay, overlay_rx);

        // Overlay exited (user closed it) -> signal shutdown
        let _ = shutdown_tx.send(true);
    } else {
        // No overlay: park main thread, wait for Tokio to finish
        tracing::info!("Running without overlay (use --overlay to enable)");
    }

    // Safety net: force exit if threads don't clean up within 3 seconds.
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(3));
        tracing::warn!("Forced exit after 3s timeout");
        std::process::exit(0);
    });

    // Wait for Tokio thread
    match tokio_handle.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::error!("Runtime error: {:#}", e),
        Err(_) => tracing::error!("Tokio thread panicked"),
    }

    // Cleanup
    runtime::remove_pid_file();
    runtime::remove_socket_file();

    Ok(())
}

// ---------------------------------------------------------------------------
// Daemon mode
// ---------------------------------------------------------------------------

fn daemonize(config: config::Config, overlay: bool) -> Result<()> {
    // Re-exec ourselves with `run` instead of `start`, but as a background process.
    // This is simpler and safer than fork() -- no issues with Rust runtime state.
    let exe = std::env::current_exe().context("Failed to get current executable")?;

    let mut cmd = std::process::Command::new(exe);
    cmd.arg("run");
    if overlay {
        cmd.arg("--overlay");
    }
    if config.brain.active != "heuristic" {
        cmd.arg("--brain").arg(&config.brain.active);
    }

    // Redirect stdout/stderr to log file
    let log_path = runtime::pid_file_path()
        .parent()
        .unwrap_or(std::path::Path::new("/tmp"))
        .join("idlefishing.log");
    let log_file = std::fs::File::create(&log_path)
        .context("Failed to create log file")?;
    let log_err = log_file.try_clone()?;

    cmd.stdout(std::process::Stdio::from(log_file));
    cmd.stderr(std::process::Stdio::from(log_err));
    cmd.stdin(std::process::Stdio::null());

    // Spawn detached
    let child = cmd.spawn().context("Failed to spawn daemon process")?;
    println!("Daemon started with PID {} (log: {})", child.id(), log_path.display());

    Ok(())
}

// ---------------------------------------------------------------------------
// Capture test
// ---------------------------------------------------------------------------

async fn run_capture(num_frames: usize, output_dir: PathBuf, config: &config::Config) -> Result<()> {
    tracing::info!("Starting capture test");
    tracing::info!("Frames to capture: {}", num_frames);
    tracing::info!("Output directory: {}", output_dir.display());

    std::fs::create_dir_all(&output_dir)
        .with_context(|| format!("Failed to create output directory: {}", output_dir.display()))?;

    let mut source = capture::create_capture(&config.capture).await
        .context("Failed to create capture backend")?;

    let mut latencies = Vec::with_capacity(num_frames);
    let mut total_pixels = 0u64;
    let mut total_sum = 0u64;

    for i in 0..num_frames {
        tracing::info!("Capturing frame {}/{}", i + 1, num_frames);

        let start = Instant::now();
        let (frame, returned_source) = tokio::task::spawn_blocking(move || {
            let frame = source.next_frame()?;
            Ok::<_, anyhow::Error>((frame, source))
        })
        .await
        .context("Capture task panicked")??;
        source = returned_source;
        let latency = start.elapsed();

        latencies.push(latency);

        let (width, height) = (frame.width(), frame.height());
        let pixels = width * height;

        tracing::info!(
            "Frame {}: {}x{} pixels, captured in {:.2}ms",
            i + 1,
            width,
            height,
            latency.as_secs_f64() * 1000.0
        );

        let pixel_sum: u64 = frame
            .pixels()
            .map(|p| {
                let rgb = p.0;
                rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64
            })
            .sum();

        total_pixels += pixels as u64;
        total_sum += pixel_sum;

        let output_path = output_dir.join(format!("frame_{:04}.png", i + 1));
        frame
            .save(&output_path)
            .with_context(|| format!("Failed to save frame to {}", output_path.display()))?;

        tracing::info!("Saved to: {}", output_path.display());
    }

    let avg_channel_value = if total_pixels > 0 {
        total_sum / (total_pixels * 3)
    } else {
        0
    };
    tracing::info!(
        "Average channel value across all frames: {}/255",
        avg_channel_value
    );

    if avg_channel_value == 0 {
        anyhow::bail!("All frames appear to be completely black - possible capture failure");
    } else if avg_channel_value == 255 {
        anyhow::bail!("All frames appear to be completely white - possible capture failure");
    }

    println!("\n=== Capture Summary ===");
    println!("Total frames captured: {}", num_frames);

    let min_latency = latencies.iter().min().unwrap();
    let max_latency = latencies.iter().max().unwrap();
    let avg_latency = latencies.iter().sum::<std::time::Duration>() / num_frames as u32;

    println!("Latency stats:");
    println!("  Min: {:.2}ms", min_latency.as_secs_f64() * 1000.0);
    println!("  Max: {:.2}ms", max_latency.as_secs_f64() * 1000.0);
    println!("  Avg: {:.2}ms", avg_latency.as_secs_f64() * 1000.0);
    println!(
        "  FPS (based on avg): {:.1}",
        1.0 / avg_latency.as_secs_f64()
    );

    println!("\nFrames saved to: {}", output_dir.display());
    println!(
        "Corruption check: PASSED (avg channel value: {}/255)",
        avg_channel_value
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Vision detect test
// ---------------------------------------------------------------------------

fn run_detect(input: PathBuf, debug_dir: PathBuf, config: &config::Config) -> Result<()> {
    use image::{Rgb, RgbImage};
    use std::collections::HashMap;

    tracing::info!("Running vision detection on: {}", input.display());

    std::fs::create_dir_all(&debug_dir)?;

    let img = image::open(&input)
        .with_context(|| format!("Failed to open image: {}", input.display()))?;
    let frame_orig = img.to_rgb8();
    let (orig_w, orig_h) = frame_orig.dimensions();

    // Downscale to match pipeline behavior.
    const DOWNSCALE_HEIGHT: u32 = 320;
    let frame = if orig_h > DOWNSCALE_HEIGHT {
        let scale = DOWNSCALE_HEIGHT as f32 / orig_h as f32;
        let new_w = (orig_w as f32 * scale) as u32;
        image::imageops::resize(&frame_orig, new_w, DOWNSCALE_HEIGHT, image::imageops::FilterType::Nearest)
    } else {
        frame_orig.clone()
    };
    let (w, h) = frame.dimensions();

    println!("\n=== Vision Detection Diagnostics ===");
    println!("Image: {}x{} pixels (original {}x{}, downscaled to SD height)", w, h, orig_w, orig_h);

    // --- Stage 1: Run the full pipeline for overall results ---
    let t0 = Instant::now();
    let mut pipeline = vision::VisionPipeline::new(config.vision.clone());
    let result = pipeline.process_frame(&frame, std::time::Duration::ZERO);
    let pipeline_time = t0.elapsed();

    println!("\n--- Pipeline Results ---");
    println!("Bite detected: {}", result.bite_detected);
    println!("Skill check detected: {}", result.skill_check.is_some());
    println!("Total pipeline time: {:.2}ms", pipeline_time.as_secs_f64() * 1000.0);

    if let Some(sc) = &result.skill_check {
        println!("  Bar position: {:.3}", sc.bar_position);
        println!("  Dot position: {:.3}", sc.dot_position);
        println!("  Progress: {:.3}", sc.progress);
    }

    // --- Stage 2: Detailed stage-by-stage diagnostics ---
    println!("\n--- Stage-by-Stage Breakdown ---");

    // 2a. Preprocessing
    let t = Instant::now();
    let gray = vision::edges::preprocess_for_edges(&frame, config.vision.gaussian_blur_sigma);
    println!("[preprocess] grayscale+blur: {:.2}ms", t.elapsed().as_secs_f64() * 1000.0);

    // 2b. Canny edges
    let t = Instant::now();
    let edge_map = vision::edges::detect_edges(
        &gray,
        config.vision.canny_low_threshold,
        config.vision.canny_high_threshold,
    );
    let edge_time = t.elapsed();
    let edge_count: u32 = edge_map.pixels().map(|p| if p[0] > 0 { 1 } else { 0 }).sum();
    let total_pixels = w * h;
    println!(
        "[canny] edges: {} pixels ({:.1}% of frame) in {:.2}ms",
        edge_count,
        edge_count as f64 / total_pixels as f64 * 100.0,
        edge_time.as_secs_f64() * 1000.0,
    );

    // Save edge map
    edge_map.save(debug_dir.join("edges.png"))?;
    println!("  Saved: {}", debug_dir.join("edges.png").display());

    // 2c. FRST bite detection (primary)
    let t = Instant::now();
    let frst_result = vision::bite::detect_bite_frst(
        &frame,
        config.vision.hough_min_radius,
        config.vision.hough_max_radius,
        config.vision.frst_alpha,
        config.vision.frst_gradient_threshold,
        config.vision.frst_spread_sigma,
    );
    let frst_time = t.elapsed();
    println!(
        "[frst] bite detection: {} in {:.2}ms (alpha={:.1}, grad_thresh={:.1}, sigma={:.1})",
        if frst_result.is_some() { "FOUND" } else { "none" },
        frst_time.as_secs_f64() * 1000.0,
        config.vision.frst_alpha,
        config.vision.frst_gradient_threshold,
        config.vision.frst_spread_sigma,
    );
    if let Some(ref det) = frst_result {
        println!(
            "  FRST: center=({},{}) r={} confidence={:.3}",
            det.center_x, det.center_y, det.radius, det.confidence,
        );
    }

    // Generate FRST symmetry response debug image.
    {
        let step = ((config.vision.hough_max_radius - config.vision.hough_min_radius) / 8).max(1);
        let radii: Vec<u32> = (config.vision.hough_min_radius..=config.vision.hough_max_radius)
            .step_by(step as usize).collect();
        let frst_peaks = vision::radial_symmetry::fast_radial_symmetry(
            &gray, &radii, config.vision.frst_alpha,
            config.vision.frst_gradient_threshold,
            config.vision.frst_spread_sigma, 0.0,
        );
        let frst_debug = vision::radial_symmetry::draw_symmetry_debug(
            &gray, &radii, config.vision.frst_alpha,
            config.vision.frst_gradient_threshold,
            config.vision.frst_spread_sigma, &frst_peaks,
        );
        frst_debug.save(debug_dir.join("frst_response.png"))?;
        println!("  FRST peaks: {} (saved frst_response.png)", frst_peaks.len());
    }

    // 2c2. Brightness blob bite detection (fallback)
    let t = Instant::now();
    let bite_result = vision::bite::detect_bite(
        &frame,
        config.vision.hough_min_radius,
        config.vision.hough_max_radius,
        config.vision.hough_vote_threshold,
        config.vision.gaussian_blur_sigma,
        config.vision.canny_low_threshold,
        config.vision.canny_high_threshold,
    );
    let blob_time = t.elapsed();
    println!(
        "[blob] bite detection: {} in {:.2}ms",
        if bite_result.is_some() { "FOUND" } else { "none" },
        blob_time.as_secs_f64() * 1000.0,
    );

    // 2c3. Also run raw Hough to see circle candidates
    let hough_circles = vision::edges::detect_circles(
        &edge_map,
        &gray,
        config.vision.hough_min_radius,
        config.vision.hough_max_radius,
        config.vision.hough_vote_threshold,
    );
    println!("[hough_circles] Raw circles found: {}", hough_circles.len());
    for (i, c) in hough_circles.iter().take(5).enumerate() {
        println!(
            "    Circle {}: center=({},{}) r={} votes={}",
            i, c.center_x, c.center_y, c.radius, c.votes
        );
    }

    // 2d. Morphological closing to connect fragmented edges
    let t = Instant::now();
    let closed_edges = vision::edges::morphological_close(&edge_map, 2);
    let close_time = t.elapsed();
    let closed_edge_count: u32 = closed_edges.pixels().map(|p| if p[0] > 0 { 1 } else { 0 }).sum();
    println!(
        "[morph_close] radius=2: {} -> {} edge pixels in {:.2}ms",
        edge_count, closed_edge_count,
        close_time.as_secs_f64() * 1000.0,
    );
    closed_edges.save(debug_dir.join("edges_closed.png"))?;

    // 2e. Contour detection (on closed edges)
    let t = Instant::now();
    let contours = vision::shapes::find_contours_from_edges(&closed_edges);
    let contour_time = t.elapsed();
    println!(
        "[contours] found: {} in {:.2}ms",
        contours.len(),
        contour_time.as_secs_f64() * 1000.0,
    );

    // Show contour size distribution
    let mut size_buckets: HashMap<&str, usize> = HashMap::new();
    for c in &contours {
        let bucket = match c.len() {
            0..=10 => "tiny(<=10)",
            11..=50 => "small(11-50)",
            51..=200 => "medium(51-200)",
            _ => "large(>200)",
        };
        *size_buckets.entry(bucket).or_default() += 1;
    }
    println!("  Size distribution: {:?}", size_buckets);

    // 2f. Bounding rectangle detection (new robust approach)
    let t = Instant::now();
    let rects = vision::shapes::find_elongated_rects(
        &contours,
        config.vision.min_quad_area,
        config.vision.min_aspect_ratio,
        config.vision.max_aspect_ratio,
        10,
    );
    let rect_time = t.elapsed();
    println!(
        "[bounding_rects] found: {} elongated rects in {:.2}ms (min_area={:.0}, aspect={:.1}-{:.1})",
        rects.len(),
        rect_time.as_secs_f64() * 1000.0,
        config.vision.min_quad_area,
        config.vision.min_aspect_ratio,
        config.vision.max_aspect_ratio,
    );
    for (i, q) in rects.iter().take(15).enumerate() {
        println!(
            "  Rect {}: area={:.0} aspect={:.1} long={:.0}px wide={:.0}px",
            i, q.area, q.aspect_ratio, q.long_axis_length(), q.short_axis_length(),
        );
    }

    // 2f2. Hough line-based bar detection
    let t = Instant::now();
    let hough_line_rects = vision::shapes::find_bars_by_hough_lines(
        &closed_edges,
        &config.vision,
    );
    let hough_line_time = t.elapsed();
    println!(
        "\n[hough_lines] found: {} rects in {:.2}ms (rho_res={:.1}, theta_steps={}, vote_thresh={})",
        hough_line_rects.len(),
        hough_line_time.as_secs_f64() * 1000.0,
        config.vision.hough_line_rho_resolution,
        config.vision.hough_line_theta_steps,
        config.vision.hough_line_vote_threshold,
    );
    for (i, q) in hough_line_rects.iter().take(10).enumerate() {
        let c = q.centroid();
        println!(
            "  Rect {}: area={:.0} aspect={:.1} long={:.0}px wide={:.0}px center=({:.0},{:.0})",
            i, q.area, q.aspect_ratio, q.long_axis_length(), q.short_axis_length(), c.x, c.y,
        );
    }

    let hough_line_pairs = vision::shapes::find_parallel_pairs(
        &hough_line_rects,
        config.vision.parallel_angle_tolerance_deg,
        config.vision.parallel_length_tolerance,
    );
    println!("[hough_line_pairs] found: {}", hough_line_pairs.len());
    for (i, pair) in hough_line_pairs.iter().take(5).enumerate() {
        println!(
            "  Pair {}: skill(area={:.0}, asp={:.1}, long={:.0}) + prog(area={:.0}, asp={:.1}, long={:.0})",
            i,
            pair.skill_bar.area, pair.skill_bar.aspect_ratio, pair.skill_bar.long_axis_length(),
            pair.progress_bar.area, pair.progress_bar.aspect_ratio, pair.progress_bar.long_axis_length(),
        );
    }

    // Save Hough line debug image.
    {
        let raw_lines = vision::line_detect::hough_line_transform(
            &closed_edges,
            config.vision.hough_line_rho_resolution,
            config.vision.hough_line_theta_steps,
            config.vision.hough_line_vote_threshold,
        );
        let hough_line_debug = vision::line_detect::draw_hough_lines_debug(
            &closed_edges, &raw_lines, 50,
        );
        hough_line_debug.save(debug_dir.join("hough_lines.png"))?;
        println!("  Saved: hough_lines.png ({} raw lines)", raw_lines.len());
    }

    // 2g. Parallel pairs from edge approach
    let pairs = vision::shapes::find_parallel_pairs(
        &rects,
        config.vision.parallel_angle_tolerance_deg,
        config.vision.parallel_length_tolerance,
    );
    println!("[edge_pairs] found: {}", pairs.len());
    for (i, pair) in pairs.iter().take(5).enumerate() {
        println!(
            "  Pair {}: skill(area={:.0}, asp={:.1}, long={:.0}) + prog(area={:.0}, asp={:.1}, long={:.0})",
            i,
            pair.skill_bar.area, pair.skill_bar.aspect_ratio, pair.skill_bar.long_axis_length(),
            pair.progress_bar.area, pair.progress_bar.aspect_ratio, pair.progress_bar.long_axis_length(),
        );
    }

    // 2h. Brightness-based bar detection
    let t = Instant::now();
    let bright_rects = vision::shapes::find_bars_by_brightness(
        &frame,
        config.vision.min_quad_area,
        config.vision.min_aspect_ratio,
        config.vision.max_aspect_ratio,
        20,
    );
    let bright_time = t.elapsed();
    println!(
        "\n[brightness_bars] found: {} in {:.2}ms",
        bright_rects.len(),
        bright_time.as_secs_f64() * 1000.0,
    );
    for (i, q) in bright_rects.iter().take(15).enumerate() {
        let c = q.centroid();
        println!(
            "  Rect {}: area={:.0} aspect={:.1} long={:.0}px wide={:.0}px center=({:.0},{:.0})",
            i, q.area, q.aspect_ratio, q.long_axis_length(), q.short_axis_length(), c.x, c.y,
        );
    }

    let bright_pairs = vision::shapes::find_parallel_pairs(
        &bright_rects,
        config.vision.parallel_angle_tolerance_deg,
        config.vision.parallel_length_tolerance,
    );
    println!("[bright_pairs] found: {}", bright_pairs.len());
    for (i, pair) in bright_pairs.iter().take(5).enumerate() {
        println!(
            "  Pair {}: skill(area={:.0}, asp={:.1}, long={:.0}) + prog(area={:.0}, asp={:.1}, long={:.0})",
            i,
            pair.skill_bar.area, pair.skill_bar.aspect_ratio, pair.skill_bar.long_axis_length(),
            pair.progress_bar.area, pair.progress_bar.aspect_ratio, pair.progress_bar.long_axis_length(),
        );
    }

    // 2i. Color-based bar detection
    let t = Instant::now();
    let color_rects = vision::shapes::find_bars_by_color(
        &frame,
        config.vision.min_quad_area,
        config.vision.min_aspect_ratio,
        config.vision.max_aspect_ratio,
        20,
    );
    let color_time = t.elapsed();
    println!(
        "\n[color_bars] found: {} in {:.2}ms",
        color_rects.len(),
        color_time.as_secs_f64() * 1000.0,
    );
    for (i, q) in color_rects.iter().take(15).enumerate() {
        let c = q.centroid();
        println!(
            "  Rect {}: area={:.0} aspect={:.1} long={:.0}px wide={:.0}px center=({:.0},{:.0})",
            i, q.area, q.aspect_ratio, q.long_axis_length(), q.short_axis_length(), c.x, c.y,
        );
    }

    let color_pairs = vision::shapes::find_parallel_pairs(
        &color_rects,
        config.vision.parallel_angle_tolerance_deg,
        config.vision.parallel_length_tolerance,
    );
    println!("[color_pairs] found: {}", color_pairs.len());
    for (i, pair) in color_pairs.iter().take(5).enumerate() {
        println!(
            "  Pair {}: skill(area={:.0}, asp={:.1}, long={:.0}) + prog(area={:.0}, asp={:.1}, long={:.0})",
            i,
            pair.skill_bar.area, pair.skill_bar.aspect_ratio, pair.skill_bar.long_axis_length(),
            pair.progress_bar.area, pair.progress_bar.aspect_ratio, pair.progress_bar.long_axis_length(),
        );
    }

    // Determine which approach found the best result
    let final_pairs = if !hough_line_pairs.is_empty() {
        println!("\n=> Best result: HOUGH LINE approach");
        &hough_line_pairs
    } else if !pairs.is_empty() {
        println!("\n=> Best result: EDGE-BASED approach");
        &pairs
    } else if !bright_pairs.is_empty() {
        println!("\n=> Best result: BRIGHTNESS-BASED approach");
        &bright_pairs
    } else if !color_pairs.is_empty() {
        println!("\n=> Best result: COLOR-BASED approach");
        &color_pairs
    } else {
        println!("\n=> No pairs found by any approach");
        &pairs
    };

    // --- Debug visualization ---
    let mut debug_img: RgbImage = frame.clone();

    // Draw all contours in dim blue
    for contour in &contours {
        for pt in contour {
            let px = pt.x as u32;
            let py = pt.y as u32;
            if px < w && py < h {
                debug_img.put_pixel(px, py, Rgb([60, 60, 200]));
            }
        }
    }

    // Draw Hough line rects in orange
    for q in &hough_line_rects {
        for i in 0..4 {
            let p1 = &q.corners[i];
            let p2 = &q.corners[(i + 1) % 4];
            draw_line_rgb(&mut debug_img, p1.x, p1.y, p2.x, p2.y, image::Rgb([255, 140, 0]));
        }
    }

    // Draw edge-based rects in green
    for q in &rects {
        for i in 0..4 {
            let p1 = &q.corners[i];
            let p2 = &q.corners[(i + 1) % 4];
            draw_line_rgb(&mut debug_img, p1.x, p1.y, p2.x, p2.y, Rgb([0, 255, 0]));
        }
    }

    // Draw brightness-based rects in yellow
    for q in &bright_rects {
        for i in 0..4 {
            let p1 = &q.corners[i];
            let p2 = &q.corners[(i + 1) % 4];
            draw_line_rgb(&mut debug_img, p1.x, p1.y, p2.x, p2.y, Rgb([255, 255, 0]));
        }
    }

    // Draw color-based rects in magenta
    for q in &color_rects {
        for i in 0..4 {
            let p1 = &q.corners[i];
            let p2 = &q.corners[(i + 1) % 4];
            draw_line_rgb(&mut debug_img, p1.x, p1.y, p2.x, p2.y, Rgb([255, 0, 255]));
        }
    }

    // Draw final parallel pairs in bright red (thicker)
    for pair in final_pairs {
        for bar in [&pair.skill_bar, &pair.progress_bar] {
            for i in 0..4 {
                let p1 = &bar.corners[i];
                let p2 = &bar.corners[(i + 1) % 4];
                draw_line_rgb(&mut debug_img, p1.x, p1.y, p2.x, p2.y, Rgb([255, 0, 0]));
                // Draw slightly offset for thickness
                draw_line_rgb(&mut debug_img, p1.x + 1.0, p1.y, p2.x + 1.0, p2.y, Rgb([255, 0, 0]));
                draw_line_rgb(&mut debug_img, p1.x, p1.y + 1.0, p2.x, p2.y + 1.0, Rgb([255, 0, 0]));
            }
        }
    }

    // Draw detected circles in cyan
    for c in &hough_circles {
        draw_circle_rgb(
            &mut debug_img,
            c.center_x as i32,
            c.center_y as i32,
            c.radius as i32,
            Rgb([0, 255, 255]),
        );
    }

    debug_img.save(debug_dir.join("debug_overlay.png"))?;
    println!("\nSaved: {}", debug_dir.join("debug_overlay.png").display());
    println!("Saved: {}", debug_dir.join("edges.png").display());
    println!("Saved: {}", debug_dir.join("edges_closed.png").display());
    println!("Saved: {}", debug_dir.join("frst_response.png").display());
    println!("Saved: {}", debug_dir.join("hough_lines.png").display());

    Ok(())
}

// ---------------------------------------------------------------------------
// Training data collection
// ---------------------------------------------------------------------------

/// Trigger type from mouse button events.
enum CollectTrigger {
    /// Mouse button 4 (BTN_SIDE / 274) - label as "bite"
    Bite,
    /// Mouse button 5 (BTN_EXTRA / 275) - label as "skillbar"
    SkillBar,
}

/// Auto-detect an evdev mouse device with BTN_EXTRA capability.
fn find_mouse_device() -> anyhow::Result<std::path::PathBuf> {
    use evdev::Key;

    for entry in std::fs::read_dir("/dev/input")? {
        let entry = entry?;
        let path = entry.path();
        if !path.to_string_lossy().contains("event") {
            continue;
        }
        if let Ok(device) = evdev::Device::open(&path) {
            if let Some(keys) = device.supported_keys() {
                if keys.contains(Key::BTN_LEFT) && keys.contains(Key::BTN_EXTRA) {
                    tracing::info!(
                        "Auto-detected mouse: {} ({})",
                        device.name().unwrap_or("unknown"),
                        path.display()
                    );
                    return Ok(path);
                }
            }
        }
    }
    anyhow::bail!(
        "No mouse with BTN_EXTRA found. Use --device /dev/input/eventN to specify manually.\n\
         Hint: user must be in the 'input' group or run as root."
    )
}

async fn run_collect(
    output_dir: std::path::PathBuf,
    device: Option<std::path::PathBuf>,
    config: &config::Config,
) -> anyhow::Result<()> {
    use std::sync::{Arc, Mutex};

    tracing::info!("Starting training data collection");
    tracing::info!("Output directory: {}", output_dir.display());
    tracing::info!("Press mouse4 (side) to capture BITE frames");
    tracing::info!("Press mouse5 (extra) to capture SKILLBAR frames");
    tracing::info!("Press Ctrl+C to stop");

    std::fs::create_dir_all(&output_dir)
        .with_context(|| format!("Failed to create output directory: {}", output_dir.display()))?;

    // Find mouse device
    let device_path = match device {
        Some(p) => p,
        None => find_mouse_device()?,
    };

    // Shared latest frame
    let latest_frame: Arc<Mutex<Option<image::RgbImage>>> = Arc::new(Mutex::new(None));

    // Channel for mouse triggers
    let (trigger_tx, mut trigger_rx) = tokio::sync::mpsc::channel::<CollectTrigger>(16);

    // Shutdown signal
    let (shutdown_tx, _) = tokio::sync::broadcast::channel::<()>(1);

    // --- Thread 1: PipeWire capture ---
    let frame_ref = latest_frame.clone();
    let config_capture = config.capture.clone();
    let mut shutdown_rx1 = shutdown_tx.subscribe();
    let capture_handle = tokio::spawn(async move {
        let mut source = match capture::create_capture(&config_capture).await {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("Failed to create capture: {:#}", e);
                return;
            }
        };
        loop {
            // Check shutdown
            if shutdown_rx1.try_recv().is_ok() {
                break;
            }
            let frame_ref2 = frame_ref.clone();
            match tokio::task::spawn_blocking(move || {
                let result = source.next_frame();
                match result {
                    Ok(frame) => {
                        *frame_ref2.lock().unwrap() = Some(frame);
                        Ok(source)
                    }
                    Err(e) => Err((e, source)),
                }
            })
            .await
            {
                Ok(Ok(s)) => source = s,
                Ok(Err((e, s))) => {
                    source = s;
                    tracing::warn!("Capture error: {:#}", e);
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                Err(e) => {
                    tracing::error!("Capture task panicked: {:#}", e);
                    break;
                }
            }
        }
    });

    // --- Thread 2: evdev mouse listener ---
    let mut shutdown_rx2 = shutdown_tx.subscribe();
    let evdev_handle = tokio::task::spawn_blocking(move || {
        use evdev::{InputEventKind, Key};

        let mut device = match evdev::Device::open(&device_path) {
            Ok(d) => d,
            Err(e) => {
                tracing::error!("Failed to open evdev device {}: {:#}", device_path.display(), e);
                return;
            }
        };

        // Grab device to prevent events from propagating
        // (commented out - let events pass through to game)
        // let _ = device.grab();

        loop {
            if shutdown_rx2.try_recv().is_ok() {
                break;
            }
            match device.fetch_events() {
                Ok(events) => {
                    for ev in events {
                        if let InputEventKind::Key(key) = ev.kind() {
                            // Only on press (value = 1), not release (0) or repeat (2)
                            if ev.value() != 1 {
                                continue;
                            }
                            match key {
                                Key::BTN_SIDE | Key::BTN_FORWARD => {
                                    // Mouse button 4 (side button) = bite
                                    let _ = trigger_tx.blocking_send(CollectTrigger::Bite);
                                }
                                Key::BTN_EXTRA | Key::BTN_BACK => {
                                    // Mouse button 5 (extra button) = skillbar
                                    let _ = trigger_tx.blocking_send(CollectTrigger::SkillBar);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Err(e) => {
                    if shutdown_rx2.try_recv().is_ok() {
                        break;
                    }
                    tracing::warn!("evdev error: {:#}", e);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
    });

    // --- Main loop: handle triggers ---
    // Scan existing files to continue numbering where we left off, avoiding
    // filename collisions that cause stale annotations to load on new images.
    let mut sequence_counter: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    {
        let search_dirs = [
            output_dir.clone(),
            output_dir.join("train"),
            output_dir.join("val"),
        ];
        for dir in &search_dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if let Some(stem) = name.strip_suffix(".png")
                        .or_else(|| name.strip_suffix(".jpg"))
                        .or_else(|| name.strip_suffix(".jpeg"))
                    {
                        let parts: Vec<&str> = stem.split('_').collect();
                        if parts.len() >= 2 {
                            if let Ok(n) = parts[1].parse::<u32>() {
                                let category = parts[0].to_string();
                                let current = sequence_counter.entry(category).or_insert(0);
                                *current = (*current).max(n);
                            }
                        }
                    }
                }
            }
        }
        if !sequence_counter.is_empty() {
            for (cat, n) in &sequence_counter {
                tracing::info!("Resuming {} from sequence #{}", cat, n);
            }
        }
    }

    // Ctrl+C handler
    let shutdown_tx2 = shutdown_tx.clone();
    tokio::spawn(async move {
        if let Ok(()) = tokio::signal::ctrl_c().await {
            tracing::info!("Received Ctrl+C, stopping collection");
            let _ = shutdown_tx2.send(());
        }
    });

    let mut shutdown_rx3 = shutdown_tx.subscribe();

    loop {
        tokio::select! {
            Some(trigger) = trigger_rx.recv() => {
                let (category, trigger_class) = match trigger {
                    CollectTrigger::Bite => ("bite", 0u8),
                    CollectTrigger::SkillBar => ("skillbar", 1u8),
                };

                let seq = sequence_counter.entry(category.to_string()).or_insert(0);
                *seq += 1;
                let current_seq = *seq;

                tracing::info!("Triggered: {} (sequence {})", category, current_seq);

                // Bite: single snapshot. Skillbar: 6 frames over 10 seconds.
                let total_frames: u32 = match trigger_class {
                    0 => 1,
                    _ => 6,
                };
                let capture_duration = match trigger_class {
                    0 => std::time::Duration::from_millis(0),
                    _ => std::time::Duration::from_secs(10),
                };
                let frame_interval = if total_frames > 1 {
                    capture_duration / (total_frames - 1)
                } else {
                    std::time::Duration::ZERO
                };
                let start = Instant::now();
                let mut frame_num = 0u32;

                while frame_num < total_frames {
                    let frame = latest_frame.lock().unwrap().clone();
                    if let Some(frame) = frame {
                        frame_num += 1;
                        let stem = format!("{}_{:03}_f{:03}", category, current_seq, frame_num);
                        let filename = format!("{}.png", stem);
                        let path = output_dir.join(&filename);
                        if let Err(e) = frame.save(&path) {
                            tracing::warn!("Failed to save {}: {:#}", filename, e);
                        } else {
                            tracing::debug!("Saved {}", filename);
                        }
                    } else {
                        // No frame available yet, wait a bit
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        continue;
                    }

                    // Wait for next frame interval (skip wait after last frame)
                    if frame_num < total_frames {
                        let target_time = frame_interval * frame_num;
                        let elapsed = start.elapsed();
                        if elapsed < target_time {
                            tokio::time::sleep(target_time - elapsed).await;
                        }
                    }
                }

                tracing::info!(
                    "Captured {} frames for {} sequence {}",
                    frame_num, category, current_seq
                );
            }
            _ = shutdown_rx3.recv() => {
                tracing::info!("Shutting down collection");
                break;
            }
        }
    }

    // Cleanup
    let _ = shutdown_tx.send(());
    capture_handle.abort();
    evdev_handle.abort();

    println!("\n=== Collection Summary ===");
    for (category, count) in &sequence_counter {
        println!("  {}: {} sequences", category, count);
    }
    println!("Images saved to: {}", output_dir.display());

    Ok(())
}

/// Draw a line on an RGB image using Bresenham's algorithm.
fn draw_line_rgb(img: &mut image::RgbImage, x0: f32, y0: f32, x1: f32, y1: f32, color: image::Rgb<u8>) {
    let (w, h) = img.dimensions();
    let mut x = x0 as i32;
    let mut y = y0 as i32;
    let x_end = x1 as i32;
    let y_end = y1 as i32;
    let dx = (x_end - x).abs();
    let dy = -(y_end - y).abs();
    let sx = if x < x_end { 1 } else { -1 };
    let sy = if y < y_end { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
            img.put_pixel(x as u32, y as u32, color);
        }
        if x == x_end && y == y_end {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draw a circle outline on an RGB image.
fn draw_circle_rgb(img: &mut image::RgbImage, cx: i32, cy: i32, r: i32, color: image::Rgb<u8>) {
    let (w, h) = img.dimensions();
    let mut x = 0i32;
    let mut y = r;
    let mut d = 1 - r;

    let put = |img: &mut image::RgbImage, px: i32, py: i32| {
        if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
            img.put_pixel(px as u32, py as u32, color);
        }
    };

    while x <= y {
        put(img, cx + x, cy + y);
        put(img, cx - x, cy + y);
        put(img, cx + x, cy - y);
        put(img, cx - x, cy - y);
        put(img, cx + y, cy + x);
        put(img, cx - y, cy + x);
        put(img, cx + y, cy - x);
        put(img, cx - y, cy - x);

        if d < 0 {
            d += 2 * x + 3;
        } else {
            d += 2 * (x - y) + 5;
            y -= 1;
        }
        x += 1;
    }
}
