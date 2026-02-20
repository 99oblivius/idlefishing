//! Layer-shell overlay window.
//!
//! Provides a transparent GTK4 overlay that renders debug information
//! (captured frames, game state, detected contours) on top of the desktop
//! using the wlr-layer-shell protocol.

#[allow(dead_code)]
pub mod renderer;

use crate::config::OverlayConfig;
use gtk4::glib;
use gtk4::prelude::*;
use gtk4_layer_shell::LayerShell;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// A detected shape to draw as a debug overlay.
#[derive(Clone, Debug)]
pub struct DetectedShape {
    /// Sequence of (x, y) vertices forming the outline.
    pub vertices: Vec<(f64, f64)>,
    /// RGBA colour for the outline (each component 0.0..1.0).
    pub color: (f64, f64, f64, f64),
    /// Optional label drawn next to the first vertex.
    pub label: Option<String>,
}

/// A debug pixel strip (vertical column of colors with markers).
#[derive(Clone, Debug)]
pub struct DebugStrip {
    /// Human-readable label for this strip.
    pub label: String,
    /// Per-row RGB pixel values (index 0 = top of warped image).
    pub pixels: Vec<[u8; 3]>,
    /// Optional second column of pixels drawn side-by-side with the first.
    /// When present, the strip is rendered as two narrow sub-columns.
    pub secondary_pixels: Option<Vec<[u8; 3]>>,
    /// Optional 2D pixel grid: `[row][col]` RGB. When present, rendered as
    /// the full sampled quad instead of the averaged 1D `pixels`.
    pub pixel_grid: Option<Vec<Vec<[u8; 3]>>>,
    /// Horizontal markers overlaid on the strip at specific rows.
    pub markers: Vec<DebugMarker>,
}

/// A single horizontal marker in a debug strip.
#[derive(Clone, Debug)]
pub struct DebugMarker {
    /// Row index in the pixel strip.
    pub row: u32,
    /// RGBA colour for the marker line.
    pub color: (f64, f64, f64, f64),
    /// Optional short label to the right.
    pub label: Option<String>,
}

/// Complete snapshot of everything the overlay should render for one frame.
#[derive(Clone)]
pub struct OverlayState {
    // -- captured frame --
    /// Latest captured frame (RGB8).  `None` means "no frame yet".
    /// Wrapped in Arc to avoid expensive deep copies (~6 MB per frame).
    pub frame: Option<Arc<image::RgbImage>>,

    // -- game state info --
    pub phase: String,
    pub bar_x: f32,
    pub bar_y: f32,
    pub dot_x: f32,
    pub dot_y: f32,
    pub bar_vx: f32,
    pub bar_vy: f32,
    pub dot_vx: f32,
    pub dot_vy: f32,
    pub progress: f32,
    pub fps: f32,
    pub latency_ms: f32,

    // -- window geometry (screen coords of the game window) --
    pub window_x: f64,
    pub window_y: f64,
    pub window_w: f64,
    pub window_h: f64,
    pub monitor_name: Option<String>,

    // -- inference diagnostics --
    pub inference_ms: f32,
    pub cuda_active: bool,

    // -- debug drawing --
    pub shapes: Vec<DetectedShape>,
    /// Debug pixel strip columns for visualizing internal element detection.
    pub debug_strips: Vec<DebugStrip>,

    // -- brain automation --
    /// Controller phase string (e.g. "SKILL_CHECK"). Empty = no automation.
    pub controller_phase: String,
    /// Active brain name (e.g. "neural"). Empty = no brain.
    pub brain_name: String,
    /// Brain's current action (e.g. "Press"). Empty = no action.
    pub brain_action: String,
    /// Debug info from the brain (inputs, reward, weights).
    pub brain_debug: Option<crate::brain::BrainDebugInfo>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            frame: None,
            phase: "idle".into(),
            bar_x: 0.0,
            bar_y: 0.0,
            dot_x: 0.0,
            dot_y: 0.0,
            bar_vx: 0.0,
            bar_vy: 0.0,
            dot_vx: 0.0,
            dot_vy: 0.0,
            progress: 0.0,
            fps: 0.0,
            latency_ms: 0.0,
            window_x: 0.0,
            window_y: 0.0,
            window_w: 0.0,
            window_h: 0.0,
            monitor_name: None,
            inference_ms: 0.0,
            cuda_active: false,
            shapes: Vec::new(),
            debug_strips: Vec::new(),
            controller_phase: String::new(),
            brain_name: String::new(),
            brain_action: String::new(),
            brain_debug: None,
        }
    }
}

// ---------------------------------------------------------------------------
// OverlayApp
// ---------------------------------------------------------------------------

/// Wrapper around the GTK4 application that drives the overlay.
pub struct OverlayApp {
    config: OverlayConfig,
    receiver: async_channel::Receiver<OverlayState>,
}

impl OverlayApp {
    /// Create a new overlay application.
    ///
    /// * `config`   -- overlay configuration (anchor, size, ...).
    /// * `receiver` -- channel that supplies [`OverlayState`] snapshots from
    ///                 the capture / vision pipeline.
    pub fn new(config: &OverlayConfig, receiver: async_channel::Receiver<OverlayState>) -> Self {
        Self {
            config: config.clone(),
            receiver,
        }
    }

    /// Run the GTK4 main loop.  **Must be called on the main thread.**
    /// This function blocks until the application exits.
    pub fn run(self) {
        let app = gtk4::Application::builder()
            .application_id("com.idlefishing.overlay")
            .build();

        let config = self.config.clone();
        let receiver = self.receiver.clone();

        app.connect_activate(move |app| {
            Self::on_activate(app, &config, &receiver);
        });

        // Install a GLib-level SIGINT handler so Ctrl+C quits the GTK loop.
        {
            let app_weak = app.downgrade();
            glib::unix_signal_add_local(libc::SIGINT, move || {
                tracing::info!("SIGINT received, quitting overlay");
                if let Some(app) = app_weak.upgrade() {
                    app.quit();
                }
                glib::ControlFlow::Break
            });
        }

        // Run with empty args -- the CLI is handled by clap, not GTK.
        app.run_with_args::<String>(&[]);
    }

    // -- private helpers ----------------------------------------------------

    fn on_activate(
        app: &gtk4::Application,
        _config: &OverlayConfig,
        receiver: &async_channel::Receiver<OverlayState>,
    ) {
        let window = gtk4::ApplicationWindow::builder()
            .application(app)
            .title("idlefishing overlay")
            .build();

        // -- layer-shell setup: positioned overlay matching game window ------
        window.init_layer_shell();
        window.set_layer(gtk4_layer_shell::Layer::Overlay);
        window.set_exclusive_zone(-1);
        window.set_keyboard_mode(gtk4_layer_shell::KeyboardMode::None);
        window.set_namespace("idlefishing-overlay");

        // Anchor top-left only; we position via margins.
        {
            use gtk4_layer_shell::Edge;
            window.set_anchor(Edge::Top, true);
            window.set_anchor(Edge::Left, true);
            window.set_anchor(Edge::Bottom, false);
            window.set_anchor(Edge::Right, false);
        }

        // Start small; will be resized once geometry arrives.
        window.set_default_size(1, 1);

        // -- transparency via CSS -------------------------------------------
        let css_provider = gtk4::CssProvider::new();
        css_provider.load_from_data("* { background: transparent; }");
        gtk4::style_context_add_provider_for_display(
            &gtk4::prelude::WidgetExt::display(&window),
            &css_provider,
            gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
        window.set_css_classes(&["transparent"]);

        // -- drawing area (sized to match game window) -------------------------
        let drawing_area = gtk4::DrawingArea::new();

        // Shared state that the draw callback and the channel poller both touch.
        let state: Rc<RefCell<OverlayState>> = Rc::new(RefCell::new(OverlayState::default()));

        // Draw callback
        {
            let state = Rc::clone(&state);
            drawing_area.set_draw_func(move |_area, cr, width, height| {
                let st = state.borrow();
                renderer::render(cr, width as f64, height as f64, &st);
            });
        }

        window.set_child(Some(&drawing_area));

        // -- channel polling + window repositioning -------------------------
        {
            let state = Rc::clone(&state);
            let da = drawing_area.clone();
            let win = window.clone();
            let rx = receiver.clone();

            // Track current geometry to avoid redundant resize calls.
            let cur_geom: Rc<RefCell<(i32, i32, i32, i32)>> =
                Rc::new(RefCell::new((0, 0, 0, 0)));
            let cur_monitor: Rc<RefCell<Option<String>>> =
                Rc::new(RefCell::new(None));

            glib::timeout_add_local(Duration::from_millis(16), move || {
                // Drain the channel, keeping only the most recent state.
                let mut latest: Option<OverlayState> = None;
                while let Ok(s) = rx.try_recv() {
                    latest = Some(s);
                }
                if let Some(s) = latest {
                    // Resize overlay to match the PipeWire frame dimensions
                    // (the actual captured content), and position using hyprctl
                    // window coordinates. This avoids hyprctl reporting wrong
                    // sizes due to decorations or scaling.
                    let (fw, fh) = if let Some(ref frame) = s.frame {
                        (frame.width() as i32, frame.height() as i32)
                    } else {
                        (s.window_w as i32, s.window_h as i32)
                    };
                    if fw > 0 && fh > 0 && s.window_w > 0.0 {
                        let new_geom = (
                            s.window_x as i32,
                            s.window_y as i32,
                            fw,
                            fh,
                        );
                        let mut cur = cur_geom.borrow_mut();
                        if *cur != new_geom {
                            use gtk4_layer_shell::Edge;
                            win.set_margin(Edge::Top, new_geom.1);
                            win.set_margin(Edge::Left, new_geom.0);
                            da.set_content_width(new_geom.2);
                            da.set_content_height(new_geom.3);
                            *cur = new_geom;
                        }
                    }

                    // Target the correct monitor for the overlay.
                    if s.monitor_name != *cur_monitor.borrow() {
                        if let Some(ref mon_name) = s.monitor_name {
                            use gtk4::gdk;
                            use gtk4::prelude::*;
                            let display = gtk4::prelude::WidgetExt::display(&win);
                            let monitors = display.monitors();
                            for i in 0..monitors.n_items() {
                                if let Some(obj) = monitors.item(i) {
                                    if let Ok(monitor) = obj.downcast::<gdk::Monitor>() {
                                        if let Some(conn) = monitor.connector() {
                                            if conn.as_str() == mon_name.as_str() {
                                                win.set_monitor(&monitor);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        *cur_monitor.borrow_mut() = s.monitor_name.clone();
                    }

                    *state.borrow_mut() = s;
                    da.queue_draw();
                }
                glib::ControlFlow::Continue
            });
        }

        // Make the overlay click-through by setting an empty input region
        // once the window surface is available.
        window.connect_realize(|win| {
            if let Some(surface) = win.surface() {
                let empty_region = cairo::Region::create();
                surface.set_input_region(&empty_region);
            }
        });

        window.present();
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run the overlay on the **main thread**.  This function blocks until the
/// GTK4 application exits.
///
/// Typical usage from `main()`:
///
/// ```ignore
/// let (tx, rx) = async_channel::bounded::<OverlayState>(4);
/// // spawn vision pipeline on another thread, sending OverlayState via tx
/// overlay::run_overlay(&config.overlay, rx);
/// ```
pub fn run_overlay(config: &OverlayConfig, receiver: async_channel::Receiver<OverlayState>) {
    let app = OverlayApp::new(config, receiver);
    app.run();
}
