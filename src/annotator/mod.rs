//! GTK4 annotation corrector for training data.
//!
//! Opens a window showing captured training images with draggable bounding-box
//! corners. Exports corrected labels as both JSON sidecars and YOLO `.txt` files.

mod types;
mod utils;
mod charts;
mod dialogs;
mod profiler;
mod state;
use types::*;
use utils::*;
use profiler::*;
use state::*;
mod drawing;
mod detector;
mod agent;
use drawing::*;
use detector::*;
use agent::*;

use gtk4::glib;
use gtk4::prelude::*;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use crate::config::{AnnotatorMode, BrainActive, ProfilerScalar};

use crate::runtime::ProfilerCaptureFrame;


// ---------------------------------------------------------------------------
// GTK4 Application
// ---------------------------------------------------------------------------

/// Run the annotation corrector. Blocks until the window is closed.
pub fn run_correct(data_dir: PathBuf) {
    let app = gtk4::Application::builder()
        .application_id("com.idlefishing.annotator")
        .build();

    let data_dir_clone = data_dir.clone();
    app.connect_activate(move |app| {
        build_ui(app, data_dir_clone.clone());
    });

    app.run_with_args::<String>(&[]);
}

fn build_ui(app: &gtk4::Application, data_dir: PathBuf) {
    let window = gtk4::ApplicationWindow::builder()
        .application(app)
        .title("idlefishing - Annotation Corrector")
        .default_width(1280)
        .default_height(800)
        .build();

    let state = Rc::new(RefCell::new(AnnotatorState::new(data_dir)));

    // Load first image/frame for the active mode
    {
        let mut st = state.borrow_mut();
        match st.training_mode {
            TrainingMode::Profiler => st.profiler.load_current(),
            _ => st.load_current(),
        }
    }

    // Main vertical box
    let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 0);

    // Drawing area (fills most of window)
    let drawing_area = gtk4::DrawingArea::new();
    drawing_area.set_vexpand(true);
    drawing_area.set_hexpand(true);

    // Human override channel for Agent mode click-to-fish
    let human_override_tx: Rc<RefCell<Option<std::sync::mpsc::Sender<bool>>>> =
        Rc::new(RefCell::new(None));

    // Draw callback
    {
        let state = Rc::clone(&state);
        drawing_area.set_draw_func(move |_area, cr, width, height| {
            draw_annotator(cr, width as f64, height as f64, &state.borrow());
        });
    }

    // --- Agent mode: click-to-fish gesture ---
    {
        let state_press = Rc::clone(&state);
        let human_tx_press = Rc::clone(&human_override_tx);
        let da_press = drawing_area.clone();
        let state_release = Rc::clone(&state);
        let human_tx_release = Rc::clone(&human_override_tx);
        let da_release = drawing_area.clone();
        let gesture = gtk4::GestureClick::new();
        gesture.set_button(1); // left click only
        gesture.connect_pressed(move |_gesture, _n_press, _x, _y| {
            let st = state_press.borrow();
            if st.training_mode != TrainingMode::Agent || !st.pipeline_running {
                return;
            }
            drop(st);
            // Feed brain override channel — the runtime dispatches the actual
            // press/release via brain.human_action(), so no InputClient here.
            if let Some(ref tx) = *human_tx_press.borrow() {
                let _ = tx.send(true);
            }
            state_press.borrow_mut().agent_pressing = true;
            da_press.queue_draw();
        });

        gesture.connect_released(move |_gesture, _n_press, _x, _y| {
            let st = state_release.borrow();
            if st.training_mode != TrainingMode::Agent || !st.pipeline_running {
                return;
            }
            drop(st);
            if let Some(ref tx) = *human_tx_release.borrow() {
                let _ = tx.send(false);
            }
            state_release.borrow_mut().agent_pressing = false;
            da_release.queue_draw();
        });

        drawing_area.add_controller(gesture);
    }

    // --- Mouse event controllers ---

    // Store the drag start position so we can compute absolute coords during drag
    let drag_start: Rc<RefCell<(f64, f64)>> = Rc::new(RefCell::new((0.0, 0.0)));

    // Left-click drag for moving corners (GestureDrag properly tracks the sequence)
    let drag_ctrl = gtk4::GestureDrag::new();
    drag_ctrl.set_button(1); // left button only

    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        let drag_start = Rc::clone(&drag_start);
        drag_ctrl.connect_drag_begin(move |_gesture, wx, wy| {
            *drag_start.borrow_mut() = (wx, wy);
            let mut st = state.borrow_mut();
            if st.training_mode == TrainingMode::Profiler {
                // In profiler mode, left-click sets the active scalar
                st.profiler.is_labeling = true;
                let norm = profiler_cursor_to_norm(&st.profiler, st.zoom, st.pan_y, wx, wy, da.width() as f64, da.height() as f64);
                if let Some(n) = norm {
                    st.profiler.set_scalar(n);
                }
                da.queue_draw();
                return;
            }
            let widget_w = da.width() as f64;
            let widget_h = da.height() as f64;
            let (ix, iy) =
                st.widget_to_image(wx, wy, widget_w, widget_h);
            // Priority: corner > edge > quad pan
            if let Some((ai, ci)) = st.find_corner_at(ix, iy, widget_w, widget_h) {
                st.dragging = Some(DragMode::Corner(ai, ci));
            } else if let Some((ai, ei)) = st.find_edge_at(ix, iy, widget_w, widget_h) {
                st.dragging = Some(DragMode::Edge(ai, ei, ix, iy));
            } else if let Some(ai) = st.find_annotation_at(ix, iy) {
                st.dragging = Some(DragMode::Pan(ai, ix, iy));
            }
        });
    }

    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        let drag_start = Rc::clone(&drag_start);
        drag_ctrl.connect_drag_update(move |_gesture, offset_x, offset_y| {
            let mut st = state.borrow_mut();
            if st.training_mode == TrainingMode::Profiler {
                if st.profiler.is_labeling {
                    let (start_x, start_y) = *drag_start.borrow();
                    let wy = start_y + offset_y;
                    let wx = start_x + offset_x;
                    let norm = profiler_cursor_to_norm(&st.profiler, st.zoom, st.pan_y, wx, wy, da.width() as f64, da.height() as f64);
                    if let Some(n) = norm {
                        st.profiler.set_scalar(n);
                    }
                    da.queue_draw();
                }
                return;
            }
            let Some(mode) = st.dragging else { return };
            let (start_x, start_y) = *drag_start.borrow();
            let wx = start_x + offset_x;
            let wy = start_y + offset_y;
            let widget_w = da.width() as f64;
            let widget_h = da.height() as f64;
            let (ix, iy) =
                st.widget_to_image(wx, wy, widget_w, widget_h);
            let ix = ix.clamp(0.0, st.img_width as f64);
            let iy = iy.clamp(0.0, st.img_height as f64);

            match mode {
                DragMode::Corner(ai, ci) => {
                    if ai < st.annotations.len() {
                        st.annotations[ai].corners[ci] = [ix, iy];
                        st.modified = true;
                        da.queue_draw();
                    }
                }
                DragMode::Edge(ai, ei, last_ix, last_iy) => {
                    if ai < st.annotations.len() {
                        let corners = &st.annotations[ai].corners;
                        let ci = ei;
                        let cj = (ei + 1) % 4;
                        let prev = (ei + 3) % 4; // corner before ci
                        let next = (ei + 2) % 4; // corner after cj

                        // Tangent at ci: direction of neighbor edge pointing away
                        // (from prev toward ci, extended beyond ci)
                        let d0x = corners[ci][0] - corners[prev][0];
                        let d0y = corners[ci][1] - corners[prev][1];
                        let d0_len = (d0x * d0x + d0y * d0y).sqrt();

                        // Tangent at cj: direction of neighbor edge pointing away
                        // (from next toward cj, extended beyond cj)
                        let d1x = corners[cj][0] - corners[next][0];
                        let d1y = corners[cj][1] - corners[next][1];
                        let d1_len = (d1x * d1x + d1y * d1y).sqrt();

                        if d0_len > 1e-6 && d1_len > 1e-6 {
                            // Average the two normalized tangents
                            let avg_x = d0x / d0_len + d1x / d1_len;
                            let avg_y = d0y / d0_len + d1y / d1_len;
                            let avg_len = (avg_x * avg_x + avg_y * avg_y).sqrt();

                            if avg_len > 1e-6 {
                                let nx = avg_x / avg_len;
                                let ny = avg_y / avg_len;

                                // Project mouse delta onto the average tangent
                                let mouse_dx = ix - last_ix;
                                let mouse_dy = iy - last_iy;
                                let proj = mouse_dx * nx + mouse_dy * ny;

                                // Move both corners of this edge along the tangent
                                let shift_x = nx * proj;
                                let shift_y = ny * proj;
                                st.annotations[ai].corners[ci][0] += shift_x;
                                st.annotations[ai].corners[ci][1] += shift_y;
                                st.annotations[ai].corners[cj][0] += shift_x;
                                st.annotations[ai].corners[cj][1] += shift_y;
                            }
                        }
                        st.dragging = Some(DragMode::Edge(ai, ei, ix, iy));
                        st.modified = true;
                        da.queue_draw();
                    }
                }
                DragMode::Pan(ai, last_ix, last_iy) => {
                    if ai < st.annotations.len() {
                        let dx = ix - last_ix;
                        let dy = iy - last_iy;
                        for corner in &mut st.annotations[ai].corners {
                            corner[0] += dx;
                            corner[1] += dy;
                        }
                        st.dragging = Some(DragMode::Pan(ai, ix, iy));
                        st.modified = true;
                        da.queue_draw();
                    }
                }
            }
        });
    }

    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        drag_ctrl.connect_drag_end(move |_gesture, _offset_x, _offset_y| {
            let mut st = state.borrow_mut();
            if st.training_mode == TrainingMode::Profiler {
                st.profiler.is_labeling = false;
                da.queue_draw();
                return;
            }
            if st.dragging.is_some() {
                st.dragging = None;
                da.queue_draw();
            }
        });
    }

    drawing_area.add_controller(drag_ctrl);

    // Right-click: cycle class on existing quad, or spawn new box if clicking empty space
    let right_click_ctrl = gtk4::GestureClick::new();
    right_click_ctrl.set_button(3);
    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        right_click_ctrl.connect_pressed(move |_gesture, _n_press, wx, wy| {
            let mut st = state.borrow_mut();
            if st.training_mode == TrainingMode::Profiler {
                // In profiler mode: right-click near a scalar line removes it
                let widget_w = da.width() as f64;
                let widget_h = da.height() as f64;
                if let Some(norm) = profiler_cursor_to_norm(&st.profiler, st.zoom, st.pan_y, wx, wy, widget_w, widget_h) {
                    if let Some(path) = st.profiler.current_frame().map(|p| p.to_path_buf()) {
                        let grab_thresh = 0.02; // ~5 pixels at typical scale
                        if let Some(label) = st.profiler.labels.get_mut(&path) {
                            // Find the closest scalar line and remove it if within threshold
                            let mut closest: Option<(ProfilerScalar, f32)> = None;
                            if let Some(bt) = label.bar_top {
                                let dist = (norm - bt).abs();
                                if dist < grab_thresh {
                                    closest = Some((ProfilerScalar::BarTop, dist));
                                }
                            }
                            if let Some(bb) = label.bar_bottom {
                                let dist = (norm - bb).abs();
                                if dist < grab_thresh && closest.map_or(true, |(_, d)| dist < d) {
                                    closest = Some((ProfilerScalar::BarBottom, dist));
                                }
                            }
                            if let Some(f) = label.fish {
                                let dist = (norm - f).abs();
                                if dist < grab_thresh && closest.map_or(true, |(_, d)| dist < d) {
                                    closest = Some((ProfilerScalar::Fish, dist));
                                }
                            }
                            if let Some((scalar, _)) = closest {
                                match scalar {
                                    ProfilerScalar::BarTop => label.bar_top = None,
                                    ProfilerScalar::BarBottom => label.bar_bottom = None,
                                    ProfilerScalar::Fish => label.fish = None,
                                }
                                label.modified = true;
                                da.queue_draw();
                            }
                        }
                    }
                }
                return;
            }
            let widget_w = da.width() as f64;
            let widget_h = da.height() as f64;
            let (ix, iy) =
                st.widget_to_image(wx, wy, widget_w, widget_h);
            if let Some(ai) = st.find_annotation_at(ix, iy) {
                // On a quad: cycle class (bite→skillbar→progressbar→delete)
                let current_class = st.annotations[ai].class;
                if current_class >= 2 {
                    st.annotations.remove(ai);
                } else {
                    let new_class = current_class + 1;
                    st.annotations[ai].class = new_class;
                    st.annotations[ai].label = CLASS_NAMES[new_class as usize].to_string();
                }
                st.modified = true;
                da.queue_draw();
            } else {
                // Empty space: spawn a new box at click position
                let cix = ix.clamp(0.0, st.img_width as f64);
                let ciy = iy.clamp(0.0, st.img_height as f64);
                st.add_box_at(cix, ciy, widget_w, widget_h);
                da.queue_draw();
            }
        });
    }
    drawing_area.add_controller(right_click_ctrl);

    // Middle-click drag: pan the view
    let pan_start: Rc<RefCell<(f64, f64, f64, f64)>> = Rc::new(RefCell::new((0.0, 0.0, 0.0, 0.0)));
    let pan_ctrl = gtk4::GestureDrag::new();
    pan_ctrl.set_button(2);
    {
        let state = Rc::clone(&state);
        let pan_start = Rc::clone(&pan_start);
        pan_ctrl.connect_drag_begin(move |_gesture, wx, wy| {
            let st = state.borrow();
            *pan_start.borrow_mut() = (wx, wy, st.pan_x, st.pan_y);
        });
    }
    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        let pan_start = Rc::clone(&pan_start);
        pan_ctrl.connect_drag_update(move |_gesture, offset_x, offset_y| {
            let mut st = state.borrow_mut();
            let (_, _, orig_pan_x, orig_pan_y) = *pan_start.borrow();
            st.pan_x = orig_pan_x + offset_x;
            st.pan_y = orig_pan_y + offset_y;
            da.queue_draw();
        });
    }
    drawing_area.add_controller(pan_ctrl);

    // Track cursor position for scroll-to-zoom
    let cursor_pos: Rc<RefCell<(f64, f64)>> = Rc::new(RefCell::new((640.0, 400.0)));
    let cursor_ctrl = gtk4::EventControllerMotion::new();
    {
        let cursor_pos = Rc::clone(&cursor_pos);
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        cursor_ctrl.connect_motion(move |_ctrl, wx, wy| {
            *cursor_pos.borrow_mut() = (wx, wy);
            let mut st = state.borrow_mut();
            if st.training_mode == TrainingMode::Profiler {
                st.profiler.cursor_y = wy;
                da.queue_draw();
            }
        });
    }
    drawing_area.add_controller(cursor_ctrl);

    // Scroll to zoom (centered on cursor)
    let scroll_ctrl = gtk4::EventControllerScroll::new(
        gtk4::EventControllerScrollFlags::VERTICAL,
    );
    {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        let cursor_pos = Rc::clone(&cursor_pos);
        scroll_ctrl.connect_scroll(move |_ctrl, _dx, dy| {
            let mut st = state.borrow_mut();
            let widget_w = da.width() as f64;
            let widget_h = da.height() as f64;
            let (wx, wy) = *cursor_pos.borrow();
            let factor = if dy < 0.0 { 1.15 } else { 1.0 / 1.15 };
            st.zoom_at(wx, wy, widget_w, widget_h, factor);
            da.queue_draw();
            glib::Propagation::Stop
        });
    }
    drawing_area.add_controller(scroll_ctrl);

    // Wrap drawing area in an overlay for floating Agent controls
    let drawing_overlay = gtk4::Overlay::new();
    drawing_overlay.set_child(Some(&drawing_area));
    drawing_overlay.set_vexpand(true);
    drawing_overlay.set_hexpand(true);
    vbox.append(&drawing_overlay);

    // --- Single toolbar ---
    let toolbar = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
    toolbar.set_margin_start(8);
    toolbar.set_margin_end(8);
    toolbar.set_margin_top(4);
    toolbar.set_margin_bottom(2);

    let overlay_btn = gtk4::ToggleButton::with_label("Overlay");
    overlay_btn.set_tooltip_text(Some("Show/hide the debug overlay window (requires Run)"));
    overlay_btn.set_sensitive(false); // Only available when Run is active
    let training_btn = gtk4::Button::with_label("Training...");
    let collect_btn = gtk4::Button::with_label("Collect...");
    collect_btn.set_tooltip_text(Some("Capture training data with mouse triggers"));

    let close_app_btn = gtk4::Button::with_label("Quit");
    close_app_btn.set_tooltip_text(Some("Close the application"));

    // --- Run split button: ToggleButton + MenuButton (settings dropup) ---
    let run_btn = gtk4::ToggleButton::with_label("Run");
    run_btn.set_tooltip_text(Some("Start/stop the capture + vision + controller pipeline"));

    let run_settings_btn = gtk4::MenuButton::new();
    run_settings_btn.set_direction(gtk4::ArrowType::Up);
    run_settings_btn.set_tooltip_text(Some("Pipeline settings"));
    let settings_popover = gtk4::Popover::new();
    settings_popover.set_position(gtk4::PositionType::Top);
    let settings_pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    settings_pop_box.set_margin_start(4);
    settings_pop_box.set_margin_end(4);
    settings_pop_box.set_margin_top(4);
    settings_pop_box.set_margin_bottom(4);

    // Per-class confidence sliders
    let cfg_for_sliders = crate::config::Config::load(PathBuf::from("config.toml")).unwrap_or_default();
    let bite_initial = cfg_for_sliders.vision.bite_confidence
        .unwrap_or(cfg_for_sliders.vision.detection_confidence);
    let bar_initial = cfg_for_sliders.vision.bar_confidence
        .unwrap_or(cfg_for_sliders.vision.detection_confidence);

    // Bite confidence slider
    let bite_label = gtk4::Label::new(Some("Bite"));
    let bite_value_label = gtk4::Label::new(Some(&format!("{:.2}", bite_initial)));
    let bite_scale = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, 0.05, 1.0, 0.05);
    bite_scale.set_value(bite_initial as f64);
    bite_scale.set_size_request(150, -1);
    let bite_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
    bite_row.append(&bite_label);
    bite_row.append(&bite_scale);
    bite_row.append(&bite_value_label);
    settings_pop_box.append(&bite_row);

    // Bar confidence slider
    let bar_label = gtk4::Label::new(Some("Bars"));
    let bar_value_label = gtk4::Label::new(Some(&format!("{:.2}", bar_initial)));
    let bar_scale = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, 0.05, 1.0, 0.05);
    bar_scale.set_value(bar_initial as f64);
    bar_scale.set_size_request(150, -1);
    let bar_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
    bar_row.append(&bar_label);
    bar_row.append(&bar_scale);
    bar_row.append(&bar_value_label);
    settings_pop_box.append(&bar_row);

    // Overlay toggle
    overlay_btn.set_tooltip_text(Some("Show/hide the debug overlay window (requires Run)"));
    overlay_btn.set_sensitive(false);
    settings_pop_box.append(&overlay_btn);

    // Brain automation toggle
    let brain_toggle = gtk4::CheckButton::with_label("Brain");
    brain_toggle.set_tooltip_text(Some("Enable neural brain automation"));
    {
        let cfg_for_brain = crate::config::Config::load(PathBuf::from("config.toml")).unwrap_or_default();
        brain_toggle.set_active(cfg_for_brain.brain.active == BrainActive::Neural);
    }
    settings_pop_box.append(&brain_toggle);

    settings_popover.set_child(Some(&settings_pop_box));
    run_settings_btn.set_popover(Some(&settings_popover));

    let run_split = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
    run_split.add_css_class("linked");
    run_split.append(&run_btn);
    run_split.append(&run_settings_btn);

    // --- Training mode selector (Detector / Profiler / Agent) ---
    let mode_menu_btn = gtk4::MenuButton::new();
    mode_menu_btn.set_direction(gtk4::ArrowType::Up);
    mode_menu_btn.set_label("Detector");
    mode_menu_btn.set_tooltip_text(Some("Training mode: Detector, Profiler, or Agent"));
    let mode_popover = gtk4::Popover::new();
    mode_popover.set_position(gtk4::PositionType::Top);
    let mode_pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
    mode_pop_box.set_margin_start(4);
    mode_pop_box.set_margin_end(4);
    mode_pop_box.set_margin_top(4);
    mode_pop_box.set_margin_bottom(4);
    let mode_detector_btn = gtk4::Button::with_label("Detector");
    mode_detector_btn.set_tooltip_text(Some("YOLO bounding-box annotation"));
    let mode_profiler_btn = gtk4::Button::with_label("Profiler");
    mode_profiler_btn.set_tooltip_text(Some("Bar analysis scalar labeling"));
    let mode_agent_btn = gtk4::Button::with_label("Agent");
    mode_agent_btn.set_tooltip_text(Some("Neural brain settings and live training stats"));
    mode_agent_btn.set_sensitive(true);
    mode_pop_box.append(&mode_detector_btn);
    mode_pop_box.append(&mode_profiler_btn);
    mode_pop_box.append(&mode_agent_btn);
    mode_popover.set_child(Some(&mode_pop_box));
    mode_menu_btn.set_popover(Some(&mode_popover));

    // --- Scalar selector (Bar Top / Bar Bottom / Fish) — profiler only ---
    let scalar_menu_btn = gtk4::MenuButton::new();
    scalar_menu_btn.set_direction(gtk4::ArrowType::Up);
    scalar_menu_btn.set_label("Fish");
    scalar_menu_btn.set_tooltip_text(Some("Which scalar to place (1 / 2 / 3 keys)"));
    scalar_menu_btn.set_visible(false); // hidden unless in Profiler mode
    let scalar_popover = gtk4::Popover::new();
    scalar_popover.set_position(gtk4::PositionType::Top);
    let scalar_pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
    scalar_pop_box.set_margin_start(4);
    scalar_pop_box.set_margin_end(4);
    scalar_pop_box.set_margin_top(4);
    scalar_pop_box.set_margin_bottom(4);
    let scalar_bartop_btn = gtk4::Button::with_label("1: Bar Top");
    let scalar_barbottom_btn = gtk4::Button::with_label("2: Bar Bottom");
    let scalar_fish_btn = gtk4::Button::with_label("3: Fish");
    scalar_pop_box.append(&scalar_bartop_btn);
    scalar_pop_box.append(&scalar_barbottom_btn);
    scalar_pop_box.append(&scalar_fish_btn);
    scalar_popover.set_child(Some(&scalar_pop_box));
    scalar_menu_btn.set_popover(Some(&scalar_popover));

    // --- Model management dropup (Agent mode only) ---
    let model_menu_btn = gtk4::MenuButton::new();
    model_menu_btn.set_direction(gtk4::ArrowType::Up);
    model_menu_btn.set_tooltip_text(Some("Brain model management"));
    model_menu_btn.set_visible(false); // hidden unless in Agent mode
    {
        let cfg = crate::config::Config::load(PathBuf::from("config.toml")).unwrap_or_default();
        let p = std::path::Path::new(&cfg.brain.model_path);
        let label = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| cfg.brain.model_path.to_string_lossy().into_owned());
        model_menu_btn.set_label(&label);
    }
    let model_popover = gtk4::Popover::new();
    model_popover.set_position(gtk4::PositionType::Top);
    let model_pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    model_pop_box.set_margin_start(6);
    model_pop_box.set_margin_end(6);
    model_pop_box.set_margin_top(6);
    model_pop_box.set_margin_bottom(6);

    // Helper: populate the model list box from models/ directory
    let model_list_box = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
    model_pop_box.append(&model_list_box);

    let new_model_btn = gtk4::Button::with_label("New Model");
    new_model_btn.set_tooltip_text(Some("Create a new model entry"));
    model_pop_box.append(&new_model_btn);

    model_popover.set_child(Some(&model_pop_box));
    model_menu_btn.set_popover(Some(&model_popover));

    // Repopulate model list each time the popover opens
    {
        let model_list_box = model_list_box.clone();
        let model_menu_btn_ref = model_menu_btn.clone();
        let model_popover_ref = model_popover.clone();
        let window_ref = window.clone();
        let annotator_state = Rc::clone(&state);
        model_popover.connect_show(move |_popover| {
            // Clear previous children
            while let Some(child) = model_list_box.first_child() {
                model_list_box.remove(&child);
            }
            // Scan models/brains/ directory for agent *.safetensors files
            let brains_dir = std::path::Path::new("models/brains");
            let _ = std::fs::create_dir_all(brains_dir);
            let mut entries: Vec<PathBuf> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(brains_dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.extension().map(|e| e == "safetensors").unwrap_or(false) {
                        entries.push(path);
                    }
                }
            }
            entries.sort();

            // Current model path from config
            let current_model = crate::config::Config::load(PathBuf::from("config.toml"))
                .map(|c| c.brain.model_path.clone())
                .unwrap_or_default();

            for entry_path in entries {
                let fname = entry_path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);

                let select_btn = gtk4::Button::with_label(&fname);
                select_btn.set_hexpand(true);
                let is_active = entry_path.to_string_lossy() == current_model.to_string_lossy()
                    || format!("{}", entry_path.display()) == current_model.to_string_lossy().as_ref();
                if is_active {
                    select_btn.add_css_class("suggested-action");
                }
                let train_btn = gtk4::Button::with_label("\u{25B6}");
                train_btn.set_tooltip_text(Some("Train this model"));
                let rename_btn = gtk4::Button::with_label("\u{270E}");
                rename_btn.set_tooltip_text(Some("Rename this model"));
                let delete_btn = gtk4::Button::with_label("\u{00d7}");
                delete_btn.set_tooltip_text(Some("Delete this model file"));

                row.append(&select_btn);
                row.append(&train_btn);
                row.append(&rename_btn);
                row.append(&delete_btn);
                model_list_box.append(&row);

                // Select handler
                {
                    let entry_path = entry_path.clone();
                    let menu_btn = model_menu_btn_ref.clone();
                    let popover = model_popover_ref.clone();
                    let fname = fname.clone();
                    select_btn.connect_clicked(move |_| {
                        if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                            cfg.brain.model_path = entry_path.clone();
                            if let Err(e) = cfg.save("config.toml") {
                                tracing::warn!("Failed to save model selection: {:#}", e);
                            }
                        }
                        menu_btn.set_label(&fname);
                        popover.popdown();
                    });
                }

                // Train handler: select model + open simulation dialog
                {
                    let entry_path = entry_path.clone();
                    let menu_btn = model_menu_btn_ref.clone();
                    let popover = model_popover_ref.clone();
                    let fname = fname.clone();
                    let window_for_train = window_ref.clone();
                    let annotator_state_for_train = Rc::clone(&annotator_state);
                    train_btn.connect_clicked(move |_| {
                        let model_path = format!("{}", entry_path.display());
                        // Select this model in config
                        if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                            cfg.brain.model_path = model_path.clone().into();
                            let _ = cfg.save("config.toml");
                        }
                        menu_btn.set_label(&fname);
                        popover.popdown();

                        open_simulation_dialog(
                            &window_for_train,
                            model_path,
                            Rc::clone(&annotator_state_for_train),
                        );
                    });
                }

                // Rename handler: replaces row content with inline edit
                {
                    let entry_path = entry_path.clone();
                    let menu_btn = model_menu_btn_ref.clone();
                    let popover = model_popover_ref.clone();
                    let row_ref = row.clone();
                    let select_btn_ref = select_btn.clone();
                    let rename_btn_ref = rename_btn.clone();
                    let delete_btn_ref = delete_btn.clone();
                    rename_btn.connect_clicked(move |_| {
                        // Hide normal row content
                        select_btn_ref.set_visible(false);
                        rename_btn_ref.set_visible(false);
                        delete_btn_ref.set_visible(false);

                        // Stem without .safetensors extension
                        let stem = entry_path.file_stem()
                            .unwrap_or_default().to_string_lossy().into_owned();

                        let entry = gtk4::Entry::new();
                        entry.set_text(&stem);
                        entry.set_hexpand(true);
                        let save_btn = gtk4::Button::with_label("Save");
                        let cancel_btn = gtk4::Button::with_label("Cancel");

                        row_ref.append(&entry);
                        row_ref.append(&save_btn);
                        row_ref.append(&cancel_btn);
                        entry.grab_focus();

                        // Cancel: restore original row
                        {
                            let select_btn = select_btn_ref.clone();
                            let rename_btn = rename_btn_ref.clone();
                            let delete_btn = delete_btn_ref.clone();
                            let entry_ref = entry.clone();
                            let save_ref = save_btn.clone();
                            let cancel_ref = cancel_btn.clone();
                            let row = row_ref.clone();
                            cancel_btn.connect_clicked(move |_| {
                                row.remove(&entry_ref);
                                row.remove(&save_ref);
                                row.remove(&cancel_ref);
                                select_btn.set_visible(true);
                                rename_btn.set_visible(true);
                                delete_btn.set_visible(true);
                            });
                        }

                        // Save: rename file on disk, update config if active
                        {
                            let entry_path = entry_path.clone();
                            let menu_btn = menu_btn.clone();
                            let popover = popover.clone();
                            save_btn.connect_clicked(move |_| {
                                let new_stem = entry.text().to_string().trim().to_string();
                                if new_stem.is_empty() {
                                    return;
                                }
                                let new_name = if new_stem.ends_with(".safetensors") {
                                    new_stem
                                } else {
                                    format!("{}.safetensors", new_stem)
                                };
                                let new_path = entry_path.parent()
                                    .unwrap_or(std::path::Path::new("models/brains"))
                                    .join(&new_name);

                                if new_path == entry_path {
                                    popover.popdown();
                                    popover.popup();
                                    return;
                                }

                                if let Err(e) = std::fs::rename(&entry_path, &new_path) {
                                    tracing::warn!("Failed to rename model: {:#}", e);
                                    return;
                                }

                                // Update config if this was the active model
                                if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                                    if cfg.brain.model_path == entry_path {
                                        cfg.brain.model_path = new_path.clone();
                                        let _ = cfg.save("config.toml");
                                    }
                                }
                                menu_btn.set_label(&new_name);
                                // Refresh list
                                popover.popdown();
                                popover.popup();
                            });
                        }
                    });
                }

                // Delete handler with confirmation
                {
                    let entry_path = entry_path.clone();
                    let window_ref = window_ref.clone();
                    let menu_btn = model_menu_btn_ref.clone();
                    let popover = model_popover_ref.clone();
                    delete_btn.connect_clicked(move |_| {
                        let fname = entry_path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                        #[allow(deprecated)]
                        let confirm = gtk4::MessageDialog::new(
                            Some(&window_ref),
                            gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
                            gtk4::MessageType::Warning,
                            gtk4::ButtonsType::YesNo,
                            &format!("Delete model '{}'?\n\nThis cannot be undone.", fname),
                        );
                        let entry_path = entry_path.clone();
                        let popover = popover.clone();
                        let menu_btn = menu_btn.clone();
                        #[allow(deprecated)]
                        confirm.connect_response(move |dlg, resp| {
                            if resp == gtk4::ResponseType::Yes {
                                // Check if this was the active model
                                let was_active = crate::config::Config::load(PathBuf::from("config.toml"))
                                    .map(|c| c.brain.model_path == format!("{}", entry_path.display()))
                                    .unwrap_or(false);

                                if let Err(e) = std::fs::remove_file(&entry_path) {
                                    tracing::warn!("Failed to delete model file: {:#}", e);
                                }

                                if was_active {
                                    menu_btn.set_label("(none)");
                                }

                                // Refresh list
                                popover.popdown();
                                popover.popup();
                            }
                            dlg.close();
                        });
                        confirm.show();
                    });
                }
            }
        });
    }

    // New Model button handler
    {
        let model_menu_btn_ref = model_menu_btn.clone();
        let model_popover_ref = model_popover.clone();
        let window_for_new = window.clone();
        let annotator_state_for_new = Rc::clone(&state);
        new_model_btn.connect_clicked(move |_| {
            // Add an entry row with a text field inline
            let parent_box = model_pop_box.clone();
            let entry = gtk4::Entry::new();
            entry.set_placeholder_text(Some("model_name.safetensors"));
            let confirm_btn = gtk4::Button::with_label("Create");
            let inline_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
            inline_box.append(&entry);
            inline_box.append(&confirm_btn);
            // Insert before the New Model button
            parent_box.insert_child_after(&inline_box, Some(&model_list_box));

            let menu_btn = model_menu_btn_ref.clone();
            let popover = model_popover_ref.clone();
            let inline_box_ref = inline_box.clone();
            let parent_box_ref = parent_box.clone();
            let window_for_confirm = window_for_new.clone();
            let annotator_state_for_confirm = Rc::clone(&annotator_state_for_new);
            confirm_btn.connect_clicked(move |_| {
                let name = entry.text().to_string().trim().to_string();
                if name.is_empty() {
                    parent_box_ref.remove(&inline_box_ref);
                    return;
                }
                let name = if name.ends_with(".safetensors") {
                    name
                } else {
                    format!("{}.safetensors", name)
                };
                let model_path = format!("models/brains/{}", name);
                // Update config to point to the new model path
                let _ = std::fs::create_dir_all("models/brains");
                if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                    cfg.brain.model_path = model_path.clone().into();
                    if let Err(e) = cfg.save("config.toml") {
                        tracing::warn!("Failed to save new model path: {:#}", e);
                    }
                }
                menu_btn.set_label(&name);
                parent_box_ref.remove(&inline_box_ref);
                popover.popdown();

                // Open simulation pre-training dialog (weights saved on completion)
                open_simulation_dialog(
                    &window_for_confirm,
                    model_path,
                    Rc::clone(&annotator_state_for_confirm),
                );
            });
        });
    }

    // --- Profiler collect toggle (replaces Collect dialog in profiler mode) ---
    let profiler_collect_btn = gtk4::ToggleButton::with_label("Collect");
    profiler_collect_btn.set_tooltip_text(Some("Toggle stream capture of 20x256 profile images"));
    profiler_collect_btn.set_visible(false); // hidden unless in Profiler mode

    // --- Navigation: status, ccw, filename (image dropup), prev, next ---
    let status_label = gtk4::Label::new(Some(&state.borrow().status_text()));
    let ccw_label = gtk4::Label::new(None);
    ccw_label.set_markup("<span foreground='#FF8C00' weight='bold'></span>");

    let prev_btn = gtk4::Button::with_label("\u{2190} Prev");
    let next_btn = gtk4::Button::with_label("Next \u{2192}");

    // Filename as Image dropup MenuButton
    let image_menu_btn = gtk4::MenuButton::new();
    image_menu_btn.set_direction(gtk4::ArrowType::Up);
    image_menu_btn.set_tooltip_text(Some("Image operations (Save, Clear, Delete)"));
    {
        let st = state.borrow();
        if let Some(p) = st.current_image() {
            image_menu_btn.set_label(
                &p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy(),
            );
        } else {
            image_menu_btn.set_label("(no image)");
        }
    }
    let image_popover = gtk4::Popover::new();
    image_popover.set_position(gtk4::PositionType::Top);
    let image_pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    image_pop_box.set_margin_start(4);
    image_pop_box.set_margin_end(4);
    image_pop_box.set_margin_top(4);
    image_pop_box.set_margin_bottom(4);
    let save_btn = gtk4::Button::with_label("Save");
    let clear_btn = gtk4::Button::with_label("Clear");
    clear_btn.set_tooltip_text(Some("Remove all annotations from current image"));
    let delete_img_btn = gtk4::Button::with_label("Delete Image");
    delete_img_btn.set_tooltip_text(Some("Permanently delete this image and its labels (Shift+Delete)"));
    image_pop_box.append(&save_btn);
    image_pop_box.append(&clear_btn);
    image_pop_box.append(&delete_img_btn);
    image_popover.set_child(Some(&image_pop_box));
    image_menu_btn.set_popover(Some(&image_popover));

    // --- Assemble toolbar: left | center (expanding) | right ---
    // Left group
    toolbar.append(&run_split);
    toolbar.append(&mode_menu_btn);
    toolbar.append(&collect_btn);
    toolbar.append(&profiler_collect_btn);
    toolbar.append(&scalar_menu_btn);
    toolbar.append(&model_menu_btn);

    // Center group (expands to fill middle)
    let center_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    center_box.set_hexpand(true);
    center_box.set_halign(gtk4::Align::Center);
    center_box.append(&status_label);
    center_box.append(&ccw_label);
    center_box.append(&image_menu_btn);
    center_box.append(&prev_btn);
    center_box.append(&next_btn);
    toolbar.append(&center_box);

    // Right group
    toolbar.append(&training_btn);
    toolbar.append(&close_app_btn);
    vbox.append(&toolbar);

    // --- Agent mode controls: floating over drawing area at Live Stats position ---
    // Wrapper splits into left spacer (50%) + right controls (50%) to match
    // the draw_agent_page layout where Live Stats starts at width/2 + 20px.
    let agent_controls_wrapper = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
    agent_controls_wrapper.set_valign(gtk4::Align::Start);
    agent_controls_wrapper.set_margin_top(240);
    agent_controls_wrapper.set_visible(false);

    let agent_spacer = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
    agent_spacer.set_hexpand(true);
    agent_controls_wrapper.append(&agent_spacer);

    let agent_controls = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    agent_controls.set_hexpand(true);
    agent_controls.set_margin_start(20); // match Live Stats pad
    agent_controls.set_margin_end(20);
    agent_controls_wrapper.append(&agent_controls);

    // Style to match the dark Agent page
    let controls_css = gtk4::CssProvider::new();
    controls_css.load_from_data(
        ".agent-controls { background: transparent; } \
         .agent-controls label { color: rgba(153,153,179,1); font-family: monospace; font-size: 13px; } \
         .agent-controls scale { min-height: 14px; } \
         .agent-controls scale trough { min-height: 6px; background: rgba(60,60,70,0.8); } \
         .agent-controls scale highlight { background: rgba(100,130,170,0.9); } \
         .agent-controls scale slider { min-width: 12px; min-height: 12px; background: rgba(200,200,220,0.9); }"
    );
    gtk4::style_context_add_provider_for_display(
        &gtk4::prelude::WidgetExt::display(&drawing_area),
        &controls_css,
        gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION + 1,
    );
    agent_controls.add_css_class("agent-controls");

    // Recast timeout slider
    {
        let ctrl_cfg = crate::config::Config::load(PathBuf::from("config.toml"))
            .map(|c| c.controller)
            .unwrap_or_default();

        let label = gtk4::Label::new(Some("Recast timeout (s)"));
        label.set_halign(gtk4::Align::Start);
        label.set_tooltip_text(Some("Seconds to wait for a bite before recasting"));
        let scale = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, 0.0, 60.0, 0.1);
        scale.set_value(ctrl_cfg.waiting_for_bite_timeout as f64);
        scale.set_draw_value(true);
        scale.set_value_pos(gtk4::PositionType::Right);

        scale.connect_value_changed(move |s| {
            let val = s.value() as f32;
            if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                cfg.controller.waiting_for_bite_timeout = val;
                let _ = cfg.save(PathBuf::from("config.toml"));
            }
        });

        agent_controls.append(&label);
        agent_controls.append(&scale);
    }

    // Smoothing slider
    {
        let vis_cfg = crate::config::Config::load(PathBuf::from("config.toml"))
            .map(|c| c.vision)
            .unwrap_or_default();

        let label = gtk4::Label::new(Some("Smoothing"));
        label.set_halign(gtk4::Align::Start);
        label.set_tooltip_text(Some(
            "Position smoothing level. 0% = raw CNN output, 100% = maximum smoothing. Takes effect on pipeline restart.",
        ));
        let scale = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, 0.0, 100.0, 1.0);
        scale.set_value(vis_cfg.smoothing as f64);
        scale.set_draw_value(true);
        scale.set_value_pos(gtk4::PositionType::Right);

        scale.connect_value_changed(move |s| {
            let val = s.value() as f32;
            if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                cfg.vision.smoothing = val;
                let _ = cfg.save(PathBuf::from("config.toml"));
            }
        });

        agent_controls.append(&label);
        agent_controls.append(&scale);
    }

    drawing_overlay.add_overlay(&agent_controls_wrapper);

    // Shared profiler capture flag + sender (accessible from pipeline thread)
    let profiler_capture_flag: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let profiler_capture_tx: Arc<Mutex<Option<std::sync::mpsc::SyncSender<ProfilerCaptureFrame>>>> =
        Arc::new(Mutex::new(None));
    // Channel receiver (polled by glib timer when collect is active)
    let profiler_capture_rx: Rc<RefCell<Option<std::sync::mpsc::Receiver<ProfilerCaptureFrame>>>> =
        Rc::new(RefCell::new(None));

    // Shared state for the pipeline thread + overlay channel
    let pipeline_thread: Rc<RefCell<Option<std::thread::JoinHandle<()>>>> =
        Rc::new(RefCell::new(None));
    let pipeline_shutdown: Rc<RefCell<Option<Arc<Mutex<bool>>>>> =
        Rc::new(RefCell::new(None));
    // The overlay channel receiver, created when Run starts
    let overlay_rx: Rc<RefCell<Option<async_channel::Receiver<crate::overlay::OverlayState>>>> =
        Rc::new(RefCell::new(None));
    // The overlay window, created when Overlay is toggled on
    let overlay_window: Rc<RefCell<Option<gtk4::Window>>> =
        Rc::new(RefCell::new(None));
    // Shared per-class confidence thresholds for runtime adjustment
    let bite_conf_atomic: Rc<RefCell<Option<Arc<std::sync::atomic::AtomicU32>>>> =
        Rc::new(RefCell::new(None));
    let bar_conf_atomic: Rc<RefCell<Option<Arc<std::sync::atomic::AtomicU32>>>> =
        Rc::new(RefCell::new(None));

    // Suppress flag: prevents programmatic overlay toggle from saving to config.
    let overlay_save_suppress: Rc<Cell<bool>> = Rc::new(Cell::new(false));

    // Run toggle: start/stop capture + vision + controller pipeline
    {
        let pipeline_thread_ref = Rc::clone(&pipeline_thread);
        let pipeline_shutdown_ref = Rc::clone(&pipeline_shutdown);
        let overlay_rx_ref = Rc::clone(&overlay_rx);
        let overlay_btn = overlay_btn.clone();
        let overlay_window_ref = Rc::clone(&overlay_window);
        let suppress = Rc::clone(&overlay_save_suppress);
        let bite_conf_ref = Rc::clone(&bite_conf_atomic);
        let bar_conf_ref = Rc::clone(&bar_conf_atomic);
        let bite_scale_for_run = bite_scale.clone();
        let bar_scale_for_run = bar_scale.clone();
        let bite_value_label_for_run = bite_value_label.clone();
        let bar_value_label_for_run = bar_value_label.clone();
        let profiler_flag_for_run = profiler_capture_flag.clone();
        let profiler_tx_for_run = profiler_capture_tx.clone();
        let brain_toggle_for_run = brain_toggle.clone();
        let human_override_tx_for_run = Rc::clone(&human_override_tx);
        let state_for_run = Rc::clone(&state);
        let da_for_run = drawing_area.clone();
        // Shared pipeline_ready flag: set by runtime when all components are initialized.
        let pipeline_ready_flag: Rc<RefCell<Option<Arc<std::sync::atomic::AtomicBool>>>> =
            Rc::new(RefCell::new(None));
        let pipeline_ready_for_timer = Rc::clone(&pipeline_ready_flag);
        let state_for_timer = Rc::clone(&state_for_run);
        let da_for_timer = da_for_run.clone();
        let run_btn_for_timer = run_btn.clone();
        // Shared agent live data for debug diagram
        let agent_live_ref: Rc<RefCell<Option<Arc<std::sync::Mutex<crate::brain::AgentLiveData>>>>> =
            Rc::new(RefCell::new(None));
        let agent_live_for_timer = Rc::clone(&agent_live_ref);
        let state_for_live_timer = Rc::clone(&state_for_run);
        let da_for_live_timer = da_for_run.clone();
        // Timer: ~30fps poll of agent live data for debug diagram
        glib::timeout_add_local(std::time::Duration::from_millis(33), move || {
            if let Some(ref arc) = *agent_live_for_timer.borrow() {
                if let Ok(live) = arc.lock() {
                    let mut st = state_for_live_timer.borrow_mut();
                    if st.pipeline_running && st.training_mode == TrainingMode::Agent {
                        st.live_data = live.clone();
                        drop(st);
                        da_for_live_timer.queue_draw();
                    }
                }
            }
            glib::ControlFlow::Continue
        });
        // Timer: polls pipeline_ready flag to transition from Loading → Running
        glib::timeout_add_local(std::time::Duration::from_millis(200), move || {
            let ready = pipeline_ready_for_timer.borrow()
                .as_ref()
                .map_or(false, |f| f.load(std::sync::atomic::Ordering::Acquire));
            if ready {
                let mut st = state_for_timer.borrow_mut();
                if st.pipeline_loading && !st.pipeline_running {
                    st.pipeline_loading = false;
                    st.pipeline_running = true;
                    drop(st);
                    run_btn_for_timer.set_label("Stop");
                    da_for_timer.queue_draw();
                }
            }
            glib::ControlFlow::Continue
        });

        run_btn.connect_toggled(move |btn| {
            if btn.is_active() {
                btn.set_label("Loading...");
                state_for_run.borrow_mut().pipeline_loading = true;
                da_for_run.queue_draw();
                let flag = Arc::new(Mutex::new(false));
                *pipeline_shutdown_ref.borrow_mut() = Some(flag.clone());

                let (otx, orx) = async_channel::bounded::<crate::overlay::OverlayState>(4);
                *overlay_rx_ref.borrow_mut() = Some(orx);
                overlay_btn.set_sensitive(true);

                // Fresh config read — sliders sync to whatever is on disk.
                let mut config_for_conf = crate::config::Config::load(PathBuf::from("config.toml"))
                    .unwrap_or_default();
                config_for_conf.brain.active = if brain_toggle_for_run.is_active() {
                    BrainActive::Neural
                } else {
                    BrainActive::Off
                };
                let bite_val = config_for_conf.vision.bite_confidence
                    .unwrap_or(config_for_conf.vision.detection_confidence);
                let bar_val = config_for_conf.vision.bar_confidence
                    .unwrap_or(config_for_conf.vision.detection_confidence);

                // Update slider positions and labels to match loaded config.
                bite_scale_for_run.set_value(bite_val as f64);
                bite_value_label_for_run.set_text(&format!("{:.2}", bite_val));
                bar_scale_for_run.set_value(bar_val as f64);
                bar_value_label_for_run.set_text(&format!("{:.2}", bar_val));

                // Restore overlay state from config (suppress save on programmatic toggle).
                if config_for_conf.overlay.enabled {
                    suppress.set(true);
                    overlay_btn.set_active(true);
                    suppress.set(false);
                }

                // Create shared per-class confidence atomics from config
                let bite_atomic = Arc::new(std::sync::atomic::AtomicU32::new(
                    bite_val.to_bits(),
                ));
                let bar_atomic = Arc::new(std::sync::atomic::AtomicU32::new(
                    bar_val.to_bits(),
                ));
                *bite_conf_ref.borrow_mut() = Some(Arc::clone(&bite_atomic));
                *bar_conf_ref.borrow_mut() = Some(Arc::clone(&bar_atomic));

                let profiler_flag = profiler_flag_for_run.clone();
                let profiler_tx = profiler_tx_for_run.clone();

                // Create human override channel for click-to-fish
                let (ho_tx, ho_rx) = std::sync::mpsc::channel::<bool>();
                *human_override_tx_for_run.borrow_mut() = Some(ho_tx);

                // Pipeline ready flag: runtime sets this when all components are initialized
                let pipeline_ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
                *pipeline_ready_flag.borrow_mut() = Some(Arc::clone(&pipeline_ready));

                // Shared live data for agent debug diagram
                let agent_live = Arc::new(std::sync::Mutex::new(crate::brain::AgentLiveData::default()));
                *agent_live_ref.borrow_mut() = Some(Arc::clone(&agent_live));

                let handle = std::thread::Builder::new()
                    .name("pipeline-bg".into())
                    .spawn(move || {
                        let rt = match tokio::runtime::Runtime::new() {
                            Ok(rt) => rt,
                            Err(e) => {
                                tracing::error!("Failed to create Tokio runtime: {}", e);
                                return;
                            }
                        };
                        rt.block_on(async {
                            let config = config_for_conf;
                            let (_shutdown_watch_tx, shutdown_watch_rx) =
                                tokio::sync::watch::channel(false);

                            let shutdown_watch_tx = _shutdown_watch_tx;
                            let flag2 = flag.clone();
                            tokio::spawn(async move {
                                loop {
                                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                    if *flag2.lock().unwrap_or_else(|e| e.into_inner()) {
                                        let _ = shutdown_watch_tx.send(true);
                                        break;
                                    }
                                }
                            });

                            let handles = crate::runtime::RuntimeHandles {
                                bite_confidence: bite_atomic,
                                bar_confidence: bar_atomic,
                                profiler_capture_flag: profiler_flag,
                                profiler_capture_tx: profiler_tx,
                                human_override_rx: Some(ho_rx),
                                pipeline_ready,
                                agent_live,
                            };
                            if let Err(e) = crate::runtime::run_async(
                                config, otx, shutdown_watch_rx, handles,
                            ).await {
                                tracing::error!("Pipeline error: {}", e);
                            }
                        });
                    })
                    .ok();
                *pipeline_thread_ref.borrow_mut() = handle;
            } else {
                btn.set_label("Run");
                // Signal pipeline shutdown
                if let Some(flag) = pipeline_shutdown_ref.borrow().as_ref() {
                    *flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
                }
                let _ = pipeline_thread_ref.borrow_mut().take();
                // Turn off overlay if it's on (suppress save — don't overwrite user preference).
                if overlay_btn.is_active() {
                    suppress.set(true);
                    overlay_btn.set_active(false);
                    suppress.set(false);
                }
                overlay_btn.set_sensitive(false);
                *overlay_rx_ref.borrow_mut() = None;
                *bite_conf_ref.borrow_mut() = None;
                *bar_conf_ref.borrow_mut() = None;
                *human_override_tx_for_run.borrow_mut() = None;
                *pipeline_ready_flag.borrow_mut() = None;
                *agent_live_ref.borrow_mut() = None;
                {
                    let mut st = state_for_run.borrow_mut();
                    st.pipeline_loading = false;
                    st.pipeline_running = false;
                }
                da_for_run.queue_draw();
                // Close overlay window if open
                if let Some(win) = overlay_window_ref.borrow_mut().take() {
                    win.close();
                }
            }
        });
    }

    // Overlay toggle: show/hide the layer-shell debug overlay window
    {
        let overlay_rx_ref = Rc::clone(&overlay_rx);
        let overlay_window_ref = Rc::clone(&overlay_window);
        let app_window = window.clone();
        let suppress = Rc::clone(&overlay_save_suppress);
        overlay_btn.connect_toggled(move |btn| {
            // Persist overlay state to config (skip if programmatic toggle).
            if !suppress.get() {
                if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                    cfg.overlay.enabled = btn.is_active();
                    if let Err(e) = cfg.save("config.toml") {
                        tracing::warn!("Failed to save overlay state: {:#}", e);
                    }
                }
            }

            if btn.is_active() {
                btn.set_label("Hide Overlay");
                let rx = match overlay_rx_ref.borrow().as_ref() {
                    Some(rx) => rx.clone(),
                    None => {
                        btn.set_active(false);
                        return;
                    }
                };

                // Create a layer-shell overlay window within the same GTK app
                let win = gtk4::Window::builder()
                    .title("idlefishing overlay")
                    .build();

                // Layer-shell setup
                use gtk4_layer_shell::LayerShell;
                win.init_layer_shell();
                win.set_layer(gtk4_layer_shell::Layer::Overlay);
                win.set_exclusive_zone(-1);
                win.set_keyboard_mode(gtk4_layer_shell::KeyboardMode::None);
                win.set_namespace("idlefishing-overlay");
                {
                    use gtk4_layer_shell::Edge;
                    win.set_anchor(Edge::Top, true);
                    win.set_anchor(Edge::Left, true);
                    win.set_anchor(Edge::Bottom, false);
                    win.set_anchor(Edge::Right, false);
                }
                win.set_default_size(1, 1);

                // Drawing area + state
                let drawing_area = gtk4::DrawingArea::new();
                let state: Rc<RefCell<crate::overlay::OverlayState>> =
                    Rc::new(RefCell::new(crate::overlay::OverlayState::default()));
                {
                    let state = Rc::clone(&state);
                    drawing_area.set_draw_func(move |_area, cr, width, height| {
                        let st = state.borrow();
                        crate::overlay::renderer::render(cr, width as f64, height as f64, &st);
                    });
                }
                win.set_child(Some(&drawing_area));

                // Scoped transparency: only affect the overlay window, not the annotator
                {
                    let css_provider = gtk4::CssProvider::new();
                    css_provider.load_from_data(
                        "window.idlefishing-overlay, window.idlefishing-overlay * { background: transparent; }"
                    );
                    gtk4::style_context_add_provider_for_display(
                        &gtk4::prelude::WidgetExt::display(&app_window),
                        &css_provider,
                        gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
                    );
                }
                win.set_css_classes(&["idlefishing-overlay"]);

                // Click-through via empty input region
                win.connect_realize(|win| {
                    if let Some(surface) = win.surface() {
                        let empty_region = cairo::Region::create();
                        surface.set_input_region(&empty_region);
                    }
                });

                // Set the correct monitor BEFORE presenting so layer-shell
                // positions relative to the right output from the start.
                {
                    use gtk4::gdk;
                    let display = gtk4::prelude::WidgetExt::display(&app_window);
                    let monitors = display.monitors();
                    // Try to find the VRChat monitor from config
                    let config = crate::config::Config::load(PathBuf::from("config.toml"))
                        .unwrap_or_default();
                    let title = &config.overlay.window_title;
                    if let Some(geom) = crate::runtime::query_game_window_pub(title) {
                        tracing::info!(
                            x = geom.0, y = geom.1, w = geom.2, h = geom.3,
                            monitor = ?geom.4,
                            "Overlay initial geometry"
                        );
                        // Set initial position before present
                        {
                            use gtk4_layer_shell::Edge;
                            win.set_margin(Edge::Top, geom.1);
                            win.set_margin(Edge::Left, geom.0);
                            drawing_area.set_content_width(geom.2);
                            drawing_area.set_content_height(geom.3);
                        }
                        // Set correct monitor
                        if let Some(ref mon_name) = geom.4 {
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
                    }
                }

                win.present();

                // Channel polling + window repositioning
                {
                    let state = Rc::clone(&state);
                    let da = drawing_area.clone();
                    let win_ref = win.clone();
                    let cur_geom: Rc<RefCell<(i32, i32, i32, i32)>> =
                        Rc::new(RefCell::new((0, 0, 0, 0)));
                    let cur_monitor: Rc<RefCell<Option<String>>> =
                        Rc::new(RefCell::new(None));

                    glib::timeout_add_local(std::time::Duration::from_millis(16), move || {
                        if !win_ref.is_visible() {
                            return glib::ControlFlow::Break;
                        }
                        let mut latest: Option<crate::overlay::OverlayState> = None;
                        while let Ok(s) = rx.try_recv() {
                            latest = Some(s);
                        }
                        if let Some(s) = latest {
                            // Use PipeWire frame dimensions for overlay size,
                            // hyprctl position for window placement.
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
                                    win_ref.set_margin(Edge::Top, new_geom.1);
                                    win_ref.set_margin(Edge::Left, new_geom.0);
                                    da.set_content_width(new_geom.2);
                                    da.set_content_height(new_geom.3);
                                    *cur = new_geom;
                                }
                            }
                            if s.monitor_name != *cur_monitor.borrow() {
                                if let Some(ref mon_name) = s.monitor_name {
                                    use gtk4::gdk;
                                    let display = gtk4::prelude::WidgetExt::display(&win_ref);
                                    let monitors = display.monitors();
                                    for i in 0..monitors.n_items() {
                                        if let Some(obj) = monitors.item(i) {
                                            if let Ok(monitor) = obj.downcast::<gdk::Monitor>() {
                                                if let Some(conn) = monitor.connector() {
                                                    if conn.as_str() == mon_name.as_str() {
                                                        win_ref.set_monitor(&monitor);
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
                *overlay_window_ref.borrow_mut() = Some(win);
            } else {
                btn.set_label("Overlay");
                if let Some(win) = overlay_window_ref.borrow_mut().take() {
                    win.close();
                }
            }
        });
    }

    // Brain toggle: persist active brain to config
    {
        let brain_toggle = brain_toggle.clone();
        brain_toggle.connect_toggled(move |btn| {
            if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                cfg.brain.active = if btn.is_active() {
                    BrainActive::Neural
                } else {
                    BrainActive::Off
                };
                if let Err(e) = cfg.save("config.toml") {
                    tracing::warn!("Failed to save brain toggle: {:#}", e);
                }
            }
        });
    }

    // (Training + Collection dialog buttons are wired up after update_ui is defined below)

    // --- Slider handlers (wired after toolbar is assembled) ---
    // Shared debounce timer: cancelled and reset on each slider change.
    let config_save_timer: Rc<Cell<Option<glib::SourceId>>> = Rc::new(Cell::new(None));

    // Helper: schedule a debounced config save with current slider values.
    // Wrapped in Rc so both slider closures can share it.
    let schedule_config_save: Rc<dyn Fn()> = {
        let timer_ref = Rc::clone(&config_save_timer);
        let bite_scale_ref = bite_scale.clone();
        let bar_scale_ref = bar_scale.clone();
        Rc::new(move || {
            // Cancel any pending save.
            if let Some(id) = timer_ref.take() {
                id.remove();
            }
            let bite_val = bite_scale_ref.value() as f32;
            let bar_val = bar_scale_ref.value() as f32;
            let timer_ref2 = Rc::clone(&timer_ref);
            let id = glib::timeout_add_local_once(
                std::time::Duration::from_millis(500),
                move || {
                    timer_ref2.set(None);
                    match crate::config::Config::load(PathBuf::from("config.toml")) {
                        Ok(mut cfg) => {
                            cfg.vision.bite_confidence = Some(bite_val);
                            cfg.vision.bar_confidence = Some(bar_val);
                            if let Err(e) = cfg.save("config.toml") {
                                tracing::warn!("Failed to save config: {:#}", e);
                            }
                        }
                        Err(e) => tracing::warn!("Failed to load config for save: {:#}", e),
                    }
                },
            );
            timer_ref.set(Some(id));
        })
    };

    {
        let atomic_ref = Rc::clone(&bite_conf_atomic);
        let value_label = bite_value_label.clone();
        let save = Rc::clone(&schedule_config_save);
        bite_scale.connect_value_changed(move |scale| {
            let val = scale.value() as f32;
            value_label.set_text(&format!("{:.2}", val));
            if let Some(ref atomic) = *atomic_ref.borrow() {
                atomic.store(val.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            save();
        });
    }
    {
        let atomic_ref = Rc::clone(&bar_conf_atomic);
        let value_label = bar_value_label.clone();
        let save = Rc::clone(&schedule_config_save);
        bar_scale.connect_value_changed(move |scale| {
            let val = scale.value() as f32;
            value_label.set_text(&format!("{:.2}", val));
            if let Some(ref atomic) = *atomic_ref.borrow() {
                atomic.store(val.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            save();
        });
    }

    // --- Button handlers ---
    // Quit button: just close the window — connect_close_request handles cleanup.
    {
        let window = window.clone();
        close_app_btn.connect_clicked(move |_| {
            window.close();
        });
    }

    let update_ui = {
        let state = Rc::clone(&state);
        let da = drawing_area.clone();
        let status_label = status_label.clone();
        let image_menu_btn = image_menu_btn.clone();
        let ccw_label = ccw_label.clone();
        move || {
            let st = state.borrow();
            match st.training_mode {
                TrainingMode::Detector => {
                    status_label.set_text(&st.status_text());
                    if let Some(p) = st.current_image() {
                        image_menu_btn.set_label(
                            &p.file_name()
                                .unwrap_or_default()
                                .to_string_lossy(),
                        );
                    }
                    // Check current image annotations for CCW vertices
                    let ccw_count = st.annotations.iter()
                        .filter(|ann| !is_ccw(&ann.corners))
                        .count();
                    if ccw_count > 0 {
                        ccw_label.set_markup(&format!(
                            "<span foreground='#FF8C00' weight='bold'>\u{26A0} {} non-CCW quad{}</span>",
                            ccw_count,
                            if ccw_count == 1 { "" } else { "s" },
                        ));
                    } else {
                        ccw_label.set_text("");
                    }
                }
                TrainingMode::Profiler => {
                    status_label.set_text(&st.profiler.status_text());
                    if let Some(p) = st.profiler.current_frame() {
                        image_menu_btn.set_label(
                            &p.file_name()
                                .unwrap_or_default()
                                .to_string_lossy(),
                        );
                    } else {
                        image_menu_btn.set_label("(no frames)");
                    }
                    ccw_label.set_text("");
                }
                TrainingMode::Agent => {}
            }
            da.queue_draw();
        }
    };

    // --- Mode switching helper ---
    let switch_mode = {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let mode_menu_btn = mode_menu_btn.clone();
        let scalar_menu_btn = scalar_menu_btn.clone();
        let model_menu_btn = model_menu_btn.clone();
        let agent_controls = agent_controls_wrapper.clone();
        let collect_btn = collect_btn.clone();
        let profiler_collect_btn = profiler_collect_btn.clone();
        let training_btn = training_btn.clone();
        let image_menu_btn = image_menu_btn.clone();
        let status_label = status_label.clone();
        let ccw_label = ccw_label.clone();
        let prev_btn = prev_btn.clone();
        let next_btn = next_btn.clone();
        let da = drawing_area.clone();
        move |mode: TrainingMode| {
            {
                let mut st = state.borrow_mut();
                if st.training_mode == mode {
                    return;
                }
                // Save pending work in current mode
                match st.training_mode {
                    TrainingMode::Detector => {
                        if st.modified {
                            st.save_current();
                        }
                    }
                    TrainingMode::Profiler => {
                        st.profiler.save_current();
                    }
                    TrainingMode::Agent => {}
                }
                st.training_mode = mode;
                st.annotator_config.mode = match mode {
                    TrainingMode::Detector => AnnotatorMode::Detector,
                    TrainingMode::Profiler => AnnotatorMode::Profiler,
                    TrainingMode::Agent => AnnotatorMode::Agent,
                };
                st.save_annotator_config();
                // Load data for new mode
                match mode {
                    TrainingMode::Profiler => {
                        st.profiler.load_current();
                    }
                    TrainingMode::Detector => {
                        st.load_current();
                    }
                    TrainingMode::Agent => {}
                }
                // Reset zoom/pan on mode switch
                st.zoom = 1.0;
                st.pan_x = 0.0;
                st.pan_y = 0.0;
            }
            // Update widget visibility
            match mode {
                TrainingMode::Detector => {
                    mode_menu_btn.set_label("Detector");
                    scalar_menu_btn.set_visible(false);
                    model_menu_btn.set_visible(false);
                    agent_controls.set_visible(false);
                    collect_btn.set_visible(true);
                    profiler_collect_btn.set_visible(false);
                    training_btn.set_visible(true);
                    image_menu_btn.set_visible(true);
                    status_label.set_visible(true);
                    ccw_label.set_visible(true);
                    prev_btn.set_visible(true);
                    next_btn.set_visible(true);
                }
                TrainingMode::Profiler => {
                    mode_menu_btn.set_label("Profiler");
                    scalar_menu_btn.set_visible(true);
                    model_menu_btn.set_visible(false);
                    agent_controls.set_visible(false);
                    collect_btn.set_visible(false);
                    profiler_collect_btn.set_visible(true);
                    training_btn.set_visible(true);
                    image_menu_btn.set_visible(true);
                    status_label.set_visible(true);
                    ccw_label.set_visible(true);
                    prev_btn.set_visible(true);
                    next_btn.set_visible(true);
                }
                TrainingMode::Agent => {
                    mode_menu_btn.set_label("Agent");
                    scalar_menu_btn.set_visible(false);
                    model_menu_btn.set_visible(true);
                    agent_controls.set_visible(true);
                    collect_btn.set_visible(false);
                    profiler_collect_btn.set_visible(false);
                    training_btn.set_visible(false);
                    image_menu_btn.set_visible(false);
                    status_label.set_visible(false);
                    ccw_label.set_visible(false);
                    prev_btn.set_visible(false);
                    next_btn.set_visible(false);
                }
            }
            update_ui();
            da.queue_draw();
        }
    };

    // Wire mode selector buttons
    {
        let switch = switch_mode.clone();
        let popover = mode_popover.clone();
        mode_detector_btn.connect_clicked(move |_| {
            popover.popdown();
            switch(TrainingMode::Detector);
        });
    }
    {
        let switch = switch_mode.clone();
        let popover = mode_popover.clone();
        mode_profiler_btn.connect_clicked(move |_| {
            popover.popdown();
            switch(TrainingMode::Profiler);
        });
    }
    {
        let switch = switch_mode.clone();
        let popover = mode_popover.clone();
        mode_agent_btn.connect_clicked(move |_| {
            popover.popdown();
            switch(TrainingMode::Agent);
        });
    }

    // Apply initial mode UI state from persisted config.
    // Can't use switch_mode() here because it early-returns if mode == mode.
    {
        let st = state.borrow();
        let mode = st.training_mode;
        match mode {
            TrainingMode::Detector => {
                mode_menu_btn.set_label("Detector");
                scalar_menu_btn.set_visible(false);
                collect_btn.set_visible(true);
                profiler_collect_btn.set_visible(false);
                training_btn.set_visible(true);
                image_menu_btn.set_visible(true);
                status_label.set_visible(true);
                ccw_label.set_visible(true);
                prev_btn.set_visible(true);
                next_btn.set_visible(true);
            }
            TrainingMode::Profiler => {
                mode_menu_btn.set_label("Profiler");
                scalar_menu_btn.set_visible(true);
                scalar_menu_btn.set_label(st.profiler.active_scalar.label());
                collect_btn.set_visible(false);
                profiler_collect_btn.set_visible(true);
                training_btn.set_visible(true);
                image_menu_btn.set_visible(true);
                status_label.set_visible(true);
                ccw_label.set_visible(true);
                prev_btn.set_visible(true);
                next_btn.set_visible(true);
            }
            TrainingMode::Agent => {
                mode_menu_btn.set_label("Agent");
                model_menu_btn.set_visible(true);
                agent_controls_wrapper.set_visible(true);
                scalar_menu_btn.set_visible(false);
                collect_btn.set_visible(false);
                profiler_collect_btn.set_visible(false);
                training_btn.set_visible(false);
                image_menu_btn.set_visible(false);
                status_label.set_visible(false);
                ccw_label.set_visible(false);
                prev_btn.set_visible(false);
                next_btn.set_visible(false);
            }
        }
    }
    // Sync status label and image filename to the active mode
    update_ui();

    // --- Scalar selector handlers ---
    {
        let state = Rc::clone(&state);
        let scalar_menu_btn = scalar_menu_btn.clone();
        let popover = scalar_popover.clone();
        scalar_bartop_btn.connect_clicked(move |_| {
            popover.popdown();
            let mut st = state.borrow_mut();
            st.profiler.active_scalar = ProfilerScalar::BarTop;
            st.annotator_config.profiler_active_scalar = ProfilerScalar::BarTop;
            st.save_annotator_config();
            drop(st);
            scalar_menu_btn.set_label("Bar Top");
        });
    }
    {
        let state = Rc::clone(&state);
        let scalar_menu_btn = scalar_menu_btn.clone();
        let popover = scalar_popover.clone();
        scalar_barbottom_btn.connect_clicked(move |_| {
            popover.popdown();
            let mut st = state.borrow_mut();
            st.profiler.active_scalar = ProfilerScalar::BarBottom;
            st.annotator_config.profiler_active_scalar = ProfilerScalar::BarBottom;
            st.save_annotator_config();
            drop(st);
            scalar_menu_btn.set_label("Bar Bottom");
        });
    }
    {
        let state = Rc::clone(&state);
        let scalar_menu_btn = scalar_menu_btn.clone();
        let popover = scalar_popover.clone();
        scalar_fish_btn.connect_clicked(move |_| {
            popover.popdown();
            let mut st = state.borrow_mut();
            st.profiler.active_scalar = ProfilerScalar::Fish;
            st.annotator_config.profiler_active_scalar = ProfilerScalar::Fish;
            st.save_annotator_config();
            drop(st);
            scalar_menu_btn.set_label("Fish");
        });
    }

    // --- Profiler collect toggle ---
    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let capture_flag = profiler_capture_flag.clone();
        let capture_tx = profiler_capture_tx.clone();
        let capture_rx_ref = Rc::clone(&profiler_capture_rx);
        profiler_collect_btn.connect_toggled(move |btn| {
            if btn.is_active() {
                btn.set_label("Stop Collect");
                // Create channel for receiving captured frames (bounded to limit memory)
                let (tx, rx) = std::sync::mpsc::sync_channel::<ProfilerCaptureFrame>(16);
                *capture_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
                *capture_rx_ref.borrow_mut() = Some(rx);
                // Set the flag so the runtime starts capturing
                capture_flag.store(true, std::sync::atomic::Ordering::Relaxed);

                // Poll for received frames and write them to disk
                let state_ref = Rc::clone(&state);
                let update_ref = update_ui.clone();
                let capture_rx_poll = Rc::clone(&capture_rx_ref);
                let flag_poll = Arc::clone(&capture_flag);
                glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
                    if !flag_poll.load(std::sync::atomic::Ordering::Relaxed) {
                        return glib::ControlFlow::Break;
                    }
                    let rx_opt = capture_rx_poll.borrow();
                    let rx = match rx_opt.as_ref() {
                        Some(rx) => rx,
                        None => return glib::ControlFlow::Break,
                    };
                    let mut got_frames = false;
                    while let Ok(frame) = rx.try_recv() {
                        // Write the profile image and initial label
                        let mut st = state_ref.borrow_mut();
                        let frames_dir = st.profiler.data_dir.join("frames");
                        let _ = std::fs::create_dir_all(&frames_dir);
                        let seq = next_profiler_seq(&frames_dir);
                        let filename = format!("ba_{:06}.png", seq);
                        let path = frames_dir.join(&filename);
                        if let Err(e) = frame.image.save(&path) {
                            tracing::warn!("Failed to save profile frame: {}", e);
                            continue;
                        }
                        // Write initial label with classical scalar detections
                        let label = ProfilerLabel {
                            bar_top: frame.detected_bar_top,
                            bar_bottom: frame.detected_bar_bottom,
                            fish: frame.detected_fish,
                            modified: false,
                        };
                        save_profiler_label(&st.profiler.data_dir, &path, &label);
                        st.profiler.frames.push(path.clone());
                        st.profiler.labels.insert(path, label);
                        got_frames = true;
                    }
                    if got_frames {
                        // Navigate to latest frame
                        let mut st = state_ref.borrow_mut();
                        let last = st.profiler.frames.len().saturating_sub(1);
                        st.profiler.current_index = last;
                        st.profiler.load_current();
                        drop(st);
                        update_ref();
                    }
                    glib::ControlFlow::Continue
                });
            } else {
                btn.set_label("Collect");
                // Clear capture flag and channel
                capture_flag.store(false, std::sync::atomic::Ordering::Relaxed);
                *capture_tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *capture_rx_ref.borrow_mut() = None;
                // Refresh frame list
                state.borrow_mut().profiler.refresh_frames();
                update_ui();
            }
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        prev_btn.connect_clicked(move |_| {
            let mut st = state.borrow_mut();
            match st.training_mode {
                TrainingMode::Detector => st.navigate(-1),
                TrainingMode::Profiler => st.profiler.navigate(-1),
                TrainingMode::Agent => {}
            }
            drop(st);
            update_ui();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        next_btn.connect_clicked(move |_| {
            let mut st = state.borrow_mut();
            match st.training_mode {
                TrainingMode::Detector => st.navigate(1),
                TrainingMode::Profiler => st.profiler.navigate(1),
                TrainingMode::Agent => {}
            }
            drop(st);
            update_ui();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let popover = image_popover.clone();
        clear_btn.connect_clicked(move |_| {
            popover.popdown();
            let mut st = state.borrow_mut();
            st.annotations.clear();
            st.modified = true;
            drop(st);
            update_ui();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let window_ref = window.clone();
        let popover = image_popover.clone();
        delete_img_btn.connect_clicked(move |_| {
            popover.popdown();
            let filename = state.borrow().current_image()
                .and_then(|p| p.file_name())
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default();
            if filename.is_empty() {
                return;
            }
            // Confirmation dialog
            #[allow(deprecated)]
            let confirm = gtk4::MessageDialog::new(
                Some(&window_ref),
                gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
                gtk4::MessageType::Warning,
                gtk4::ButtonsType::OkCancel,
                &format!("Permanently delete '{}'?\n\nThis will remove the image and all associated label files. This cannot be undone.", filename),
            );
            let state = Rc::clone(&state);
            let update_ui = update_ui.clone();
            #[allow(deprecated)]
            confirm.connect_response(move |dlg, response| {
                if response == gtk4::ResponseType::Ok {
                    state.borrow_mut().delete_current();
                    update_ui();
                }
                dlg.close();
            });
            confirm.show();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let popover = image_popover.clone();
        save_btn.connect_clicked(move |_| {
            popover.popdown();
            state.borrow_mut().save_current();
            update_ui();
        });
    }

    // Training dialog button (needs update_ui for refresh after split)
    {
        let window_ref = window.clone();
        let data_dir = state.borrow().data_dir.clone();
        let profiler_data_dir = state.borrow().profiler.data_dir.clone();
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        training_btn.connect_clicked(move |_| {
            let mode = state.borrow().training_mode;
            match mode {
                TrainingMode::Detector => {
                    open_training_dialog(&window_ref, &data_dir, Rc::clone(&state), update_ui.clone());
                }
                TrainingMode::Profiler => {
                    open_profiler_training_dialog(&window_ref, &profiler_data_dir, Rc::clone(&state));
                }
                TrainingMode::Agent => {}
            }
        });
    }

    // Collection dialog button (needs update_ui for refresh after collect)
    {
        let window_ref = window.clone();
        let data_dir = state.borrow().data_dir.clone();
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        collect_btn.connect_clicked(move |_| {
            open_collect_dialog(&window_ref, &data_dir, Rc::clone(&state), update_ui.clone());
        });
    }

    // --- Keyboard shortcuts ---
    let key_ctrl = gtk4::EventControllerKey::new();
    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        let da = drawing_area.clone();
        let scalar_menu_btn = scalar_menu_btn.clone();
        key_ctrl.connect_key_pressed(move |_ctrl, key, _code, modifiers| {
            use gtk4::gdk::Key as GdkKey;
            use gtk4::gdk::ModifierType;

            let mode = state.borrow().training_mode;

            // --- Profiler-only keys ---
            if mode == TrainingMode::Profiler {
                match key {
                    k if k == GdkKey::_1 => {
                        let mut st = state.borrow_mut();
                        st.profiler.active_scalar = ProfilerScalar::BarTop;
                        st.annotator_config.profiler_active_scalar = ProfilerScalar::BarTop;
                        st.save_annotator_config();
                        drop(st);
                        scalar_menu_btn.set_label("Bar Top");
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    k if k == GdkKey::_2 => {
                        let mut st = state.borrow_mut();
                        st.profiler.active_scalar = ProfilerScalar::BarBottom;
                        st.annotator_config.profiler_active_scalar = ProfilerScalar::BarBottom;
                        st.save_annotator_config();
                        drop(st);
                        scalar_menu_btn.set_label("Bar Bottom");
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    k if k == GdkKey::_3 => {
                        let mut st = state.borrow_mut();
                        st.profiler.active_scalar = ProfilerScalar::Fish;
                        st.annotator_config.profiler_active_scalar = ProfilerScalar::Fish;
                        st.save_annotator_config();
                        drop(st);
                        scalar_menu_btn.set_label("Fish");
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    k if k == GdkKey::o || k == GdkKey::O => {
                        let mut st = state.borrow_mut();
                        st.profiler.show_onion = !st.profiler.show_onion;
                        st.annotator_config.profiler_show_onion = st.profiler.show_onion;
                        st.save_annotator_config();
                        drop(st);
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    _ => {}
                }
            }

            match key {
                k if k == GdkKey::Left => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => st.navigate(-1),
                        TrainingMode::Profiler => st.profiler.navigate(-1),
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Right => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => st.navigate(1),
                        TrainingMode::Profiler => st.profiler.navigate(1),
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::s && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => st.save_current(),
                        TrainingMode::Profiler => st.profiler.save_current(),
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::c && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    if mode == TrainingMode::Detector {
                        let st = state.borrow();
                        let copied = st.annotations.clone();
                        let count = copied.len();
                        drop(st);
                        state.borrow_mut().clipboard = copied;
                        tracing::info!("Copied {} annotation(s) to clipboard", count);
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::v && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    if mode == TrainingMode::Detector {
                        let clipboard = state.borrow().clipboard.clone();
                        if !clipboard.is_empty() {
                            let mut st = state.borrow_mut();
                            st.annotations.extend(clipboard.iter().cloned());
                            st.modified = true;
                            let count = clipboard.len();
                            drop(st);
                            tracing::info!("Pasted {} annotation(s) from clipboard", count);
                            update_ui();
                        }
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::q && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    if let Some(w) = _ctrl.widget() {
                        if let Some(root) = w.root() {
                            if let Some(win) = root.downcast_ref::<gtk4::Window>() {
                                win.close();
                            }
                        }
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::r => {
                    let mut st = state.borrow_mut();
                    st.zoom = 1.0;
                    st.pan_x = 0.0;
                    st.pan_y = 0.0;
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::n => {
                    if mode == TrainingMode::Detector {
                        let mut st = state.borrow_mut();
                        let widget_w = da.width() as f64;
                        let widget_h = da.height() as f64;
                        let (cx, cy) = st.widget_to_image(
                            widget_w / 2.0, widget_h / 2.0, widget_w, widget_h,
                        );
                        let cix = cx.clamp(0.0, st.img_width as f64);
                        let ciy = cy.clamp(0.0, st.img_height as f64);
                        st.add_box_at(cix, ciy, widget_w, widget_h);
                        drop(st);
                        update_ui();
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Delete && modifiers.contains(ModifierType::SHIFT_MASK) => {
                    match mode {
                        TrainingMode::Detector => {
                            state.borrow_mut().delete_current();
                            update_ui();
                        }
                        TrainingMode::Profiler => {
                            state.borrow_mut().profiler.delete_current_frame();
                            update_ui();
                        }
                        TrainingMode::Agent => {}
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Delete || k == GdkKey::BackSpace => {
                    if mode == TrainingMode::Detector {
                        let mut st = state.borrow_mut();
                        if !st.annotations.is_empty() {
                            st.annotations.clear();
                            st.modified = true;
                            drop(st);
                            update_ui();
                        }
                    } else if mode == TrainingMode::Profiler {
                        // Clear active scalar on current profiler frame
                        let mut st = state.borrow_mut();
                        let scalar = st.profiler.active_scalar;
                        if let Some(path) = st.profiler.current_frame().map(|p| p.to_path_buf()) {
                            if let Some(label) = st.profiler.labels.get_mut(&path) {
                                match scalar {
                                    ProfilerScalar::BarTop => label.bar_top = None,
                                    ProfilerScalar::BarBottom => label.bar_bottom = None,
                                    ProfilerScalar::Fish => label.fish = None,
                                }
                                label.modified = true;
                            }
                        }
                        drop(st);
                        update_ui();
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Home => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => st.navigate_to(0),
                        TrainingMode::Profiler => st.profiler.navigate_to(0),
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::End => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => {
                            let last = st.images.len().saturating_sub(1);
                            st.navigate_to(last);
                        }
                        TrainingMode::Profiler => {
                            let last = st.profiler.frames.len().saturating_sub(1);
                            st.profiler.navigate_to(last);
                        }
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Page_Up => {
                    if mode == TrainingMode::Detector {
                        state.borrow_mut().navigate_prev_tag();
                    } else if mode == TrainingMode::Profiler {
                        // Jump 20 frames back in profiler
                        let mut st = state.borrow_mut();
                        let target = st.profiler.current_index.saturating_sub(20);
                        st.profiler.navigate_to(target);
                    }
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Page_Down => {
                    if mode == TrainingMode::Detector {
                        state.borrow_mut().navigate_next_tag();
                    } else if mode == TrainingMode::Profiler {
                        // Jump 20 frames forward in profiler
                        let mut st = state.borrow_mut();
                        let target = (st.profiler.current_index + 20)
                            .min(st.profiler.frames.len().saturating_sub(1));
                        st.profiler.navigate_to(target);
                    }
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::F5 => {
                    let mut st = state.borrow_mut();
                    match st.training_mode {
                        TrainingMode::Detector => st.refresh_images(),
                        TrainingMode::Profiler => st.profiler.refresh_frames(),
                        TrainingMode::Agent => {}
                    }
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                _ => glib::Propagation::Proceed,
            }
        });
    }
    window.add_controller(key_ctrl);

    // --- Window close handler: graceful shutdown of all background threads ---
    {
        let state = Rc::clone(&state);
        let pipeline_shutdown_ref = Rc::clone(&pipeline_shutdown);
        let pipeline_thread_ref = Rc::clone(&pipeline_thread);
        let overlay_window_ref = Rc::clone(&overlay_window);
        window.connect_close_request(move |_win| {
            tracing::info!("Window closing, shutting down background threads...");

            // Save any unsaved work
            {
                let mut st = state.borrow_mut();
                if st.modified {
                    st.save_current();
                }
                st.profiler.save_current();
            }

            // Signal pipeline-bg thread to stop
            if let Some(flag) = pipeline_shutdown_ref.borrow().as_ref() {
                *flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
            }

            // Close overlay window if open
            if let Some(win) = overlay_window_ref.borrow_mut().take() {
                win.close();
            }

            // Join pipeline thread with a short timeout via a detached thread
            let handle = pipeline_thread_ref.borrow_mut().take();
            if let Some(handle) = handle {
                // Try to join briefly; if it hangs the safety net below will force exit
                std::thread::spawn(move || {
                    let _ = handle.join();
                });
            }

            // Safety net: force exit after 3 seconds if threads don't clean up.
            // This runs on a detached thread so it fires even if the main thread
            // is stuck waiting for GTK teardown.
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_secs(3));
                tracing::warn!("Forced exit after 3s shutdown timeout");
                std::process::exit(0);
            });

            glib::Propagation::Proceed
        });
    }

    window.set_child(Some(&vbox));
    window.present();
}

