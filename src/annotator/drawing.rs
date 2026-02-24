//! Drawing functions for the annotator: detector, profiler, and agent views.

use super::state::AnnotatorState;
use super::types::*;
use super::utils::load_image_surface;

use crate::config::ProfilerScalar;

pub(super) fn draw_annotator(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
    // Dark background
    cr.set_source_rgb(0.12, 0.12, 0.14);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    if state.training_mode == TrainingMode::Profiler {
        draw_profiler(cr, width, height, state);
        return;
    }

    if state.training_mode == TrainingMode::Agent {
        draw_agent_page(cr, width, height, state);
        return;
    }

    if state.images.is_empty() {
        cr.set_source_rgb(1.0, 1.0, 1.0);
        cr.select_font_face("monospace", cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(18.0);
        cr.move_to(width / 2.0 - 80.0, height / 2.0);
        let _ = cr.show_text("No images found");
        return;
    }

    // Draw the image
    if let Some(ref surface) = state.current_surface {
        let (scale, ox, oy) = state.view_transform(width, height);

        cr.save().ok();
        cr.translate(ox, oy);
        cr.scale(scale, scale);
        cr.set_source_surface(surface, 0.0, 0.0).ok();
        // Use nearest-neighbor when zoomed in for crisp pixels
        let filter = if state.zoom > 2.0 { cairo::Filter::Nearest } else { cairo::Filter::Bilinear };
        cr.source().set_filter(filter);
        let _ = cr.paint();
        cr.restore().ok();

        // Draw annotations
        for (ai, ann) in state.annotations.iter().enumerate() {
            let (r, g, b) = if (ann.class as usize) < CLASS_COLORS.len() {
                CLASS_COLORS[ann.class as usize]
            } else {
                (1.0, 1.0, 1.0)
            };

            // Draw quadrilateral outline
            cr.set_source_rgba(r, g, b, 0.8);
            cr.set_line_width(2.0);

            let (wx0, wy0) = state.image_to_widget(
                ann.corners[0][0], ann.corners[0][1], width, height,
            );
            cr.move_to(wx0, wy0);
            for ci in 1..4 {
                let (wx, wy) = state.image_to_widget(
                    ann.corners[ci][0], ann.corners[ci][1], width, height,
                );
                cr.line_to(wx, wy);
            }
            cr.close_path();
            let _ = cr.stroke();

            // Draw corner handles (skip the actively dragged corner — magnifier replaces it)
            for (ci, corner) in ann.corners.iter().enumerate() {
                let is_dragged = state.dragging == Some(DragMode::Corner(ai, ci));
                if is_dragged {
                    continue; // drawn as magnifier below
                }

                let (wx, wy) = state.image_to_widget(
                    corner[0], corner[1], width, height,
                );

                // Filled circle
                cr.set_source_rgba(r, g, b, 0.7);
                cr.arc(wx, wy, CORNER_RADIUS, 0.0, std::f64::consts::TAU);
                let _ = cr.fill();

                // White outline
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.9);
                cr.set_line_width(1.5);
                cr.arc(wx, wy, CORNER_RADIUS, 0.0, std::f64::consts::TAU);
                let _ = cr.stroke();
            }

            // Class label near TL corner
            cr.set_source_rgba(r, g, b, 1.0);
            cr.select_font_face("monospace", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
            cr.set_font_size(12.0);
            cr.move_to(wx0 + 10.0, wy0 - 6.0);
            let _ = cr.show_text(&ann.label);
        }

        // --- Magnifier for the actively dragged corner ---
        if let Some(DragMode::Corner(drag_ai, drag_ci)) = state.dragging {
            if drag_ai < state.annotations.len() {
                let corner = &state.annotations[drag_ai].corners[drag_ci];
                let (cwx, cwy) = state.image_to_widget(
                    corner[0], corner[1], width, height,
                );

                let mag_radius = 60.0;
                let mag_zoom = 2.5;
                let (scale, _ox, _oy) = state.view_transform(width, height);

                cr.save().ok();

                // Clip to circle
                cr.arc(cwx, cwy, mag_radius, 0.0, std::f64::consts::TAU);
                cr.clip();

                // Draw zoomed image pixels centered on the corner
                cr.translate(cwx, cwy);
                cr.scale(scale * mag_zoom, scale * mag_zoom);
                cr.translate(-corner[0], -corner[1]);
                cr.set_source_surface(surface, 0.0, 0.0).ok();
                cr.source().set_filter(cairo::Filter::Nearest); // crisp pixels
                let _ = cr.paint();

                // Draw all annotation lines through the magnifier
                for ann in &state.annotations {
                    let (r, g, b) = if (ann.class as usize) < CLASS_COLORS.len() {
                        CLASS_COLORS[ann.class as usize]
                    } else {
                        (1.0, 1.0, 1.0)
                    };
                    cr.set_source_rgba(r, g, b, 0.9);
                    cr.set_line_width(0.5); // thinner since zoomed
                    cr.move_to(ann.corners[0][0], ann.corners[0][1]);
                    for ci in 1..4 {
                        cr.line_to(ann.corners[ci][0], ann.corners[ci][1]);
                    }
                    cr.close_path();
                    let _ = cr.stroke();
                }

                // Crosshair at the exact corner position
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.7);
                cr.set_line_width(0.25);
                let cross_size = mag_radius / (scale * mag_zoom);
                cr.move_to(corner[0] - cross_size, corner[1]);
                cr.line_to(corner[0] + cross_size, corner[1]);
                let _ = cr.stroke();
                cr.move_to(corner[0], corner[1] - cross_size);
                cr.line_to(corner[0], corner[1] + cross_size);
                let _ = cr.stroke();

                cr.restore().ok();

                // Magnifier border ring
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.9);
                cr.set_line_width(2.5);
                cr.arc(cwx, cwy, mag_radius, 0.0, std::f64::consts::TAU);
                let _ = cr.stroke();

                // Darker inner ring for contrast
                cr.set_source_rgba(0.0, 0.0, 0.0, 0.5);
                cr.set_line_width(1.0);
                cr.arc(cwx, cwy, mag_radius - 2.0, 0.0, std::f64::consts::TAU);
                let _ = cr.stroke();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Profiler drawing
// ---------------------------------------------------------------------------

pub(super) fn draw_profiler(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
    let profiler = &state.profiler;

    if profiler.frames.is_empty() {
        cr.set_source_rgb(1.0, 1.0, 1.0);
        cr.select_font_face("monospace", cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(18.0);
        cr.move_to(width / 2.0 - 100.0, height / 2.0);
        let _ = cr.show_text("No profiler frames");
        cr.move_to(width / 2.0 - 120.0, height / 2.0 + 24.0);
        cr.set_font_size(13.0);
        let _ = cr.show_text("Run + Collect to capture bar profiles");
        return;
    }

    let Some(ref surface) = profiler.current_surface else {
        return;
    };

    // The profile image is tiny (20x256). Scale it up to fill the view comfortably.
    let img_w = profiler.img_width as f64;
    let img_h = profiler.img_height as f64;
    if img_w < 1.0 || img_h < 1.0 {
        return;
    }

    // Compute scale to fit, applying zoom
    let base = (width / img_w).min(height / img_h);
    let scale = base * state.zoom;
    let ox = (width - img_w * scale) / 2.0 + state.pan_x;
    let oy = (height - img_h * scale) / 2.0 + state.pan_y;

    // --- Current frame at full opacity (drawn first as base layer) ---
    cr.save().ok();
    cr.translate(ox, oy);
    cr.scale(scale, scale);
    cr.set_source_surface(surface, 0.0, 0.0).ok();
    cr.source().set_filter(cairo::Filter::Nearest);
    let _ = cr.paint();
    cr.restore().ok();

    // --- Onion skin: next frames via multiply-blend at decreasing opacity ---
    // Multiply darkens rather than whitening, so stacked layers won't blow
    // out to full white — fish/bar features remain visible through onion.
    // This approximates Linear Burn (which Cairo doesn't have natively).
    if profiler.show_onion {
        let onion_alphas: [f64; 5] = [0.25, 0.20, 0.15, 0.10, 0.05];
        for i in (0..onion_alphas.len()).rev() {
            let frame_idx = profiler.current_index + i + 1;
            if frame_idx >= profiler.frames.len() {
                continue;
            }
            let onion_path = &profiler.frames[frame_idx];
            if let Some((onion_surface, _, _)) = load_image_surface(onion_path) {
                cr.save().ok();
                cr.translate(ox, oy);
                cr.scale(scale, scale);
                cr.set_source_surface(&onion_surface, 0.0, 0.0).ok();
                cr.source().set_filter(cairo::Filter::Nearest);
                cr.set_operator(cairo::Operator::Multiply);
                let _ = cr.paint_with_alpha(onion_alphas[i]);
                cr.restore().ok();
            }
        }
        // Restore default operator for subsequent drawing
        cr.set_operator(cairo::Operator::Over);
    }

    // --- Scalar horizontal lines ---
    let current_path = profiler.current_frame().map(|p| p.to_path_buf());
    let label = current_path.as_ref().and_then(|p| profiler.labels.get(p));

    let draw_hline = |cr: &cairo::Context, norm: f32, r: f64, g: f64, b: f64, dashed: bool| {
        // norm: 0.0 = bottom (row img_h-1), 1.0 = top (row 0)
        let row_y = (1.0 - norm as f64) * (img_h - 1.0);
        let wy = oy + row_y * scale;
        let extend = 20.0; // extend past image edges
        let lx = ox - extend;
        let rx = ox + img_w * scale + extend;

        cr.set_source_rgba(r, g, b, 0.9);
        cr.set_line_width(2.0);
        if dashed {
            cr.set_dash(&[6.0, 4.0], 0.0);
        }
        cr.move_to(lx, wy);
        cr.line_to(rx, wy);
        let _ = cr.stroke();
        if dashed {
            cr.set_dash(&[], 0.0); // reset
        }
    };

    if let Some(label) = label {
        let active = profiler.active_scalar;
        // Bar top: white, solid if selected / dotted if not
        if let Some(bt) = label.bar_top {
            draw_hline(cr, bt, 1.0, 1.0, 1.0, active != ProfilerScalar::BarTop);
        }
        // Bar bottom: white, solid if selected / dotted if not
        if let Some(bb) = label.bar_bottom {
            draw_hline(cr, bb, 1.0, 1.0, 1.0, active != ProfilerScalar::BarBottom);
        }
        // Fish: magenta, solid if selected / dotted if not
        if let Some(fish) = label.fish {
            draw_hline(cr, fish, 1.0, 0.2, 1.0, active != ProfilerScalar::Fish);
        }
    }

    // --- Cursor guide line ---
    {
        let cursor_wy = profiler.cursor_y;
        // Only draw if cursor is within the image area
        if cursor_wy >= oy && cursor_wy <= oy + img_h * scale {
            let extend = 20.0;
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.25);
            cr.set_line_width(1.0);
            cr.set_dash(&[3.0, 3.0], 0.0);
            cr.move_to(ox - extend, cursor_wy);
            cr.line_to(ox + img_w * scale + extend, cursor_wy);
            let _ = cr.stroke();
            cr.set_dash(&[], 0.0);

            // Show the normalized value next to cursor
            let row_y = (cursor_wy - oy) / scale;
            let norm = 1.0 - row_y / (img_h - 1.0);
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.6);
            cr.select_font_face("monospace", cairo::FontSlant::Normal, cairo::FontWeight::Normal);
            cr.set_font_size(11.0);
            cr.move_to(ox + img_w * scale + 24.0, cursor_wy + 4.0);
            let _ = cr.show_text(&format!("{:.3}", norm.clamp(0.0, 1.0)));
        }
    }

    // --- Active scalar indicator + onion state ---
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.7);
    cr.select_font_face("monospace", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
    cr.set_font_size(12.0);
    let onion_tag = if profiler.show_onion { "O:on" } else { "O:off" };
    cr.move_to(8.0, height - 8.0);
    let _ = cr.show_text(&format!("{}  {}", profiler.active_scalar.label(), onion_tag));
}

/// Draw the Agent training page: settings/stats at top, live debug diagram below.
pub(super) fn draw_agent_page(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
    let font = "monospace";
    let title_size = 16.0;
    let label_size = 13.0;
    let line_h = 20.0;
    let pad = 20.0;
    let col_w = width / 2.0;

    // Dark background
    cr.set_source_rgb(0.12, 0.12, 0.14);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    // --- Left column: Settings ---
    let mut y = pad;
    let x = pad;

    cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
    cr.set_font_size(title_size);
    cr.set_source_rgb(0.9, 0.9, 0.9);
    cr.move_to(x, y + title_size);
    let _ = cr.show_text("Neural Brain Settings");
    y += title_size + line_h;

    cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
    cr.set_font_size(label_size);

    let neural = crate::config::Config::load(std::path::PathBuf::from("config.toml"))
        .map(|c| c.neural)
        .unwrap_or_default();
    let training = crate::config::Config::load(std::path::PathBuf::from("config.toml"))
        .map(|c| c.training)
        .unwrap_or_default();

    let settings = [
        ("Learning rate", format!("{:.4}", training.learning_rate)),
        ("Gamma", format!("{:.3}", neural.gamma)),
        ("GAE lambda", format!("{:.3}", neural.gae_lambda)),
        ("Clip epsilon", format!("{:.2}", neural.clip_epsilon)),
        ("PPO epochs", format!("{}", neural.ppo_epochs)),
        ("Override weight", format!("{:.1}", training.human_override_weight)),
        ("Batch size", format!("{}", training.batch_size)),
        ("Save interval", format!("{}s", neural.save_interval_secs)),
        ("Hidden layers", format!("{} \u{2192} {}", neural.hidden1, neural.hidden2)),
    ];

    for (label, value) in &settings {
        cr.set_source_rgb(0.6, 0.6, 0.7);
        cr.move_to(x, y + label_size);
        let _ = cr.show_text(label);
        cr.set_source_rgb(0.9, 0.9, 0.9);
        cr.move_to(x + 180.0, y + label_size);
        let _ = cr.show_text(value);
        y += line_h;
    }

    // --- Right column: Live Stats ---
    let mut y2 = pad;
    let x2 = col_w + pad;

    cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
    cr.set_font_size(title_size);
    cr.set_source_rgb(0.9, 0.9, 0.9);
    cr.move_to(x2, y2 + title_size);
    let _ = cr.show_text("Live Stats");
    y2 += title_size + line_h;

    cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
    cr.set_font_size(label_size);

    let brain_cfg = crate::config::Config::load(std::path::PathBuf::from("config.toml"))
        .map(|c| c.brain)
        .unwrap_or_default();
    let model_exists = std::path::Path::new(&brain_cfg.model_path).exists();

    let live = &state.live_data;
    let stats = [
        ("Model status", if model_exists { "loaded" } else { "fresh" }.to_string()),
        ("Weight file", brain_cfg.model_path.to_string_lossy().into_owned()),
        ("Active brain", brain_cfg.active.to_string()),
        ("Pipeline", if state.pipeline_running { "running" } else if state.pipeline_loading { "loading..." } else { "stopped" }.to_string()),
        ("FPS", format!("{:.1}", live.fps)),
        ("Inference", format!("{:.1} ms", live.inference_ms)),
        ("Phase", live.controller_phase.clone()),
    ];

    for (label, value) in &stats {
        cr.set_source_rgb(0.6, 0.6, 0.7);
        cr.move_to(x2, y2 + label_size);
        let _ = cr.show_text(label);
        cr.set_source_rgb(0.9, 0.9, 0.9);
        cr.move_to(x2 + 160.0, y2 + label_size);
        let _ = cr.show_text(value);
        y2 += line_h;
    }

    // --- Bottom half: Loading indicator or live debug diagram ---
    // Account for GTK slider overlays (recast timeout + filter cutoff) at ~240px
    let info_bottom = y.max(y2).max(320.0) + pad;

    if state.pipeline_loading && !state.pipeline_running {
        // Loading indicator
        let load_y = info_bottom;
        let load_h = (height - load_y).max(60.0);

        cr.set_source_rgb(0.10, 0.10, 0.15);
        cr.rectangle(0.0, load_y, width, load_h);
        let _ = cr.fill();

        cr.set_source_rgb(0.15, 0.25, 0.35);
        cr.set_line_width(2.0);
        cr.rectangle(4.0, load_y + 4.0, width - 8.0, load_h - 8.0);
        let _ = cr.stroke();

        let label = "Loading PipeWire stream & models...";
        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
        cr.set_font_size(20.0);
        let ext = match cr.text_extents(label) { Ok(e) => e, Err(_) => return };
        cr.set_source_rgb(0.5, 0.6, 0.8);
        cr.move_to((width - ext.width()) / 2.0, load_y + (load_h + 20.0) / 2.0);
        let _ = cr.show_text(label);
    } else if state.pipeline_running {
        // --- Live debug diagram (click-to-fish still works on this area) ---
        let diag_y = info_bottom;
        let diag_h = (height - diag_y).max(60.0);

        // Dark blue background matching sim preview
        cr.set_source_rgb(0.059, 0.059, 0.137);
        cr.rectangle(0.0, diag_y, width, diag_h);
        let _ = cr.fill();

        let margin = 30.0;
        let gauge_w = 60.0;
        let gauge_x = width / 2.0 - gauge_w / 2.0;
        let gauge_top = diag_y + margin;
        let gauge_h = (diag_h - margin * 2.0).max(40.0);

        // Helper: position (0..1) to pixel Y (0=bottom, 1=top of gauge)
        let pos_to_y = |p: f32| -> f64 {
            gauge_top + gauge_h - (p as f64 * gauge_h)
        };

        // Gauge background
        cr.set_source_rgba(0.15, 0.15, 0.25, 1.0);
        cr.rectangle(gauge_x, gauge_top, gauge_w, gauge_h);
        let _ = cr.fill();

        // Gauge border — pulses brighter when brain is pressing
        if live.action_pressing {
            cr.set_source_rgba(0.6, 0.8, 0.9, 0.9);
        } else {
            cr.set_source_rgba(0.4, 0.4, 0.5, 0.8);
        }
        cr.set_line_width(1.5);
        cr.rectangle(gauge_x, gauge_top, gauge_w, gauge_h);
        let _ = cr.stroke();

        // Ghost overlay: raw (unfiltered) bar zone and fish dot at low opacity
        {
            let raw_bar_top_y = pos_to_y(live.raw_bar_top);
            let raw_bar_bot_y = pos_to_y(live.raw_bar_bottom);
            let raw_bar_h = raw_bar_bot_y - raw_bar_top_y;
            // Dim yellow fill
            cr.set_source_rgba(0.8, 0.7, 0.2, 0.15);
            cr.rectangle(gauge_x + 2.0, raw_bar_top_y, gauge_w - 4.0, raw_bar_h);
            let _ = cr.fill();
            // Dim yellow border
            cr.set_source_rgba(0.8, 0.7, 0.2, 0.3);
            cr.set_line_width(1.0);
            cr.rectangle(gauge_x + 2.0, raw_bar_top_y, gauge_w - 4.0, raw_bar_h);
            let _ = cr.stroke();

            // Raw fish dot: dim gold
            let raw_fish_y = pos_to_y(live.raw_dot_position);
            cr.set_source_rgba(0.973, 0.710, 0.0, 0.25);
            cr.arc(gauge_x + gauge_w / 2.0, raw_fish_y, 6.0, 0.0, std::f64::consts::PI * 2.0);
            let _ = cr.fill();
        }

        // Draw bar (catch zone) — green rectangle
        let bar_y_top = pos_to_y(live.bar_top);
        let bar_y_bottom = pos_to_y(live.bar_bottom);
        let bar_h = bar_y_bottom - bar_y_top;
        if live.action_pressing {
            cr.set_source_rgba(0.2, 0.7, 0.3, 0.5);
        } else {
            cr.set_source_rgba(0.2, 0.5, 0.3, 0.4);
        }
        cr.rectangle(gauge_x + 2.0, bar_y_top, gauge_w - 4.0, bar_h);
        let _ = cr.fill();

        // Bar border
        cr.set_source_rgba(0.3, 0.8, 0.4, 0.8);
        cr.set_line_width(1.0);
        cr.rectangle(gauge_x + 2.0, bar_y_top, gauge_w - 4.0, bar_h);
        let _ = cr.stroke();

        // Bar center line
        let bar_center_y = pos_to_y(live.bar_position);
        cr.set_source_rgba(0.3, 0.8, 0.4, 0.6);
        cr.set_line_width(1.0);
        cr.move_to(gauge_x + 4.0, bar_center_y);
        cr.line_to(gauge_x + gauge_w - 4.0, bar_center_y);
        let _ = cr.stroke();

        // Draw fish dot — gold inside bar, red outside
        let fish_y = pos_to_y(live.fish_position);
        let fish_inside = live.fish_position >= live.bar_bottom && live.fish_position <= live.bar_top;
        if fish_inside {
            cr.set_source_rgba(0.973, 0.710, 0.0, 1.0);
        } else {
            cr.set_source_rgba(0.914, 0.271, 0.376, 1.0);
        }
        cr.arc(gauge_x + gauge_w / 2.0, fish_y, 6.0, 0.0, std::f64::consts::PI * 2.0);
        let _ = cr.fill();
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.8);
        cr.set_line_width(1.0);
        cr.arc(gauge_x + gauge_w / 2.0, fish_y, 6.0, 0.0, std::f64::consts::PI * 2.0);
        let _ = cr.stroke();

        // Progress bar on the right side
        let prog_x = gauge_x + gauge_w + 16.0;
        let prog_w = 14.0;
        cr.set_source_rgba(0.15, 0.15, 0.25, 1.0);
        cr.rectangle(prog_x, gauge_top, prog_w, gauge_h);
        let _ = cr.fill();
        let prog_fill_h = live.progress as f64 * gauge_h;
        cr.set_source_rgba(0.325, 0.847, 0.984, 0.8);
        cr.rectangle(prog_x, gauge_top + gauge_h - prog_fill_h, prog_w, prog_fill_h);
        let _ = cr.fill();
        cr.set_source_rgba(0.4, 0.4, 0.5, 0.8);
        cr.set_line_width(1.0);
        cr.rectangle(prog_x, gauge_top, prog_w, gauge_h);
        let _ = cr.stroke();

        // Progress label
        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_source_rgba(0.8, 0.8, 0.85, 1.0);
        cr.set_font_size(11.0);
        cr.move_to(prog_x - 2.0, gauge_top - 6.0);
        let _ = cr.show_text("Prog");
        cr.move_to(prog_x, gauge_top + gauge_h + 16.0);
        let _ = cr.show_text(&format!("{:.0}%", live.progress * 100.0));

        // Scale labels on gauge
        cr.set_font_size(9.0);
        cr.set_source_rgba(0.6, 0.6, 0.65, 1.0);
        cr.move_to(gauge_x - 22.0, gauge_top + 4.0);
        let _ = cr.show_text("1.0");
        cr.move_to(gauge_x - 22.0, gauge_top + gauge_h + 4.0);
        let _ = cr.show_text("0.0");
        cr.move_to(gauge_x - 22.0, gauge_top + gauge_h / 2.0 + 4.0);
        let _ = cr.show_text("0.5");

        // --- Left side readouts: SkillCheckInput features + brain P(press) ---
        let readout_x = 16.0;
        let readout_size = 12.0;
        let readout_line = 18.0;
        let mut ry = gauge_top;

        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
        cr.set_font_size(readout_size);
        cr.set_source_rgba(0.7, 0.7, 0.8, 1.0);
        cr.move_to(readout_x, ry);
        let _ = cr.show_text("Inputs");
        ry += readout_line + 2.0;

        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(readout_size);

        let readouts: [(&str, f32); 10] = [
            ("bar_pos", live.bar_position),
            ("bar_top", live.bar_top),
            ("bar_bot", live.bar_bottom),
            ("bar_vel", live.bar_velocity),
            ("bar_acc", live.bar_acceleration),
            ("fish_pos", live.fish_position),
            ("fish_vel", live.fish_velocity),
            ("fish_acc", live.fish_acceleration),
            ("progress", live.progress),
            ("P(press)", live.brain_prob),
        ];

        for (i, (name, val)) in readouts.iter().enumerate() {
            // Highlight P(press) differently
            if i == 9 {
                cr.set_source_rgba(0.325, 0.847, 0.984, 1.0);
            } else {
                cr.set_source_rgba(0.55, 0.55, 0.65, 1.0);
            }
            cr.move_to(readout_x, ry);
            let _ = cr.show_text(name);
            if i == 9 {
                cr.set_source_rgba(0.325, 0.847, 0.984, 1.0);
            } else {
                cr.set_source_rgba(0.9, 0.9, 0.9, 1.0);
            }
            cr.move_to(readout_x + 80.0, ry);
            let _ = cr.show_text(&format!("{:+.3}", val));
            ry += readout_line;
        }

        // --- Status line at top of diagram ---
        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
        cr.set_font_size(13.0);
        let phase_str = if live.controller_phase.is_empty() { "idle" } else { &live.controller_phase };
        let action_str = if live.action_pressing { "PRESSING" } else { "released" };
        let status = format!("{}  |  {}  |  P={:.2}", phase_str, action_str, live.brain_prob);
        let status_w = cr.text_extents(&status).map(|e| e.width()).unwrap_or(0.0);
        if live.action_pressing {
            cr.set_source_rgba(0.325, 0.847, 0.984, 1.0);
        } else {
            cr.set_source_rgba(0.7, 0.7, 0.75, 1.0);
        }
        cr.move_to((width - status_w) / 2.0, diag_y + 18.0);
        let _ = cr.show_text(&status);

        // --- Click-to-fish hint at bottom ---
        cr.select_font_face(font, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(10.0);
        cr.set_source_rgba(0.35, 0.35, 0.45, 1.0);
        let hint = if state.agent_pressing {
            "FISHING (release to stop)"
        } else {
            "Click and hold anywhere to fish (human override)"
        };
        let hint_w = cr.text_extents(hint).map(|e| e.width()).unwrap_or(0.0);
        cr.move_to((width - hint_w) / 2.0, diag_y + diag_h - 8.0);
        let _ = cr.show_text(hint);
    }
}
