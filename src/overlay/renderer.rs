//! Cairo debug drawing.
//!
//! All rendering for the overlay happens here.  The public entry point is
//! [`render`], which is called from the GTK4 `DrawingArea` draw callback.

use super::{DebugStrip, DetectedShape, OverlayState};
use cairo::Context;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TEXT_FONT: &str = "monospace";
const PANEL_BG: (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.70);
const PANEL_FG: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 1.0);
const GAUGE_BG: (f64, f64, f64, f64) = (0.2, 0.2, 0.2, 0.7);
const GAUGE_FG: (f64, f64, f64, f64) = (0.1, 0.9, 0.3, 0.9);

const INFO_FONT_SIZE: f64 = 13.0;
const LABEL_FONT_SIZE: f64 = 10.0;
const GAUGE_HEIGHT: f64 = 14.0;

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Render the fullscreen transparent overlay.
///
/// Shapes are drawn at their native screen coordinates (1:1 mapping).
/// `width` and `height` are the overlay dimensions (= screen resolution).
pub fn render(cr: &Context, width: f64, height: f64, state: &OverlayState) {
    // Clear to fully transparent.
    cr.set_operator(cairo::Operator::Source);
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.0);
    let _ = cr.paint();
    cr.set_operator(cairo::Operator::Over);

    // The overlay window is positioned and sized to match the game window,
    // so we just scale frame pixels to fit the overlay dimensions.
    let (scale, ox, oy) = if let Some(ref frame) = state.frame {
        let fw = frame.width() as f64;
        let fh = frame.height() as f64;
        let s = (width / fw).min(height / fh);
        let o_x = (width - fw * s) / 2.0;
        let o_y = (height - fh * s) / 2.0;
        (s, o_x, o_y)
    } else {
        (1.0, 0.0, 0.0)
    };

    // Draw detected shapes at screen coordinates.
    draw_detected_shapes(cr, &state.shapes, scale, ox, oy);

    // Compact status in bottom-left corner
    let backend_tag = if state.cuda_active { "CUDA+cuDNN" } else { "CPU" };
    let status = if !state.controller_phase.is_empty() {
        // Automation active: show controller phase + brain action
        let brain_part = if !state.brain_name.is_empty() {
            if !state.brain_action.is_empty() {
                format!(" [{}] {}", state.brain_name, state.brain_action)
            } else {
                format!(" [{}]", state.brain_name)
            }
        } else {
            String::new()
        };
        format!(
            "{}{} | {:.1}ms YOLO ({}) | {:.0}fps",
            state.controller_phase, brain_part, state.inference_ms, backend_tag, state.fps
        )
    } else {
        format!(
            "{} | {:.1}ms YOLO ({}) | {:.0}fps",
            state.phase, state.inference_ms, backend_tag, state.fps
        )
    };
    draw_text_with_bg(cr, 8.0, height - 24.0, &status, INFO_FONT_SIZE);

    // Progress gauge in bottom-left, above status
    if state.progress > 0.0 {
        draw_progress_gauge(cr, 8.0, height - 44.0, 120.0, GAUGE_HEIGHT, state.progress);
    }

    // Debug column strips to the right of status bar
    if !state.debug_strips.is_empty() {
        let strip_x = 140.0;
        let strip_y = height - 24.0;
        draw_debug_strips(cr, strip_x, strip_y, &state.debug_strips);
    }

    // Brain debug: stats text + network activation diagram
    if let Some(ref debug) = state.brain_debug {
        draw_brain_stats(cr, 8.0, height - 90.0, debug, state);
        // Network diagram: top-left corner
        draw_network_diagram(cr, 4.0, 4.0, debug);
    }
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

/// Draw a single line of text at (`x`, `y`) using a monospace font.
pub fn draw_text(cr: &Context, x: f64, y: f64, text: &str, size: f64) {
    cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
    cr.set_font_size(size);
    cr.move_to(x, y + size); // Cairo draws text from baseline
    cr.set_source_rgba(PANEL_FG.0, PANEL_FG.1, PANEL_FG.2, PANEL_FG.3);
    let _ = cr.show_text(text);
}

/// Draw text with a semi-transparent background pill for readability.
fn draw_text_with_bg(cr: &Context, x: f64, y: f64, text: &str, size: f64) {
    cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
    cr.set_font_size(size);
    let extents = match cr.text_extents(text) {
        Ok(e) => e,
        Err(_) => return,
    };
    let pad = 3.0;

    // Background
    cr.set_source_rgba(PANEL_BG.0, PANEL_BG.1, PANEL_BG.2, PANEL_BG.3);
    cr.rectangle(
        x - pad,
        y - pad,
        extents.width() + 2.0 * pad,
        size + 2.0 * pad,
    );
    let _ = cr.fill();

    // Text
    cr.move_to(x, y + size);
    cr.set_source_rgba(PANEL_FG.0, PANEL_FG.1, PANEL_FG.2, PANEL_FG.3);
    let _ = cr.show_text(text);
}


// ---------------------------------------------------------------------------
// Shape drawing
// ---------------------------------------------------------------------------

/// Draw detected contour outlines.  Coordinates are in frame-pixel space;
/// `scale`, `ox`, `oy` map them into the thumbnail area.
pub fn draw_detected_shapes(
    cr: &Context,
    shapes: &[DetectedShape],
    scale: f64,
    ox: f64,
    oy: f64,
) {
    for shape in shapes {
        let (r, g, b, a) = shape.color;
        cr.set_source_rgba(r, g, b, a);
        cr.set_line_width(2.0);

        if let Some(&(x0, y0)) = shape.vertices.first() {
            cr.move_to(ox + x0 * scale, oy + y0 * scale);
            for &(x, y) in &shape.vertices[1..] {
                cr.line_to(ox + x * scale, oy + y * scale);
            }
            cr.close_path();
            let _ = cr.stroke();

            // Optional label
            if let Some(ref label) = shape.label {
                draw_text_with_bg(
                    cr,
                    ox + x0 * scale + 4.0,
                    oy + y0 * scale - LABEL_FONT_SIZE - 2.0,
                    label,
                    LABEL_FONT_SIZE,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State info panel
// ---------------------------------------------------------------------------


/// Draw a horizontal progress gauge.
fn draw_progress_gauge(cr: &Context, x: f64, y: f64, width: f64, height: f64, progress: f32) {
    let p = progress.clamp(0.0, 1.0) as f64;

    // Background
    cr.set_source_rgba(GAUGE_BG.0, GAUGE_BG.1, GAUGE_BG.2, GAUGE_BG.3);
    cr.rectangle(x, y, width, height);
    let _ = cr.fill();

    // Filled portion
    cr.set_source_rgba(GAUGE_FG.0, GAUGE_FG.1, GAUGE_FG.2, GAUGE_FG.3);
    cr.rectangle(x, y, width * p, height);
    let _ = cr.fill();

    // Border
    cr.set_source_rgba(0.8, 0.8, 0.8, 0.6);
    cr.set_line_width(1.0);
    cr.rectangle(x, y, width, height);
    let _ = cr.stroke();

    // Percentage text
    let label = format!("{:.0}%", progress * 100.0);
    cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Bold);
    cr.set_font_size(LABEL_FONT_SIZE);
    let extents = match cr.text_extents(&label) {
        Ok(e) => e,
        Err(_) => return,
    };
    cr.move_to(
        x + (width - extents.width()) / 2.0,
        y + (height + LABEL_FONT_SIZE) / 2.0 - 1.0,
    );
    cr.set_source_rgba(1.0, 1.0, 1.0, 1.0);
    let _ = cr.show_text(&label);
}

// ---------------------------------------------------------------------------
// Debug column strips
// ---------------------------------------------------------------------------

/// Pixel width of each rendered debug strip column.
const STRIP_PX_WIDTH: f64 = 24.0;
/// Horizontal gap between strips.
const STRIP_GAP: f64 = 8.0;
/// Maximum rendered height of a strip.
const STRIP_MAX_HEIGHT: f64 = 300.0;

/// Draw debug column strips as vertical towers of colored pixels.
///
/// Each strip is rendered as a vertical bar of actual pixel colors from the
/// center column scan, with horizontal marker lines overlaid at detected
/// boundaries (gauge bounds, player bar edges, fish dot, progress fill).
///
/// Strips are drawn growing **upward** from `(base_x, base_y)`, left to right.
fn draw_debug_strips(cr: &Context, base_x: f64, base_y: f64, strips: &[DebugStrip]) {
    let mut x = base_x;

    const DUAL_COL_WIDTH: f64 = 5.0;

    for strip in strips {
        if strip.pixels.is_empty() {
            continue;
        }

        let has_grid = strip.pixel_grid.as_ref().is_some_and(|g| !g.is_empty());
        let has_secondary = strip.secondary_pixels.as_ref().is_some_and(|s| !s.is_empty());

        // Determine grid column count (for pixel width calculation).
        let grid_cols = if has_grid {
            // SAFETY: guarded by has_grid check above
            strip.pixel_grid.as_ref().unwrap()[0].len() as f64
        } else {
            0.0
        };

        // Total width: grid columns (1px each) + optional secondary column.
        let secondary_w = if has_secondary { DUAL_COL_WIDTH } else { 0.0 };
        let primary_w = if has_grid { grid_cols } else if has_secondary { DUAL_COL_WIDTH } else { STRIP_PX_WIDTH };
        let total_w = primary_w + secondary_w;

        let n_rows = strip.pixels.len() as f64;
        let strip_h = STRIP_MAX_HEIGHT.min(n_rows);
        let row_h = strip_h / n_rows;
        let top_y = base_y - strip_h;

        // Background
        cr.set_source_rgba(0.0, 0.0, 0.0, 0.6);
        cr.rectangle(x - 1.0, top_y - LABEL_FONT_SIZE - 4.0, total_w + 2.0, strip_h + LABEL_FONT_SIZE + 6.0);
        let _ = cr.fill();

        // Label above strip
        draw_text(cr, x, top_y - LABEL_FONT_SIZE - 2.0, &strip.label, LABEL_FONT_SIZE);

        // Draw pixel data: 2D grid if available, else solid-color 1D rows.
        if let Some(ref grid) = strip.pixel_grid {
            let col_w = if grid_cols > 0.0 { primary_w / grid_cols } else { 1.0 };
            for (i, row) in grid.iter().enumerate() {
                let ry = top_y + i as f64 * row_h;
                for (j, rgb) in row.iter().enumerate() {
                    cr.set_source_rgba(
                        rgb[0] as f64 / 255.0,
                        rgb[1] as f64 / 255.0,
                        rgb[2] as f64 / 255.0,
                        1.0,
                    );
                    cr.rectangle(x + j as f64 * col_w, ry, col_w.max(0.5), row_h.max(0.5));
                    let _ = cr.fill();
                }
            }
        } else {
            for (i, rgb) in strip.pixels.iter().enumerate() {
                let ry = top_y + i as f64 * row_h;
                cr.set_source_rgba(
                    rgb[0] as f64 / 255.0,
                    rgb[1] as f64 / 255.0,
                    rgb[2] as f64 / 255.0,
                    1.0,
                );
                cr.rectangle(x, ry, primary_w, row_h.max(1.0));
                let _ = cr.fill();
            }
        }

        // Draw secondary pixel rows (right sub-column, e.g. green mask)
        if let Some(ref secondary) = strip.secondary_pixels {
            let sx = x + primary_w;
            for (i, rgb) in secondary.iter().enumerate() {
                let ry = top_y + i as f64 * row_h;
                cr.set_source_rgba(
                    rgb[0] as f64 / 255.0,
                    rgb[1] as f64 / 255.0,
                    rgb[2] as f64 / 255.0,
                    1.0,
                );
                cr.rectangle(sx, ry, DUAL_COL_WIDTH, row_h.max(1.0));
                let _ = cr.fill();
            }
        }

        // Draw marker lines
        for marker in &strip.markers {
            let my = top_y + marker.row as f64 * row_h;
            let (r, g, b, a) = marker.color;
            cr.set_source_rgba(r, g, b, a);
            cr.set_line_width(1.5);
            cr.move_to(x, my);
            cr.line_to(x + total_w, my);
            let _ = cr.stroke();

            // Small label to the right
            if let Some(ref label) = marker.label {
                cr.set_source_rgba(r, g, b, a);
                cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
                cr.set_font_size(8.0);
                cr.move_to(x + total_w + 2.0, my + 3.0);
                let _ = cr.show_text(label);
            }
        }

        // Border
        cr.set_source_rgba(0.5, 0.5, 0.5, 0.5);
        cr.set_line_width(1.0);
        cr.rectangle(x, top_y, total_w, strip_h);
        let _ = cr.stroke();

        x += total_w + STRIP_GAP + 30.0; // extra space for marker labels
    }
}

// ---------------------------------------------------------------------------
// Brain debug rendering
// ---------------------------------------------------------------------------

/// Draw brain stats as a compact text panel.
fn draw_brain_stats(
    cr: &Context,
    x: f64,
    y: f64,
    debug: &crate::brain::BrainDebugInfo,
    #[allow(unused)] _state: &OverlayState,
) {
    let shadow_tag = if debug.shadow { " SHADOW" } else { "" };
    let line = format!(
        "P={:.2} gap={:+.3}{} | loss={:.4} step={}",
        debug.prob, debug.reward, shadow_tag, debug.last_loss, debug.training_steps,
    );
    draw_text_with_bg(cr, x, y, &line, INFO_FONT_SIZE);
}

/// Map an activation value to RGB: positive → red, negative → blue-green, zero → black.
fn activation_to_rgb(val: f32, max_abs: f32) -> (f64, f64, f64) {
    if max_abs < 1e-8 {
        return (0.0, 0.0, 0.0);
    }
    let t = (val / max_abs).clamp(-1.0, 1.0) as f64;
    if t >= 0.0 {
        (t, 0.0, 0.0) // black → red
    } else {
        let s = -t;
        (0.0, s * 0.7, s) // black → blue-green
    }
}

/// Input feature names, matching the order in NeuralBrain::build_features.
const INPUT_FEATURE_LABELS: &[&str] = &[
    "gap", "edge_dist", "bar_pos", "bar_vel", "bar_acc",
    "dot_pos", "dot_vel", "dot_acc", "bar_size", "progress",
];

/// Draw the neural network as vertical columns left-to-right (input → hidden → output)
/// with input feature labels on the left. Positioned from top-left corner downward.
fn draw_network_diagram(
    cr: &Context,
    base_x: f64,
    base_y: f64, // top edge of diagram, grows downward
    debug: &crate::brain::BrainDebugInfo,
) {
    if debug.activations.is_empty() {
        return;
    }

    let node_r = 2.5;
    let node_v_spacing = 6.0;
    let layer_h_spacing = 16.0;
    let label_w = 48.0; // space for labels on the left

    let n_layers = debug.activations.len();
    let max_nodes = debug.activations.iter().map(|l| l.values.len()).max().unwrap_or(1);
    let diagram_h = (max_nodes.saturating_sub(1)) as f64 * node_v_spacing + node_r * 2.0;
    let diagram_w = (n_layers.saturating_sub(1)) as f64 * layer_h_spacing + node_r * 2.0;

    // Background
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.6);
    cr.rectangle(
        base_x,
        base_y,
        label_w + diagram_w + 8.0,
        diagram_h + 8.0,
    );
    let _ = cr.fill();

    let content_y = base_y + 4.0; // top padding
    let nodes_x = base_x + label_w; // nodes start after labels

    // Input feature labels on the left, aligned with input nodes
    if let Some(input_layer) = debug.activations.first() {
        let n = input_layer.values.len();
        let col_h = (n.saturating_sub(1)) as f64 * node_v_spacing;
        let y_start = content_y + (diagram_h - col_h) / 2.0;

        cr.set_source_rgba(0.8, 0.8, 0.8, 0.9);
        cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(8.0);

        for (i, &label) in INPUT_FEATURE_LABELS.iter().enumerate() {
            if i >= n { break; }
            let cy = y_start + i as f64 * node_v_spacing;
            // Right-align labels by measuring text width
            if let Ok(extents) = cr.text_extents(label) {
                cr.move_to(nodes_x - extents.width() - 4.0, cy + 3.0);
            } else {
                cr.move_to(nodes_x - 30.0, cy + 3.0);
            }
            let _ = cr.show_text(label);
        }
    }

    // Draw layer columns left-to-right
    for (li, layer) in debug.activations.iter().enumerate() {
        let cx = nodes_x + node_r + li as f64 * layer_h_spacing;
        let n = layer.values.len();
        let col_h = (n.saturating_sub(1)) as f64 * node_v_spacing;
        let y_start = content_y + (diagram_h - col_h) / 2.0;

        let max_abs = layer.values.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);

        for (ni, &val) in layer.values.iter().enumerate() {
            let cy = y_start + ni as f64 * node_v_spacing;
            let (r, g, b) = activation_to_rgb(val, max_abs);

            cr.set_source_rgba(r, g, b, 1.0);
            cr.arc(cx, cy, node_r, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();

            cr.set_source_rgba(0.3, 0.3, 0.3, 0.4);
            cr.set_line_width(0.5);
            cr.arc(cx, cy, node_r, 0.0, std::f64::consts::TAU);
            let _ = cr.stroke();
        }
    }
}
