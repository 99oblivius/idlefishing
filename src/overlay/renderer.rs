//! Cairo debug drawing.
//!
//! All rendering for the overlay happens here.  The public entry point is
//! [`render`], which is called from the GTK4 `DrawingArea` draw callback.

use super::{DebugStrip, DetectedShape, OverlayState};
use cairo::{Context, Format, ImageSurface};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TEXT_FONT: &str = "monospace";
const PANEL_BG: (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.70);
const PANEL_FG: (f64, f64, f64, f64) = (1.0, 1.0, 1.0, 1.0);
const BAR_COLOR: (f64, f64, f64, f64) = (0.2, 0.6, 1.0, 0.9);
const DOT_COLOR: (f64, f64, f64, f64) = (1.0, 0.3, 0.3, 0.9);
const VELOCITY_COLOR: (f64, f64, f64, f64) = (1.0, 1.0, 0.2, 0.8);
const GAUGE_BG: (f64, f64, f64, f64) = (0.2, 0.2, 0.2, 0.7);
const GAUGE_FG: (f64, f64, f64, f64) = (0.1, 0.9, 0.3, 0.9);

const INFO_FONT_SIZE: f64 = 13.0;
const LABEL_FONT_SIZE: f64 = 10.0;
const PADDING: f64 = 6.0;
const MARKER_RADIUS: f64 = 6.0;
const ARROW_SCALE: f64 = 30.0;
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
    let mut strips_right_edge = 140.0;
    if !state.debug_strips.is_empty() {
        let strip_x = 140.0; // right of the status/gauge area
        let strip_y = height - 24.0; // bottom-aligned with status
        draw_debug_strips(cr, strip_x, strip_y, &state.debug_strips);
        // Estimate right edge: each strip ~50px wide + gap
        strips_right_edge = strip_x + state.debug_strips.len() as f64 * 70.0;
    }

    // Brain debug: stats text + network activation diagram
    if let Some(ref debug) = state.brain_debug {
        draw_brain_stats(cr, 8.0, height - 90.0, debug, state);
        // Position diagram above the brain stats lines (~height - 112)
        draw_network_diagram(cr, strips_right_edge + 10.0, height - 114.0, debug);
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
// Frame thumbnail
// ---------------------------------------------------------------------------

/// Convert an `image::RgbImage` to a Cairo `ImageSurface` and draw it scaled
/// to fit within `width x height`, centred.
pub fn draw_frame_thumbnail(cr: &Context, frame: &image::RgbImage, width: f64, height: f64) {
    let fw = frame.width() as i32;
    let fh = frame.height() as i32;

    // Build an ARGB32 surface from the RGB data.
    let mut surface = match ImageSurface::create(Format::ARgb32, fw, fh) {
        Ok(s) => s,
        Err(_) => return,
    };

    let stride = surface.stride() as usize;
    {
        let mut data = match surface.data() {
            Ok(d) => d,
            Err(_) => return,
        };
        let src = frame.as_raw();

        for y in 0..fh as usize {
            for x in 0..fw as usize {
                let si = (y * fw as usize + x) * 3;
                let di = y * stride + x * 4;
                // Cairo ARGB32 is stored as native-endian u32.
                // On little-endian: B G R A in memory.
                data[di] = src[si + 2]; // B
                data[di + 1] = src[si + 1]; // G
                data[di + 2] = src[si]; // R
                data[di + 3] = 255; // A
            }
        }
    }

    // Scale to fit
    let scale = (width / fw as f64).min(height / fh as f64);
    let ox = (width - fw as f64 * scale) / 2.0;
    let oy = (height - fh as f64 * scale) / 2.0;

    cr.save().ok();
    cr.translate(ox, oy);
    cr.scale(scale, scale);
    cr.set_source_surface(&surface, 0.0, 0.0).ok();
    // Use nearest-neighbour for crisp pixels when zoomed out.
    cr.source().set_filter(cairo::Filter::Bilinear);
    let _ = cr.paint();
    cr.restore().ok();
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
// Position markers & velocity arrows
// ---------------------------------------------------------------------------

/// Draw a small filled circle with a label.
fn draw_marker(cr: &Context, x: f64, y: f64, color: (f64, f64, f64, f64), label: &str) {
    cr.set_source_rgba(color.0, color.1, color.2, color.3);
    cr.arc(x, y, MARKER_RADIUS, 0.0, std::f64::consts::TAU);
    let _ = cr.fill();

    // Outline
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.8);
    cr.set_line_width(1.5);
    cr.arc(x, y, MARKER_RADIUS, 0.0, std::f64::consts::TAU);
    let _ = cr.stroke();

    draw_text_with_bg(
        cr,
        x + MARKER_RADIUS + 2.0,
        y - LABEL_FONT_SIZE / 2.0,
        label,
        LABEL_FONT_SIZE,
    );
}

/// Draw a velocity arrow from (`x`, `y`) with the given velocity components.
fn draw_arrow(cr: &Context, x: f64, y: f64, vx: f64, vy: f64, color: (f64, f64, f64, f64)) {
    let len = (vx * vx + vy * vy).sqrt();
    if len < 0.5 {
        return; // too small to draw
    }

    let ex = x + vx * ARROW_SCALE;
    let ey = y + vy * ARROW_SCALE;

    cr.set_source_rgba(color.0, color.1, color.2, color.3);
    cr.set_line_width(2.0);
    cr.move_to(x, y);
    cr.line_to(ex, ey);
    let _ = cr.stroke();

    // Arrowhead
    let angle = vy.atan2(vx);
    let head_len = 8.0;
    let spread = 0.45; // radians

    cr.move_to(ex, ey);
    cr.line_to(
        ex - head_len * (angle - spread).cos(),
        ey - head_len * (angle - spread).sin(),
    );
    cr.move_to(ex, ey);
    cr.line_to(
        ex - head_len * (angle + spread).cos(),
        ey - head_len * (angle + spread).sin(),
    );
    let _ = cr.stroke();
}

// ---------------------------------------------------------------------------
// State info panel
// ---------------------------------------------------------------------------

/// Draw the bottom info panel showing phase, FPS, latency, and a progress gauge.
pub fn draw_state_info(cr: &Context, state: &OverlayState, x: f64, y: f64, width: f64) {
    // Semi-transparent background
    let panel_h = 86.0;
    cr.set_source_rgba(PANEL_BG.0, PANEL_BG.1, PANEL_BG.2, PANEL_BG.3);
    cr.rectangle(x, y, width, panel_h);
    let _ = cr.fill();

    let lx = x + PADDING;
    let mut ly = y + PADDING;

    // Line 1: phase
    draw_text(cr, lx, ly, &format!("phase: {}", state.phase), INFO_FONT_SIZE);
    ly += INFO_FONT_SIZE + 4.0;

    // Line 2: FPS / latency
    draw_text(
        cr,
        lx,
        ly,
        &format!("fps: {:.1}  latency: {:.1}ms", state.fps, state.latency_ms),
        INFO_FONT_SIZE,
    );
    ly += INFO_FONT_SIZE + 4.0;

    // Line 3: positions
    draw_text(
        cr,
        lx,
        ly,
        &format!(
            "bar({:.0},{:.0}) dot({:.0},{:.0})",
            state.bar_x, state.bar_y, state.dot_x, state.dot_y
        ),
        INFO_FONT_SIZE,
    );
    ly += INFO_FONT_SIZE + 6.0;

    // Progress gauge
    draw_progress_gauge(cr, lx, ly, width - 2.0 * PADDING, GAUGE_HEIGHT, state.progress);
}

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
    state: &OverlayState,
) {
    let shadow_tag = if debug.shadow { " SHADOW" } else { "" };
    let lines = [
        format!(
            "P={:.2} R={:+.2}{} | loss={:.4} step={}",
            debug.prob, debug.reward, shadow_tag, debug.last_loss, debug.training_steps,
        ),
        format!(
            "bar={:.3} vel={:.2} | fish={:.3} vel={:.2} | prog={:.0}%",
            state.bar_y, state.dot_vy, state.dot_y, state.dot_vy, state.progress * 100.0,
        ),
    ];

    let line_h = INFO_FONT_SIZE + 3.0;
    for (i, line) in lines.iter().enumerate() {
        draw_text_with_bg(cr, x, y - (lines.len() - 1 - i) as f64 * line_h, line, INFO_FONT_SIZE);
    }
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

/// Draw the neural network as layers of colored nodes (input at bottom, output at top).
/// Each node's color represents its activation value.
fn draw_network_diagram(
    cr: &Context,
    base_x: f64,
    base_y: f64, // bottom edge of diagram, grows upward
    debug: &crate::brain::BrainDebugInfo,
) {
    if debug.activations.is_empty() {
        return;
    }

    let node_r = 2.5;
    let node_spacing = 5.5; // center-to-center horizontal
    let layer_spacing = 16.0; // vertical between layer centers

    let n_layers = debug.activations.len();
    let max_nodes = debug.activations.iter().map(|l| l.values.len()).max().unwrap_or(1);
    let diagram_w = max_nodes as f64 * node_spacing;
    let diagram_h = (n_layers.saturating_sub(1)) as f64 * layer_spacing + node_r * 2.0;

    let top_y = base_y - diagram_h;

    // Background
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.6);
    cr.rectangle(
        base_x - 4.0,
        top_y - LABEL_FONT_SIZE - 6.0,
        diagram_w + 60.0,
        diagram_h + LABEL_FONT_SIZE + 10.0,
    );
    let _ = cr.fill();

    // Title
    draw_text(cr, base_x, top_y - LABEL_FONT_SIZE - 2.0, "network", LABEL_FONT_SIZE);

    // Draw layers: index 0 = input = bottom, last = output = top
    for (li, layer) in debug.activations.iter().enumerate() {
        let y = base_y - node_r - li as f64 * layer_spacing;
        let layer_w = layer.values.len() as f64 * node_spacing;
        let x_offset = base_x + (diagram_w - layer_w) / 2.0;

        let max_abs = layer.values.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);

        for (ni, &val) in layer.values.iter().enumerate() {
            let cx = x_offset + ni as f64 * node_spacing + node_spacing / 2.0;
            let (r, g, b) = activation_to_rgb(val, max_abs);

            cr.set_source_rgba(r, g, b, 1.0);
            cr.arc(cx, y, node_r, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();

            // Subtle border
            cr.set_source_rgba(0.3, 0.3, 0.3, 0.4);
            cr.set_line_width(0.5);
            cr.arc(cx, y, node_r, 0.0, std::f64::consts::TAU);
            let _ = cr.stroke();
        }

        // Layer label to the right
        cr.set_source_rgba(0.7, 0.7, 0.7, 0.8);
        cr.select_font_face(TEXT_FONT, cairo::FontSlant::Normal, cairo::FontWeight::Normal);
        cr.set_font_size(8.0);
        cr.move_to(base_x + diagram_w + 4.0, y + 3.0);
        let _ = cr.show_text(&layer.label);
    }
}
