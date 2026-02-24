//! Training metrics chart rendering for the annotator module.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Training metrics plot
// ---------------------------------------------------------------------------

/// Parsed training metrics from YOLO results.csv.
#[derive(Clone, Debug, Default)]
pub(super) struct TrainingMetrics {
    pub epochs: Vec<f64>,
    pub columns: HashMap<String, Vec<f64>>,
}

/// Find the most recently modified `results.csv` under the `runs/` directory.
pub(super) fn find_latest_results_csv() -> Option<PathBuf> {
    let runs_dir = PathBuf::from("runs");
    if !runs_dir.exists() {
        return None;
    }
    let mut best: Option<(PathBuf, std::time::SystemTime)> = None;
    fn walk(dir: &Path, best: &mut Option<(PathBuf, std::time::SystemTime)>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, best);
                } else if p.file_name().map_or(false, |n| n == "results.csv") {
                    if let Ok(meta) = p.metadata() {
                        if let Ok(modified) = meta.modified() {
                            if best.as_ref().map_or(true, |(_, t)| modified > *t) {
                                *best = Some((p, modified));
                            }
                        }
                    }
                }
            }
        }
    }
    walk(&runs_dir, &mut best);
    best.map(|(p, _)| p)
}

/// Parse a YOLO results.csv file into `TrainingMetrics`.
pub(super) fn parse_results_csv(path: &Path) -> Option<TrainingMetrics> {
    let content = std::fs::read_to_string(path).ok()?;
    let mut lines = content.lines();
    let header_line = lines.next()?;
    let headers: Vec<String> = header_line.split(',').map(|s| s.trim().to_string()).collect();
    if headers.is_empty() {
        return None;
    }

    let mut metrics = TrainingMetrics {
        epochs: Vec::new(),
        columns: HashMap::new(),
    };
    for h in &headers {
        if h != "epoch" {
            metrics.columns.insert(h.clone(), Vec::new());
        }
    }

    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != headers.len() {
            continue;
        }
        // Parse epoch
        let epoch_idx = headers.iter().position(|h| h == "epoch")?;
        let epoch: f64 = fields[epoch_idx].trim().parse().ok()?;
        metrics.epochs.push(epoch);

        for (i, h) in headers.iter().enumerate() {
            if h == "epoch" {
                continue;
            }
            let val: f64 = fields[i].trim().parse().unwrap_or(0.0);
            if let Some(col) = metrics.columns.get_mut(h) {
                col.push(val);
            }
        }
    }

    if metrics.epochs.is_empty() {
        return None;
    }
    Some(metrics)
}

/// Chart color palette for training plot lines.
const CHART_COLORS: [(f64, f64, f64); 5] = [
    (0.914, 0.271, 0.376), // #e94560
    (0.059, 0.204, 0.376), // #0f3460
    (0.325, 0.847, 0.984), // #53d8fb
    (0.973, 0.710, 0.000), // #f8b500
    (0.435, 0.918, 0.494), // #6fea7e
];

/// Y-axis scale mode for training charts.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum ChartScale {
    /// Linear scale (default).
    Linear,
    /// Logarithmic scale -- for losses tending toward 0.
    /// Values are mapped via log10. Values <= 0 are clamped to a small epsilon.
    Log,
    /// Inverted log scale -- for metrics tending toward 1.
    /// Values are mapped via -log10(1 - x). Shows detail near 1.0.
    /// e.g. 0.9 -> 1, 0.99 -> 2, 0.999 -> 3
    InvLog,
}

/// Draw a single chart in the given region of the Cairo context.
pub(super) fn draw_chart(
    cr: &cairo::Context,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    title: &str,
    metrics: &TrainingMetrics,
    column_names: &[&str],
    scale: ChartScale,
    filter_perfect: bool,
) {
    // Isolate all Cairo state changes so consecutive draw_chart calls don't leak.
    let _ = cr.save();

    let margin_left = 55.0;
    let margin_right = 10.0;
    let margin_top = 24.0;
    let margin_bottom = 28.0;

    let plot_x = x + margin_left;
    let plot_y = y + margin_top;
    let plot_w = w - margin_left - margin_right;
    let plot_h = h - margin_top - margin_bottom;

    // Transform a data value to the scale's domain
    let to_scale = |v: f64| -> f64 {
        match scale {
            ChartScale::Linear => v,
            ChartScale::Log => v.max(1e-6).log10(),
            ChartScale::InvLog => -(1.0 - v.clamp(0.0, 1.0 - 1e-6)).log10(),
        }
    };

    // Inverse: from scale domain back to display value (for axis labels)
    let from_scale = |s: f64| -> f64 {
        match scale {
            ChartScale::Linear => s,
            ChartScale::Log => 10.0_f64.powf(s),
            ChartScale::InvLog => 1.0 - 10.0_f64.powf(-s),
        }
    };

    // Background
    cr.set_source_rgb(0.059, 0.059, 0.137); // #0f0f23
    cr.rectangle(x, y, w, h);
    let _ = cr.fill();

    // Title
    cr.set_source_rgba(0.8, 0.8, 0.85, 1.0);
    cr.set_font_size(11.0);
    let title_w = cr.text_extents(title).map(|e| e.width()).unwrap_or(0.0);
    cr.move_to(x + (w - title_w) / 2.0, y + 16.0);
    let _ = cr.show_text(title);

    if metrics.epochs.is_empty() || plot_w <= 0.0 || plot_h <= 0.0 {
        let _ = cr.restore();
        return;
    }

    // Compute Y range in scaled domain from ALL data points
    let (s_min, s_max) = {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for name in column_names {
            if let Some(vals) = metrics.columns.get(*name) {
                for &v in vals {
                    // For precision/recall charts, skip 100% values (1.0) to keep
                    // magnitudes realistic
                    if filter_perfect && (v - 1.0).abs() < 1e-9 {
                        continue;
                    }
                    let sv = to_scale(v);
                    if sv.is_finite() {
                        if sv < lo { lo = sv; }
                        if sv > hi { hi = sv; }
                    }
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            // Sensible fallback ranges per scale type
            match scale {
                ChartScale::Log => {
                    lo = -6.0; // 1e-6
                    hi = 0.0;  // 1e0
                }
                ChartScale::InvLog => {
                    lo = to_scale(0.01);
                    hi = to_scale(0.99);
                }
                ChartScale::Linear => {
                    // Use the single value (if any) +/- 10%, or [0, 1] if empty
                    if lo.is_finite() {
                        let v = lo;
                        let margin = v.abs().max(0.1) * 0.1;
                        lo = v - margin;
                        hi = v + margin;
                    } else {
                        lo = 0.0;
                        hi = 1.0;
                    }
                }
            }
        }
        // Pad the range so data points aren't right at the edges
        match scale {
            ChartScale::Log => {
                // Snap to integer powers of 10, then ensure at least 1 magnitude span
                lo = lo.floor();
                hi = hi.ceil();
                if hi <= lo { hi = lo + 1.0; }
            }
            _ => {
                // Snap to the next nearest magnitude step (like the Log charts).
                // Find the order-of-magnitude step from the data range,
                // then floor lo and ceil hi to that step.
                let span = (hi - lo).abs().max(1e-12);
                let mag = 10.0_f64.powf(span.log10().floor() - 1.0); // one digit finer than span
                lo = (lo / mag).floor() * mag;
                hi = (hi / mag).ceil() * mag;
                if hi <= lo { hi = lo + mag; }
            }
        }
        (lo, hi)
    };

    let x_min = metrics.epochs.first().copied().unwrap_or(0.0);
    let x_max = metrics.epochs.last().copied().unwrap_or(1.0);
    let x_range = if (x_max - x_min).abs() < 1e-9 { 1.0 } else { x_max - x_min };
    let s_range = if (s_max - s_min).abs() < 1e-9 { 1.0 } else { s_max - s_min };

    // Map a scaled value to pixel Y
    let to_pixel_y = |sv: f64| -> f64 {
        plot_y + plot_h - (sv - s_min) / s_range * plot_h
    };

    // Grid lines
    cr.set_source_rgba(0.5, 0.5, 0.6, 0.15);
    cr.set_line_width(0.5);
    let n_grid_y = 5;
    for i in 0..=n_grid_y {
        let frac = i as f64 / n_grid_y as f64;
        let sv = s_min + frac * s_range;
        let gy = to_pixel_y(sv);
        cr.move_to(plot_x, gy);
        cr.line_to(plot_x + plot_w, gy);
        let _ = cr.stroke();

        // Y axis label -- show the real (unscaled) value
        let val = from_scale(sv);
        cr.set_source_rgba(0.6, 0.6, 0.65, 1.0);
        cr.set_font_size(9.0);
        let label = if scale == ChartScale::InvLog {
            // Show as percentage for metrics near 1
            if val >= 0.99 {
                format!("{:.2}%", val * 100.0)
            } else {
                format!("{:.1}%", val * 100.0)
            }
        } else if val.abs() < 0.0001 {
            // Very small: show enough decimals to be meaningful
            format!("{:.6}", val)
        } else if val.abs() < 0.01 {
            format!("{:.4}", val)
        } else if val.abs() < 1.0 {
            format!("{:.3}", val)
        } else if val.abs() < 100.0 {
            format!("{:.2}", val)
        } else {
            format!("{:.0}", val)
        };
        cr.move_to(x + 2.0, gy + 3.0);
        let _ = cr.show_text(&label);
        cr.set_source_rgba(0.5, 0.5, 0.6, 0.15);
    }

    // X axis labels
    let n_grid_x = 4.min(metrics.epochs.len().saturating_sub(1));
    if n_grid_x > 0 {
        for i in 0..=n_grid_x {
            let frac = i as f64 / n_grid_x as f64;
            let gx = plot_x + frac * plot_w;
            cr.move_to(gx, plot_y);
            cr.line_to(gx, plot_y + plot_h);
            let _ = cr.stroke();

            let epoch_val = x_min + frac * x_range;
            cr.set_source_rgba(0.6, 0.6, 0.65, 1.0);
            cr.set_font_size(9.0);
            let label = format!("{:.0}", epoch_val);
            cr.move_to(gx - 6.0, plot_y + plot_h + 14.0);
            let _ = cr.show_text(&label);
            cr.set_source_rgba(0.5, 0.5, 0.6, 0.15);
        }
    }

    // Plot border
    cr.set_source_rgba(0.4, 0.4, 0.5, 0.5);
    cr.set_line_width(1.0);
    cr.rectangle(plot_x, plot_y, plot_w, plot_h);
    let _ = cr.stroke();

    // Clip data lines to the plot area so they never bleed outside the axes
    // or into neighboring charts.
    let _ = cr.save();
    cr.rectangle(plot_x, plot_y, plot_w, plot_h);
    cr.clip();

    // Draw lines
    let mut legend_entries: Vec<(&str, (f64, f64, f64))> = Vec::new();
    for (ci, name) in column_names.iter().enumerate() {
        let color = CHART_COLORS[ci % CHART_COLORS.len()];
        if let Some(vals) = metrics.columns.get(*name) {
            if vals.is_empty() {
                continue;
            }
            cr.set_source_rgb(color.0, color.1, color.2);
            cr.set_line_width(1.5);

            let mut started = false;
            for (i, &v) in vals.iter().enumerate() {
                if i >= metrics.epochs.len() {
                    break;
                }
                // Skip 100% values when filtering is enabled
                if filter_perfect && (v - 1.0).abs() < 1e-9 {
                    started = false; // break the line so we don't connect across gaps
                    continue;
                }
                let sv = to_scale(v);
                if !sv.is_finite() {
                    started = false;
                    continue;
                }
                let sx = plot_x + (metrics.epochs[i] - x_min) / x_range * plot_w;
                let sy = to_pixel_y(sv);
                if !started {
                    cr.move_to(sx, sy);
                    started = true;
                } else {
                    cr.line_to(sx, sy);
                }
            }
            let _ = cr.stroke();

            // Short name for legend: strip prefixes
            let short = name.rsplit('/').next().unwrap_or(name);
            legend_entries.push((short, color));
        }
    }

    // Restore from clip so legend draws without clipping
    let _ = cr.restore();

    // Legend (top-right corner of chart)
    if !legend_entries.is_empty() {
        let lx = plot_x + plot_w - 5.0;
        let mut ly = plot_y + 6.0;
        cr.set_font_size(8.0);
        for (label, color) in &legend_entries {
            let label_w = cr.text_extents(label).map(|e| e.width()).unwrap_or(0.0);
            // Background box for readability
            cr.set_source_rgba(0.059, 0.059, 0.137, 0.85);
            cr.rectangle(lx - label_w - 18.0, ly - 8.0, label_w + 20.0, 12.0);
            let _ = cr.fill();
            // Color swatch
            cr.set_source_rgb(color.0, color.1, color.2);
            cr.rectangle(lx - label_w - 14.0, ly - 5.0, 8.0, 6.0);
            let _ = cr.fill();
            // Text
            cr.set_source_rgba(0.8, 0.8, 0.85, 1.0);
            cr.move_to(lx - label_w - 2.0, ly);
            let _ = cr.show_text(label);
            ly += 12.0;
        }
    }

    // Restore outer save -- fully isolates this chart's state
    let _ = cr.restore();
}

/// Draw all 4 charts on the training plot DrawingArea.
pub(super) fn draw_training_plot(
    cr: &cairo::Context,
    width: f64,
    height: f64,
    metrics: &TrainingMetrics,
) {
    // Dark background fill
    cr.set_source_rgb(0.059, 0.059, 0.137);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    if metrics.epochs.is_empty() {
        // "No training data" centered message
        cr.set_source_rgba(0.5, 0.5, 0.55, 1.0);
        cr.set_font_size(16.0);
        let msg = "No training data";
        let (msg_w, msg_h) = cr.text_extents(msg)
            .map(|e| (e.width(), e.height()))
            .unwrap_or((0.0, 0.0));
        cr.move_to((width - msg_w) / 2.0, (height + msg_h) / 2.0);
        let _ = cr.show_text(msg);
        return;
    }

    let gap = 4.0;
    let cols = 2.0;
    let rows = 3.0;
    let cw = (width - gap * (cols - 1.0)) / cols;
    let ch = (height - gap * (rows - 1.0)) / rows;

    // Row 0: High-magnitude losses (box, cls, dfl)
    draw_chart(cr, 0.0, 0.0, cw, ch, "Train Loss: box/cls/dfl", metrics,
        &["train/box_loss", "train/cls_loss", "train/dfl_loss"],
        ChartScale::Log, false);

    draw_chart(cr, cw + gap, 0.0, cw, ch, "Val Loss: box/cls/dfl", metrics,
        &["val/box_loss", "val/cls_loss", "val/dfl_loss"],
        ChartScale::Log, false);

    // Row 1: Low-magnitude losses (pose, kobj)
    let row1_y = ch + gap;
    draw_chart(cr, 0.0, row1_y, cw, ch, "Train Loss: pose/kobj", metrics,
        &["train/pose_loss", "train/kobj_loss"],
        ChartScale::Log, false);

    draw_chart(cr, cw + gap, row1_y, cw, ch, "Val Loss: pose/kobj", metrics,
        &["val/pose_loss", "val/kobj_loss"],
        ChartScale::Log, false);

    // Row 2: mAP and Precision/Recall (filter 100% values)
    let row2_y = (ch + gap) * 2.0;
    draw_chart(cr, 0.0, row2_y, cw, ch, "mAP Metrics", metrics,
        &["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(P)", "metrics/mAP50-95(P)"],
        ChartScale::InvLog, false);

    draw_chart(cr, cw + gap, row2_y, cw, ch, "Precision / Recall", metrics,
        &["metrics/precision(B)", "metrics/recall(B)", "metrics/precision(P)", "metrics/recall(P)"],
        ChartScale::InvLog, true);
}
