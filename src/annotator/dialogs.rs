//! Training dialog helper functions for the annotator module.

use gtk4::glib;
use gtk4::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Training Dialog helpers
// ---------------------------------------------------------------------------

/// ANSI SGR color code -> GDK RGBA name.
fn sgr_to_color(code: u32) -> Option<&'static str> {
    match code {
        30 => Some("#555753"), // black (bright)
        31 => Some("#cc0000"), // red
        32 => Some("#4e9a06"), // green
        33 => Some("#c4a000"), // yellow
        34 => Some("#3465a4"), // blue
        35 => Some("#75507b"), // magenta
        36 => Some("#06989a"), // cyan
        37 => Some("#d3d7cf"), // white
        // bright variants
        90 => Some("#555753"),
        91 => Some("#ef2929"),
        92 => Some("#8ae234"),
        93 => Some("#fce94f"),
        94 => Some("#729fcf"),
        95 => Some("#ad7fa8"),
        96 => Some("#34e2e2"),
        97 => Some("#eeeeec"),
        _ => None,
    }
}

/// Insert text with ANSI color support into a GTK TextBuffer.
/// Parses SGR escape sequences and applies TextTags for foreground colors.
/// Handles \r (carriage return) by overwriting the current line.
pub(super) fn insert_ansi(buffer: &gtk4::TextBuffer, text: &str) {
    let tag_table = buffer.tag_table();
    let mut chars = text.chars().peekable();
    let mut current_tag: Option<String> = None;

    while chars.peek().is_some() {
        if chars.peek() == Some(&'\x1b') {
            chars.next(); // consume ESC
            if chars.peek() == Some(&'[') {
                chars.next(); // consume '['
                // Collect the parameter string until the final byte
                let mut params = String::new();
                while let Some(&ch) = chars.peek() {
                    chars.next();
                    if ch.is_ascii_alphabetic() || ch == '~' {
                        if ch == 'm' {
                            // SGR sequence -- parse color codes
                            if params.is_empty() || params == "0" {
                                current_tag = None; // reset
                            } else {
                                for part in params.split(';') {
                                    if let Ok(code) = part.parse::<u32>() {
                                        if code == 0 {
                                            current_tag = None;
                                        } else if code == 1 {
                                            // bold -- keep current color
                                        } else if let Some(color) = sgr_to_color(code) {
                                            let tag_name = format!("ansi_{}", code);
                                            if tag_table.lookup(&tag_name).is_none() {
                                                let tag = buffer.create_tag(
                                                    Some(&tag_name),
                                                    &[("foreground", &color.to_string())],
                                                );
                                                drop(tag);
                                            }
                                            current_tag = Some(tag_name);
                                        }
                                    }
                                }
                            }
                        }
                        // For any other final byte, just consume the sequence
                        break;
                    }
                    params.push(ch);
                }
            } else {
                // OSC or other -- consume next char
                chars.next();
            }
        } else if chars.peek() == Some(&'\r') {
            chars.next(); // consume \r
            // Carriage return: delete from the last newline to end of buffer
            // (overwrites current line, like a terminal)
            let end = buffer.end_iter();
            let mut line_start = end.clone();
            if line_start.backward_line() {
                line_start.forward_line();
            } else {
                line_start = buffer.start_iter();
            }
            // Only delete if there's content to overwrite
            if line_start.offset() < end.offset() {
                let mut ms = line_start;
                let mut me = end;
                buffer.delete(&mut ms, &mut me);
            }
        } else {
            // Collect plain text until the next escape or \r
            let mut chunk = String::new();
            while let Some(&ch) = chars.peek() {
                if ch == '\x1b' || ch == '\r' {
                    break;
                }
                chunk.push(ch);
                chars.next();
            }
            let mut end = buffer.end_iter();
            if let Some(ref tag_name) = current_tag {
                if let Some(tag) = tag_table.lookup(tag_name) {
                    buffer.insert_with_tags(&mut end, &chunk, &[&tag]);
                } else {
                    buffer.insert(&mut end, &chunk);
                }
            } else {
                buffer.insert(&mut end, &chunk);
            }
        }
    }
}

/// Poll an async_channel receiver and dispatch messages to the console.
/// Returns a closure that stops polling when called.
pub(super) fn poll_console_channel(
    rx: async_channel::Receiver<String>,
    buffer: gtk4::TextBuffer,
    text_view: gtk4::TextView,
    done_btn: gtk4::Button,
) {
    glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
        while let Ok(msg) = rx.try_recv() {
            if msg.starts_with("__DONE_") {
                done_btn.set_sensitive(true);
                return glib::ControlFlow::Break;
            }
            if msg.trim().is_empty() {
                continue;
            }
            insert_ansi(&buffer, &format!("> {}\n", msg));
            let mark = buffer.create_mark(None, &buffer.end_iter(), false);
            text_view.scroll_mark_onscreen(&mark);
            buffer.delete_mark(&mark);
        }
        glib::ControlFlow::Continue
    });
}

/// Poll training process output, capturing __TRAINING_RESULT__ for completion popup + notification.
pub(super) fn poll_training_channel(
    rx: async_channel::Receiver<String>,
    buffer: gtk4::TextBuffer,
    text_view: gtk4::TextView,
    done_btn: gtk4::Button,
    parent_window: gtk4::Window,
    csv_stop_flag: Rc<RefCell<bool>>,
) {
    let training_result: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let result_clone = training_result.clone();

    glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
        while let Ok(msg) = rx.try_recv() {
            if msg.starts_with("__DONE_") {
                done_btn.set_sensitive(true);

                // Stop the CSV polling timer
                *csv_stop_flag.borrow_mut() = true;

                // Show completion popup with training results
                let result_json = result_clone.borrow().clone();
                show_training_complete(&parent_window, result_json.as_deref(), msg.contains("OK"));

                return glib::ControlFlow::Break;
            }
            // Capture the structured result line
            if let Some(json_str) = msg.strip_prefix("__TRAINING_RESULT__") {
                *result_clone.borrow_mut() = Some(json_str.to_string());
                continue;
            }
            if msg.trim().is_empty() {
                continue;
            }
            insert_ansi(&buffer, &format!("> {}\n", msg));
            let mark = buffer.create_mark(None, &buffer.end_iter(), false);
            text_view.scroll_mark_onscreen(&mark);
            buffer.delete_mark(&mark);
        }
        glib::ControlFlow::Continue
    });
}

/// Show training completion popup and send a desktop notification.
pub(super) fn show_training_complete(parent: &gtk4::Window, result_json: Option<&str>, success: bool) {
    let (title, body) = if success {
        let mut lines = Vec::new();
        if let Some(json_str) = result_json {
            if let Ok(metrics) = serde_json::from_str::<serde_json::Value>(json_str) {
                // Training summary
                if let Some(v) = metrics.get("epochs_completed").and_then(|v| v.as_u64()) {
                    lines.push(format!("Epochs: {}", v));
                }
                if let Some(v) = metrics.get("training_time_s").and_then(|v| v.as_f64()) {
                    let mins = (v / 60.0).floor() as u32;
                    let secs = (v % 60.0).round() as u32;
                    lines.push(format!("Training time: {}m {}s", mins, secs));
                }
                lines.push(String::new()); // spacer

                // Detection metrics
                if let Some(v) = metrics.get("precision").and_then(|v| v.as_f64()) {
                    lines.push(format!("Precision: {:.1}%", v * 100.0));
                }
                if let Some(v) = metrics.get("recall").and_then(|v| v.as_f64()) {
                    lines.push(format!("Recall: {:.1}%", v * 100.0));
                }
                if let Some(v) = metrics.get("mAP50").and_then(|v| v.as_f64()) {
                    lines.push(format!("mAP50: {:.1}%", v * 100.0));
                }
                if let Some(v) = metrics.get("mAP50-95").and_then(|v| v.as_f64()) {
                    lines.push(format!("mAP50-95: {:.1}%", v * 100.0));
                }

                // Pose metrics
                let has_pose = ["pose_precision", "pose_recall", "pose_mAP50", "pose_mAP50-95"]
                    .iter().any(|k| metrics.get(*k).is_some());
                if has_pose {
                    lines.push(String::new());
                    if let Some(v) = metrics.get("pose_precision").and_then(|v| v.as_f64()) {
                        lines.push(format!("Pose Precision: {:.1}%", v * 100.0));
                    }
                    if let Some(v) = metrics.get("pose_recall").and_then(|v| v.as_f64()) {
                        lines.push(format!("Pose Recall: {:.1}%", v * 100.0));
                    }
                    if let Some(v) = metrics.get("pose_mAP50").and_then(|v| v.as_f64()) {
                        lines.push(format!("Pose mAP50: {:.1}%", v * 100.0));
                    }
                    if let Some(v) = metrics.get("pose_mAP50-95").and_then(|v| v.as_f64()) {
                        lines.push(format!("Pose mAP50-95: {:.1}%", v * 100.0));
                    }
                }

                // Losses
                let has_losses = ["val_box_loss", "val_pose_loss", "val_cls_loss", "val_dfl_loss"]
                    .iter().any(|k| metrics.get(*k).is_some());
                if has_losses {
                    lines.push(String::new()); // spacer
                    for (key, label) in [
                        ("val_box_loss", "Box loss"),
                        ("val_pose_loss", "Pose loss"),
                        ("val_cls_loss", "Class loss"),
                        ("val_dfl_loss", "DFL loss"),
                    ] {
                        if let Some(v) = metrics.get(key).and_then(|v| v.as_f64()) {
                            lines.push(format!("{}: {:.4}", label, v));
                        }
                    }
                }

                // Model info
                if let Some(v) = metrics.get("model_size_mb").and_then(|v| v.as_f64()) {
                    lines.push(String::new()); // spacer
                    lines.push(format!("Model size: {:.1} MB", v));
                }
            }
        }
        let body = if lines.is_empty() {
            "Training completed successfully.".to_string()
        } else {
            lines.join("\n")
        };
        ("Training Complete", body)
    } else {
        ("Training Failed", "Training process exited with an error.".to_string())
    };

    // Desktop notification via notify-send
    let notif_body = body.replace('\n', " | ");
    let _ = std::process::Command::new("notify-send")
        .args(["--app-name=idlefishing", "--icon=dialog-information", title, &notif_body])
        .spawn();

    // GTK popup dialog
    #[allow(deprecated)]
    let popup = gtk4::MessageDialog::new(
        Some(parent),
        gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
        if success { gtk4::MessageType::Info } else { gtk4::MessageType::Error },
        gtk4::ButtonsType::Ok,
        &format!("{}\n\n{}", title, body),
    );
    #[allow(deprecated)]
    popup.connect_response(|dlg, _| dlg.close());
    popup.show();
}
