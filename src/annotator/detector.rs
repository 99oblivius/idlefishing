//! Detector training dialog and data collection pipeline.

use gtk4::glib;
use gtk4::prelude::*;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use super::charts::*;
use super::dialogs::*;
use super::state::AnnotatorState;
use super::utils::*;

/// Open the training management dialog as a secondary window.
pub(super) fn open_training_dialog(
    parent: &gtk4::ApplicationWindow,
    data_dir: &Path,
    annotator_state: Rc<RefCell<AnnotatorState>>,
    update_ui: impl Fn() + Clone + 'static,
) {
    let dialog = gtk4::Window::builder()
        .title("Training Data Management")
        .default_width(900)
        .default_height(600)
        .transient_for(parent)
        .modal(false)
        .build();

    let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
    vbox.set_margin_start(8);
    vbox.set_margin_end(8);
    vbox.set_margin_top(8);
    vbox.set_margin_bottom(8);

    // Button row 1
    let btn_row1 = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    let prepare_btn = gtk4::Button::with_label("Prepare Dataset");
    let train_btn = gtk4::Button::with_label("Train Model");
    let toggle_view_btn = gtk4::Button::with_label("Show Console");
    let close_btn = gtk4::Button::with_label("Close");
    btn_row1.append(&prepare_btn);
    btn_row1.append(&train_btn);
    btn_row1.append(&toggle_view_btn);
    btn_row1.append(&close_btn);

    // Button row 2
    let btn_row2 = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    let archive_btn = gtk4::Button::with_label("Archive Dataset");
    let import_btn = gtk4::Button::with_label("Import Archive");
    btn_row2.append(&archive_btn);
    btn_row2.append(&import_btn);

    vbox.append(&btn_row1);
    vbox.append(&btn_row2);

    // Shared training metrics data for the plot
    let plot_metrics: Rc<RefCell<TrainingMetrics>> = Rc::new(RefCell::new(TrainingMetrics::default()));

    // Training plot DrawingArea
    let plot_area = gtk4::DrawingArea::new();
    plot_area.set_vexpand(true);
    plot_area.set_hexpand(true);
    {
        let metrics_for_draw = Rc::clone(&plot_metrics);
        plot_area.set_draw_func(move |_area, cr, width, height| {
            let m = metrics_for_draw.borrow();
            draw_training_plot(cr, width as f64, height as f64, &m);
        });
    }

    // Console output area
    let text_view = gtk4::TextView::new();
    text_view.set_editable(false);
    text_view.set_monospace(true);
    text_view.set_wrap_mode(gtk4::WrapMode::None);
    let buffer = text_view.buffer();

    let scroll = gtk4::ScrolledWindow::new();
    scroll.set_child(Some(&text_view));
    scroll.set_vexpand(true);
    scroll.set_hexpand(true);
    scroll.set_min_content_height(300);

    // Stack to switch between plot and console
    let view_stack = gtk4::Stack::new();
    view_stack.set_vexpand(true);
    view_stack.set_hexpand(true);
    view_stack.add_named(&plot_area, Some("plot"));
    view_stack.add_named(&scroll, Some("console"));
    view_stack.set_visible_child_name("plot");
    vbox.append(&view_stack);

    // Toggle button to switch views
    {
        let view_stack = view_stack.clone();
        toggle_view_btn.connect_clicked(move |btn| {
            let current = view_stack.visible_child_name();
            if current.as_ref().map(|s| s.as_str()) == Some("plot") {
                view_stack.set_visible_child_name("console");
                btn.set_label("Show Plot");
            } else {
                view_stack.set_visible_child_name("plot");
                btn.set_label("Show Console");
            }
        });
    }

    dialog.set_child(Some(&vbox));

    // Close button
    {
        let dialog = dialog.clone();
        close_btn.connect_clicked(move |_| {
            dialog.close();
        });
    }

    // Prepare Dataset button
    {
        let data_dir = data_dir.to_path_buf();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let annotator_state = Rc::clone(&annotator_state);
        let update_ui = update_ui.clone();
        let dialog_for_prepare = dialog.clone();
        prepare_btn.connect_clicked(move |btn| {
            btn.set_sensitive(false);
            {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Preparing dataset...\n");
            }

            // Create progress popup
            let progress_popup = gtk4::Window::builder()
                .title("Preparing Dataset")
                .default_width(400)
                .default_height(100)
                .transient_for(&dialog_for_prepare)
                .modal(true)
                .resizable(false)
                .deletable(false)
                .build();
            let popup_vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
            popup_vbox.set_margin_start(16);
            popup_vbox.set_margin_end(16);
            popup_vbox.set_margin_top(16);
            popup_vbox.set_margin_bottom(16);
            let progress_bar = gtk4::ProgressBar::new();
            progress_bar.set_show_text(true);
            let progress_label = gtk4::Label::new(Some("Starting..."));
            progress_label.set_halign(gtk4::Align::Start);
            progress_label.set_ellipsize(gtk4::pango::EllipsizeMode::Middle);
            popup_vbox.append(&progress_bar);
            popup_vbox.append(&progress_label);
            progress_popup.set_child(Some(&popup_vbox));
            progress_popup.present();

            let data_dir = data_dir.clone();
            let (tx, rx) = async_channel::bounded::<String>(64);
            let (ptx, prx) = async_channel::bounded::<String>(64);

            std::thread::spawn(move || {
                let log = |msg: &str| {
                    let _ = tx.send_blocking(msg.to_string());
                };
                let progress = |current: u32, total: u32, action: &str| {
                    let _ = ptx.send_blocking(format!("{}/{}/{}", current, total, action));
                };
                match prepare_dataset(&data_dir, 0.15, &log, &progress) {
                    Ok(()) => {
                        let _ = tx.send_blocking("Dataset preparation complete!".to_string());
                        let _ = tx.send_blocking("__DONE_OK__".to_string());
                    }
                    Err(e) => {
                        let _ = tx.send_blocking(format!("Error: {}", e));
                        let _ = tx.send_blocking("__DONE_ERR__".to_string());
                    }
                }
            });

            // Poll with refresh on completion (images moved during split)
            let buffer = buffer.clone();
            let text_view = text_view.clone();
            let btn = btn.clone();
            let annotator_state = Rc::clone(&annotator_state);
            let update_ui = update_ui.clone();
            glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
                // Update progress popup
                while let Ok(pmsg) = prx.try_recv() {
                    let parts: Vec<&str> = pmsg.splitn(3, '/').collect();
                    if parts.len() == 3 {
                        if let (Ok(current), Ok(total)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) {
                            if total > 0 {
                                progress_bar.set_fraction(current as f64 / total as f64);
                                progress_bar.set_text(Some(&format!("{}/{}", current, total)));
                            }
                            progress_label.set_text(parts[2]);
                        }
                    }
                }

                while let Ok(msg) = rx.try_recv() {
                    if msg.starts_with("__DONE_") {
                        btn.set_sensitive(true);
                        progress_popup.close();
                        // Refresh annotator image list since files were moved
                        annotator_state.borrow_mut().refresh_images();
                        update_ui();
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
        });
    }

    // Train Model button
    {
        let data_dir = data_dir.to_path_buf();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let dialog_ref = dialog.clone();
        let plot_metrics_for_train = Rc::clone(&plot_metrics);
        let plot_area_for_train = plot_area.clone();
        train_btn.connect_clicked(move |btn| {
            let yaml_path = data_dir.join("dataset.yaml");
            if !yaml_path.exists() {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Error: dataset.yaml not found. Run 'Prepare Dataset' first.\n");
                return;
            }

            // Gather dataset stats for confirmation dialog
            let labels_dir = data_dir.join("labels");
            let class_names = ["bite", "skillbar", "progressbar"];
            let mut stats_lines = Vec::new();

            for subset in &["train", "val"] {
                let sub_dir = labels_dir.join(subset);
                let mut total = 0u32;
                let mut negative = 0u32;
                let mut class_counts = std::collections::HashMap::<u32, u32>::new();

                if let Ok(entries) = std::fs::read_dir(&sub_dir) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.extension().map_or(false, |ext| ext == "txt") {
                            total += 1;
                            if let Ok(content) = std::fs::read_to_string(&p) {
                                let content = content.trim();
                                if content.is_empty() {
                                    negative += 1;
                                } else {
                                    for line in content.lines() {
                                        if let Some(cls_str) = line.split_whitespace().next() {
                                            if let Ok(cls) = cls_str.parse::<u32>() {
                                                *class_counts.entry(cls).or_insert(0) += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut dist_parts = Vec::new();
                let mut sorted_classes: Vec<_> = class_counts.iter().collect();
                sorted_classes.sort_by_key(|(k, _)| *k);
                for (cls, count) in sorted_classes {
                    let name = class_names.get(*cls as usize).unwrap_or(&"unknown");
                    dist_parts.push(format!("{}: {}", name, count));
                }
                if negative > 0 {
                    dist_parts.push(format!("negative: {}", negative));
                }

                stats_lines.push(format!(
                    "  {}: {} images ({})",
                    subset,
                    total,
                    if dist_parts.is_empty() { "empty".to_string() } else { dist_parts.join(", ") }
                ));
            }

            // Count non-CCW quads across the dataset
            let ccw_total = {
                let images_dir = data_dir.join("images");
                let mut all_images: Vec<PathBuf> = Vec::new();
                for sub in &["train", "val"] {
                    let sub_dir = images_dir.join(sub);
                    if let Ok(entries) = std::fs::read_dir(&sub_dir) {
                        for entry in entries.flatten() {
                            let p = entry.path();
                            if let Some(ext) = p.extension() {
                                let ext = ext.to_string_lossy().to_lowercase();
                                if ext == "png" || ext == "jpg" || ext == "jpeg" {
                                    all_images.push(p);
                                }
                            }
                        }
                    }
                }
                count_non_ccw_annotations(&data_dir, &all_images)
            };

            let ccw_warning = if ccw_total > 0 {
                format!("\n\n\u{26A0} WARNING: {} annotation{} with non-CCW vertices!\nThis may hurt pose training accuracy.",
                    ccw_total, if ccw_total == 1 { "" } else { "s" })
            } else {
                String::new()
            };

            let stats_text = format!(
                "Start training with this dataset?\n\n{}{}\n\nThis may take a while.",
                stats_lines.join("\n"),
                ccw_warning,
            );

            // Query available GPUs via the training script
            let gpu_info: Vec<(i32, String, f64)> = {
                let python = find_python();
                std::process::Command::new(&python)
                    .args(["scripts/train_yolo.py", "--list-gpus"])
                    .output()
                    .ok()
                    .and_then(|out| {
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        serde_json::from_str::<Vec<serde_json::Value>>(stdout.trim()).ok()
                    })
                    .map(|arr| {
                        arr.iter().filter_map(|v| {
                            Some((
                                v.get("id")?.as_i64()? as i32,
                                v.get("name")?.as_str()?.to_string(),
                                v.get("vram_gb")?.as_f64()?,
                            ))
                        }).collect()
                    })
                    .unwrap_or_default()
            };

            // Build a custom confirmation dialog with imgsz spinner + GPU toggles
            let confirm = gtk4::Window::builder()
                .title("Confirm Training")
                .transient_for(&dialog_ref)
                .modal(true)
                .default_width(420)
                .resizable(false)
                .build();

            let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 12);
            vbox.set_margin_top(16);
            vbox.set_margin_bottom(16);
            vbox.set_margin_start(16);
            vbox.set_margin_end(16);

            let label = gtk4::Label::new(Some(&stats_text));
            label.set_wrap(true);
            label.set_xalign(0.0);
            vbox.append(&label);

            // Image size selector
            let imgsz_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            imgsz_box.set_margin_top(8);
            let imgsz_label = gtk4::Label::new(Some("Model input size:"));
            let imgsz_spin = gtk4::SpinButton::with_range(320.0, 1280.0, 32.0);
            imgsz_spin.set_value(annotator_state.borrow().annotator_config.detector_imgsz as f64);
            imgsz_spin.set_digits(0);
            let imgsz_hint = gtk4::Label::new(Some("px (square)"));
            imgsz_box.append(&imgsz_label);
            imgsz_box.append(&imgsz_spin);
            imgsz_box.append(&imgsz_hint);
            vbox.append(&imgsz_box);

            // Max epochs selector
            let epochs_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            epochs_box.set_margin_top(4);
            let epochs_label = gtk4::Label::new(Some("Max epochs:"));
            let epochs_spin = gtk4::SpinButton::with_range(50.0, 10000.0, 50.0);
            epochs_spin.set_value(annotator_state.borrow().annotator_config.detector_epochs as f64);
            epochs_spin.set_digits(0);
            epochs_box.append(&epochs_label);
            epochs_box.append(&epochs_spin);
            vbox.append(&epochs_box);

            // Patience selector
            let patience_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            patience_box.set_margin_top(4);
            let patience_label = gtk4::Label::new(Some("Early stop patience:"));
            let patience_spin = gtk4::SpinButton::with_range(10.0, 500.0, 10.0);
            patience_spin.set_value(annotator_state.borrow().annotator_config.detector_patience as f64);
            patience_spin.set_digits(0);
            let patience_hint = gtk4::Label::new(Some("epochs without improvement"));
            patience_hint.add_css_class("dim-label");
            patience_box.append(&patience_label);
            patience_box.append(&patience_spin);
            patience_box.append(&patience_hint);
            vbox.append(&patience_box);

            // GPU selection checkboxes
            let gpu_checks: Vec<(i32, gtk4::CheckButton)> = if gpu_info.is_empty() {
                let no_gpu = gtk4::Label::new(Some("No CUDA GPUs detected (will use CPU)"));
                no_gpu.set_xalign(0.0);
                no_gpu.set_margin_top(4);
                vbox.append(&no_gpu);
                Vec::new()
            } else {
                let gpu_label = gtk4::Label::new(Some("GPUs:"));
                gpu_label.set_xalign(0.0);
                gpu_label.set_margin_top(4);
                vbox.append(&gpu_label);
                gpu_info.iter().map(|(id, name, vram)| {
                    let check = gtk4::CheckButton::with_label(
                        &format!("GPU {}: {} ({:.1} GB)", id, name, vram)
                    );
                    check.set_active(true);
                    vbox.append(&check);
                    (*id, check)
                }).collect()
            };

            // Buttons
            let btn_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            btn_box.set_halign(gtk4::Align::End);
            btn_box.set_margin_top(8);
            let cancel_btn = gtk4::Button::with_label("Cancel");
            let start_btn = gtk4::Button::with_label("Start Training");
            btn_box.append(&cancel_btn);
            btn_box.append(&start_btn);
            vbox.append(&btn_box);

            confirm.set_child(Some(&vbox));

            // Cancel button
            {
                let confirm_ref = confirm.clone();
                cancel_btn.connect_clicked(move |_| confirm_ref.close());
            }

            // Start Training button
            let btn = btn.clone();
            let buffer = buffer.clone();
            let text_view = text_view.clone();
            let data_dir = data_dir.clone();
            let confirm_ref = confirm.clone();
            let dialog_for_result = dialog_ref.clone();
            let plot_metrics_for_start = Rc::clone(&plot_metrics_for_train);
            let plot_area_for_start = plot_area_for_train.clone();
            let annotator_state_for_start = Rc::clone(&annotator_state);
            start_btn.connect_clicked(move |_| {
                let imgsz = imgsz_spin.value() as u32;
                let epochs = epochs_spin.value() as u32;
                let patience = patience_spin.value() as u32;

                // Save training params to config
                {
                    let mut st = annotator_state_for_start.borrow_mut();
                    st.annotator_config.detector_imgsz = imgsz;
                    st.annotator_config.detector_epochs = epochs;
                    st.annotator_config.detector_patience = patience;
                    st.save_annotator_config();
                }

                // Build device string from selected GPUs
                let device_str = if gpu_checks.is_empty() {
                    "cpu".to_string()
                } else {
                    let selected: Vec<String> = gpu_checks.iter()
                        .filter(|(_, check)| check.is_active())
                        .map(|(id, _)| id.to_string())
                        .collect();
                    if selected.is_empty() { "cpu".to_string() } else { selected.join(",") }
                };

                confirm_ref.close();

                let yaml_path = data_dir.join("dataset.yaml");
                btn.set_sensitive(false);
                {
                    let mut end = buffer.end_iter();
                    buffer.insert(&mut end, &format!("> Starting training (imgsz={}, epochs={}, patience={}, device={})...\n", imgsz, epochs, patience, device_str));
                }

                let (tx, rx) = async_channel::bounded::<String>(256);

                std::thread::spawn(move || {
                    use std::io::BufRead;
                    let python = find_python();
                    let child = std::process::Command::new(&python)
                        .args(["scripts/train_yolo.py", "--data"])
                        .arg(&yaml_path)
                        .args(["--imgsz", &imgsz.to_string()])
                        .args(["--epochs", &epochs.to_string()])
                        .args(["--patience", &patience.to_string()])
                        .args(["--device", &device_str])
                        .stdout(std::process::Stdio::piped())
                        .stderr(std::process::Stdio::piped())
                        .spawn();

                    match child {
                        Ok(mut child) => {
                            if let Some(stdout) = child.stdout.take() {
                                let tx2 = tx.clone();
                                std::thread::spawn(move || {
                                    let reader = std::io::BufReader::new(stdout);
                                    for line in reader.lines().flatten() {
                                        let _ = tx2.send_blocking(line);
                                    }
                                });
                            }
                            if let Some(stderr) = child.stderr.take() {
                                let tx2 = tx.clone();
                                std::thread::spawn(move || {
                                    let reader = std::io::BufReader::new(stderr);
                                    for line in reader.lines().flatten() {
                                        let _ = tx2.send_blocking(line);
                                    }
                                });
                            }
                            match child.wait() {
                                Ok(status) => {
                                    let _ = tx.send_blocking(format!("Training process exited: {}", status));
                                }
                                Err(e) => {
                                    let _ = tx.send_blocking(format!("Error waiting for process: {}", e));
                                }
                            }
                            let _ = tx.send_blocking("__DONE_OK__".to_string());
                        }
                        Err(e) => {
                            let _ = tx.send_blocking(format!("Failed to start training: {}", e));
                            let _ = tx.send_blocking("__DONE_ERR__".to_string());
                        }
                    }
                });

                // Start CSV metrics polling timer for the training plot
                let csv_stop_flag = Rc::new(RefCell::new(false));
                {
                    let metrics_rc = Rc::clone(&plot_metrics_for_start);
                    let plot_area = plot_area_for_start.clone();
                    let stop_flag = Rc::clone(&csv_stop_flag);
                    glib::timeout_add_local(std::time::Duration::from_secs(2), move || {
                        if *stop_flag.borrow() {
                            return glib::ControlFlow::Break;
                        }
                        if let Some(csv_path) = find_latest_results_csv() {
                            if let Some(parsed) = parse_results_csv(&csv_path) {
                                *metrics_rc.borrow_mut() = parsed;
                                plot_area.queue_draw();
                            }
                        }
                        glib::ControlFlow::Continue
                    });
                }

                // Custom poll loop that also captures __TRAINING_RESULT__ for completion popup
                let dialog_for_popup = dialog_for_result.clone();
                poll_training_channel(rx, buffer.clone(), text_view.clone(), btn.clone(), dialog_for_popup, csv_stop_flag);
            });

            confirm.show();
        });
    }

    // Archive Dataset button
    {
        let data_dir = data_dir.to_path_buf();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        archive_btn.connect_clicked(move |btn| {
            btn.set_sensitive(false);
            {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Archiving dataset...\n");
            }

            let data_dir = data_dir.clone();
            let (tx, rx) = async_channel::bounded::<String>(64);

            std::thread::spawn(move || {
                let timestamp = chrono::Local::now().format("%Y-%m-%d_%H%M%S").to_string();
                let archive_dir = PathBuf::from("archives").join(&timestamp);
                let _ = tx.send_blocking(format!("Copying to {}/", archive_dir.display()));

                match copy_dir_recursive(&data_dir, &archive_dir) {
                    Ok(count) => {
                        let _ = tx.send_blocking(format!("Archived {} files to {}/", count, archive_dir.display()));
                        let _ = tx.send_blocking("__DONE_OK__".to_string());
                    }
                    Err(e) => {
                        let _ = tx.send_blocking(format!("Error: {}", e));
                        let _ = tx.send_blocking("__DONE_ERR__".to_string());
                    }
                }
            });

            poll_console_channel(rx, buffer.clone(), text_view.clone(), btn.clone());
        });
    }

    // Import Archive button
    {
        let data_dir = data_dir.to_path_buf();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let dialog_ref = dialog.clone();
        import_btn.connect_clicked(move |btn| {
            // Use a simple approach: list archives/ subdirs and let user pick
            let archives_dir = PathBuf::from("archives");
            if !archives_dir.exists() {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> No archives/ directory found.\n");
                return;
            }

            // Find available archives
            let mut archives: Vec<PathBuf> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&archives_dir) {
                for entry in entries.flatten() {
                    if entry.path().is_dir() {
                        archives.push(entry.path());
                    }
                }
            }
            archives.sort();
            archives.reverse(); // newest first

            if archives.is_empty() {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> No archives found.\n");
                return;
            }

            // Use GTK FileChooserDialog for folder selection
            #[allow(deprecated)]
            let chooser = gtk4::FileChooserDialog::new(
                Some("Select Archive to Import"),
                Some(&dialog_ref),
                gtk4::FileChooserAction::SelectFolder,
                &[
                    ("Cancel", gtk4::ResponseType::Cancel),
                    ("Import", gtk4::ResponseType::Accept),
                ],
            );
            #[allow(deprecated)]
            let _ = chooser.set_current_folder(Some(&gtk4::gio::File::for_path(&archives_dir)));

            let btn = btn.clone();
            let data_dir = data_dir.clone();
            let buffer = buffer.clone();
            let text_view = text_view.clone();
            chooser.connect_response(move |chooser, response| {
                if response == gtk4::ResponseType::Accept {
                    #[allow(deprecated)]
                    if let Some(folder) = chooser.file() {
                        if let Some(src_path) = folder.path() {
                            btn.set_sensitive(false);
                            {
                                let mut end = buffer.end_iter();
                                buffer.insert(&mut end, &format!("> Importing from {}/\n", src_path.display()));
                            }

                            let data_dir = data_dir.clone();
                            let (tx, rx) = async_channel::bounded::<String>(64);

                            std::thread::spawn(move || {
                                match copy_dir_recursive(&src_path, &data_dir) {
                                    Ok(count) => {
                                        let _ = tx.send_blocking(format!("Imported {} files", count));
                                        let _ = tx.send_blocking("__DONE_OK__".to_string());
                                    }
                                    Err(e) => {
                                        let _ = tx.send_blocking(format!("Error: {}", e));
                                        let _ = tx.send_blocking("__DONE_ERR__".to_string());
                                    }
                                }
                            });

                            poll_console_channel(rx, buffer.clone(), text_view.clone(), btn.clone());
                        }
                    }
                }
                chooser.close();
            });

            chooser.present();
        });
    }

    dialog.present();
}

// ---------------------------------------------------------------------------
// Collection Dialog
// ---------------------------------------------------------------------------

/// Open the training data collection dialog.
///
/// Provides Start/Stop control over the PipeWire capture + evdev mouse
/// listener pipeline. Mouse button 4 (side) captures a "bite" snapshot,
/// mouse button 5 (extra) captures a "skillbar" sequence (6 frames / 10s).
pub(super) fn open_collect_dialog(
    parent: &gtk4::ApplicationWindow,
    data_dir: &Path,
    annotator_state: Rc<RefCell<AnnotatorState>>,
    update_ui: impl Fn() + Clone + 'static,
) {
    let dialog = gtk4::Window::builder()
        .title("Training Data Collection")
        .default_width(600)
        .default_height(450)
        .transient_for(parent)
        .modal(false)
        .build();

    let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
    vbox.set_margin_start(8);
    vbox.set_margin_end(8);
    vbox.set_margin_top(8);
    vbox.set_margin_bottom(8);

    // Info labels
    let output_dir = data_dir.join("images");
    let info_label = gtk4::Label::new(Some(&format!(
        "Output: {}\nMouse4 (side) = bite snapshot  |  Mouse5 (extra) = skillbar sequence (6 frames / 10s)",
        output_dir.display()
    )));
    info_label.set_halign(gtk4::Align::Start);
    info_label.set_wrap(true);
    vbox.append(&info_label);

    // Button row
    let btn_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    let start_btn = gtk4::ToggleButton::with_label("Start Collection");
    let close_btn = gtk4::Button::with_label("Close");
    let counter_label = gtk4::Label::new(Some("Bite: 0  Skillbar: 0"));
    counter_label.set_hexpand(true);
    counter_label.set_halign(gtk4::Align::End);
    btn_row.append(&start_btn);
    btn_row.append(&close_btn);
    btn_row.append(&counter_label);
    vbox.append(&btn_row);

    // Console output
    let console_label = gtk4::Label::new(Some("Console:"));
    console_label.set_halign(gtk4::Align::Start);
    vbox.append(&console_label);

    let text_view = gtk4::TextView::new();
    text_view.set_editable(false);
    text_view.set_monospace(true);
    text_view.set_wrap_mode(gtk4::WrapMode::None);
    let buffer = text_view.buffer();

    let scroll = gtk4::ScrolledWindow::new();
    scroll.set_child(Some(&text_view));
    scroll.set_vexpand(true);
    scroll.set_hexpand(true);
    scroll.set_min_content_height(250);
    vbox.append(&scroll);

    dialog.set_child(Some(&vbox));

    // Close button — stop collection and refresh the annotator image list
    {
        let dialog = dialog.clone();
        let start_btn = start_btn.clone();
        let annotator_state = Rc::clone(&annotator_state);
        let update_ui = update_ui.clone();
        close_btn.connect_clicked(move |_| {
            // Stop collection if running before closing
            if start_btn.is_active() {
                start_btn.set_active(false);
            }
            // Refresh the annotator's image list to pick up newly collected images
            annotator_state.borrow_mut().refresh_images();
            update_ui();
            dialog.close();
        });
    }

    // Shared shutdown flag for the collection thread
    let shutdown_flag: Rc<RefCell<Option<Arc<Mutex<bool>>>>> = Rc::new(RefCell::new(None));

    // Start/Stop toggle
    {
        let output_dir = output_dir.clone();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let counter_label = counter_label.clone();
        let shutdown_flag = Rc::clone(&shutdown_flag);

        start_btn.connect_toggled(move |btn| {
            if btn.is_active() {
                btn.set_label("Stop Collection");

                // Create output dir
                let _ = std::fs::create_dir_all(&output_dir);

                let flag = Arc::new(Mutex::new(false));
                *shutdown_flag.borrow_mut() = Some(flag.clone());

                let (tx, rx) = async_channel::bounded::<String>(256);
                let output_dir = output_dir.clone();

                // Spawn the collection pipeline in a background thread with its own Tokio runtime
                std::thread::Builder::new()
                    .name("collect-bg".into())
                    .spawn(move || {
                        let rt = match tokio::runtime::Runtime::new() {
                            Ok(rt) => rt,
                            Err(e) => {
                                let _ = tx.send_blocking(format!("Failed to create runtime: {}", e));
                                let _ = tx.send_blocking("__DONE__".to_string());
                                return;
                            }
                        };
                        rt.block_on(async {
                            if let Err(e) = run_collect_gui(output_dir, flag, tx.clone()).await {
                                let _ = tx.send_blocking(format!("Collection error: {}", e));
                            }
                            let _ = tx.send_blocking("__DONE__".to_string());
                        });
                    })
                    .ok();

                // Poll for messages
                let buffer = buffer.clone();
                let text_view = text_view.clone();
                let counter_label = counter_label.clone();
                let mut bite_count = 0u32;
                let mut skill_count = 0u32;
                glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
                    while let Ok(msg) = rx.try_recv() {
                        if msg == "__DONE__" {
                            return glib::ControlFlow::Break;
                        }
                        // Track counters from specific messages
                        if msg.starts_with("__BITE__") {
                            bite_count += 1;
                            counter_label.set_text(&format!("Bite: {}  Skillbar: {}", bite_count, skill_count));
                            continue;
                        }
                        if msg.starts_with("__SKILL__") {
                            skill_count += 1;
                            counter_label.set_text(&format!("Bite: {}  Skillbar: {}", bite_count, skill_count));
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
            } else {
                btn.set_label("Start Collection");
                // Signal shutdown
                if let Some(flag) = shutdown_flag.borrow().as_ref() {
                    *flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
                }
            }
        });
    }

    dialog.present();
}

/// Auto-detect an evdev mouse device with BTN_EXTRA capability.
pub(super) fn find_mouse_device() -> anyhow::Result<PathBuf> {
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
                    return Ok(path);
                }
            }
        }
    }
    anyhow::bail!(
        "No mouse with BTN_EXTRA found. Ensure user is in 'input' group."
    )
}

/// Run the collection pipeline inside a Tokio runtime, sending log messages
/// back to the GUI via the provided channel.
pub(super) async fn run_collect_gui(
    output_dir: PathBuf,
    shutdown_flag: Arc<Mutex<bool>>,
    tx: async_channel::Sender<String>,
) -> anyhow::Result<()> {
    use std::time::Instant;

    let _ = tx.send("Starting capture pipeline...".to_string()).await;

    let config = crate::config::Config::load(PathBuf::from("config.toml")).unwrap_or_default();

    // Find mouse device
    let device_path = match find_mouse_device() {
        Ok(p) => {
            let _ = tx.send(format!("Mouse device: {}", p.display())).await;
            p
        }
        Err(e) => {
            let _ = tx.send(format!("Error: {}", e)).await;
            return Err(e);
        }
    };

    // Shared latest frame
    let latest_frame: Arc<Mutex<Option<image::RgbImage>>> = Arc::new(Mutex::new(None));

    // Channel for mouse triggers
    let (trigger_tx, mut trigger_rx) = tokio::sync::mpsc::channel::<u8>(16); // 0=bite, 1=skillbar

    // --- Capture task ---
    let frame_ref = latest_frame.clone();
    let config_capture = config.capture.clone();
    let flag1 = shutdown_flag.clone();
    let capture_handle = tokio::spawn(async move {
        let mut source = match crate::capture::create_capture(&config_capture).await {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("Failed to create capture: {:#}", e);
                return;
            }
        };
        loop {
            if *flag1.lock().unwrap_or_else(|e| e.into_inner()) {
                break;
            }
            let frame_ref2 = frame_ref.clone();
            match tokio::task::spawn_blocking(move || {
                let result = source.next_frame();
                match result {
                    Ok(frame) => {
                        *frame_ref2.lock().unwrap_or_else(|e| e.into_inner()) = Some(frame);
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

    let _ = tx.send("Capture started. Listening for mouse triggers...".to_string()).await;
    let _ = tx.send("Mouse4 (side) = bite  |  Mouse5 (extra) = skillbar".to_string()).await;

    // --- evdev listener task ---
    let flag2 = shutdown_flag.clone();
    let evdev_handle = tokio::task::spawn_blocking(move || {
        use evdev::{InputEventKind, Key};

        let mut device = match evdev::Device::open(&device_path) {
            Ok(d) => d,
            Err(e) => {
                tracing::error!("Failed to open evdev device: {:#}", e);
                return;
            }
        };

        loop {
            if *flag2.lock().unwrap_or_else(|e| e.into_inner()) {
                break;
            }
            match device.fetch_events() {
                Ok(events) => {
                    for ev in events {
                        if let InputEventKind::Key(key) = ev.kind() {
                            if ev.value() != 1 {
                                continue;
                            }
                            match key {
                                Key::BTN_SIDE | Key::BTN_FORWARD => {
                                    let _ = trigger_tx.blocking_send(0u8);
                                }
                                Key::BTN_EXTRA | Key::BTN_BACK => {
                                    let _ = trigger_tx.blocking_send(1u8);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Err(e) => {
                    if *flag2.lock().unwrap_or_else(|e| e.into_inner()) {
                        break;
                    }
                    tracing::warn!("evdev error: {:#}", e);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
    });

    // --- Main loop: handle triggers ---
    // Scan existing files to continue numbering from where we left off.
    // Filenames are like: bite_001_f001.png, skillbar_003_f002.png
    // We also check train/ and val/ subdirs since images may have been split.
    let mut bite_seq = 0u32;
    let mut skill_seq = 0u32;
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
                    // Parse "category_NNN_fNNN.png"
                    if let Some(stem) = name.strip_suffix(".png")
                        .or_else(|| name.strip_suffix(".jpg"))
                        .or_else(|| name.strip_suffix(".jpeg"))
                    {
                        let parts: Vec<&str> = stem.split('_').collect();
                        if parts.len() >= 2 {
                            if let Ok(n) = parts[1].parse::<u32>() {
                                match parts[0] {
                                    "bite" => bite_seq = bite_seq.max(n),
                                    "skillbar" => skill_seq = skill_seq.max(n),
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        if bite_seq > 0 || skill_seq > 0 {
            let _ = tx.send(format!(
                "Resuming from: bite #{}, skillbar #{}", bite_seq, skill_seq
            )).await;
        }
    }

    loop {
        if *shutdown_flag.lock().unwrap_or_else(|e| e.into_inner()) {
            break;
        }

        tokio::select! {
            Some(trigger_class) = trigger_rx.recv() => {
                let (category, seq) = if trigger_class == 0 {
                    bite_seq += 1;
                    ("bite", bite_seq)
                } else {
                    skill_seq += 1;
                    ("skillbar", skill_seq)
                };

                let total_frames: u32 = if trigger_class == 0 { 1 } else { 6 };
                let capture_duration = if trigger_class == 0 {
                    std::time::Duration::ZERO
                } else {
                    std::time::Duration::from_secs(10)
                };
                let frame_interval = if total_frames > 1 {
                    capture_duration / (total_frames - 1)
                } else {
                    std::time::Duration::ZERO
                };

                let _ = tx.send(format!("Triggered: {} #{}", category, seq)).await;

                let start = Instant::now();
                let mut frame_num = 0u32;

                while frame_num < total_frames {
                    if *shutdown_flag.lock().unwrap_or_else(|e| e.into_inner()) { break; }

                    let frame = latest_frame.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    if let Some(frame) = frame {
                        frame_num += 1;
                        let stem = format!("{}_{:03}_f{:03}", category, seq, frame_num);
                        let filename = format!("{}.png", stem);
                        let path = output_dir.join(&filename);
                        if let Err(e) = frame.save(&path) {
                            let _ = tx.send(format!("Failed to save {}: {}", filename, e)).await;
                        }
                    } else {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        continue;
                    }

                    if frame_num < total_frames {
                        let target_time = frame_interval * frame_num;
                        let elapsed = start.elapsed();
                        if elapsed < target_time {
                            tokio::time::sleep(target_time - elapsed).await;
                        }
                    }
                }

                let _ = tx.send(format!(
                    "Captured {} frames for {} #{}", frame_num, category, seq
                )).await;

                // Send counter update signals
                if trigger_class == 0 {
                    let _ = tx.send("__BITE__".to_string()).await;
                } else {
                    let _ = tx.send("__SKILL__".to_string()).await;
                }
            }
            _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {
                // Periodic check for shutdown
                if *shutdown_flag.lock().unwrap_or_else(|e| e.into_inner()) {
                    break;
                }
            }
        }
    }

    let _ = tx.send("Collection stopped.".to_string()).await;
    capture_handle.abort();
    evdev_handle.abort();

    Ok(())
}
