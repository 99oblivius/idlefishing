//! Agent/simulation training dialogs and plot functions.

use gtk4::glib;
use gtk4::prelude::*;
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use super::charts::*;
use super::dialogs::*;
use super::state::AnnotatorState;

use crate::brain::Brain as _;
use crate::config::BrainActive;

/// Draw the profiler training plot: 1x2 grid with Loss (MSE) and Per-Scalar MAE.
pub(super) fn draw_profiler_training_plot(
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
    let cw = (width - gap) / 2.0;
    let ch = height;

    // Left: Loss (MSE) — log scale
    draw_chart(cr, 0.0, 0.0, cw, ch, "Loss (MSE)", metrics,
        &["train_loss", "val_loss"],
        ChartScale::Log, false);

    // Right: Per-Scalar MAE — linear scale
    draw_chart(cr, cw + gap, 0.0, cw, ch, "Per-Scalar MAE", metrics,
        &["mae_bar_top", "mae_bar_bottom", "mae_fish"],
        ChartScale::Linear, false);
}

/// Open the profiler CNN training dialog as a secondary window.
pub(super) fn open_profiler_training_dialog(
    parent: &gtk4::ApplicationWindow,
    profiler_data_dir: &Path,
    annotator_state: Rc<RefCell<AnnotatorState>>,
) {
    let dialog = gtk4::Window::builder()
        .title("Bar CNN Training")
        .default_width(800)
        .default_height(500)
        .transient_for(parent)
        .modal(false)
        .build();

    let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
    vbox.set_margin_start(8);
    vbox.set_margin_end(8);
    vbox.set_margin_top(8);
    vbox.set_margin_bottom(8);

    // Button row
    let btn_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    let prepare_btn = gtk4::Button::with_label("Prepare Dataset");
    let train_btn = gtk4::Button::with_label("Train Model");
    let toggle_view_btn = gtk4::Button::with_label("Show Console");
    let close_btn = gtk4::Button::with_label("Close");
    btn_row.append(&prepare_btn);
    btn_row.append(&train_btn);
    btn_row.append(&toggle_view_btn);
    btn_row.append(&close_btn);
    vbox.append(&btn_row);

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
            draw_profiler_training_plot(cr, width as f64, height as f64, &m);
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

    // Shared stop flag for training cancellation on window close.
    let training_stop_flag: Rc<RefCell<Option<Arc<AtomicBool>>>> = Rc::new(RefCell::new(None));

    // Close button
    {
        let dialog = dialog.clone();
        let stop = Rc::clone(&training_stop_flag);
        close_btn.connect_clicked(move |_| {
            if let Some(flag) = stop.borrow().as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            dialog.close();
        });
    }

    // Also stop training when the window is destroyed (e.g. WM close button)
    {
        let stop = Rc::clone(&training_stop_flag);
        dialog.connect_destroy(move |_| {
            if let Some(flag) = stop.borrow().as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }

    // Prepare Dataset button
    {
        let profiler_data_dir = profiler_data_dir.to_path_buf();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let annotator_state_for_prepare = Rc::clone(&annotator_state);
        let dialog_for_prepare = dialog.clone();
        prepare_btn.connect_clicked(move |btn| {
            btn.set_sensitive(false);
            {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Preparing profiler dataset...\n");
            }

            let val_ratio = annotator_state_for_prepare.borrow().annotator_config.profiler_val_split;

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

            let data_dir = profiler_data_dir.clone();
            let (tx, rx) = async_channel::bounded::<String>(64);
            let (ptx, prx) = async_channel::bounded::<String>(64);

            std::thread::spawn(move || {
                let log = |msg: &str| {
                    let _ = tx.send_blocking(msg.to_string());
                };
                let progress = |current: u32, total: u32, action: &str| {
                    let _ = ptx.send_blocking(format!("{}/{}/{}", current, total, action));
                };
                match crate::trainer::bar_cnn::prepare_profiler_dataset(&data_dir, val_ratio, &log, &progress) {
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

            // Poll with glib timeout
            let buffer = buffer.clone();
            let text_view = text_view.clone();
            let btn = btn.clone();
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
        let profiler_data_dir = profiler_data_dir.to_path_buf();
        let training_stop_flag = Rc::clone(&training_stop_flag);
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let dialog_ref = dialog.clone();
        let plot_metrics_for_train = Rc::clone(&plot_metrics);
        let plot_area_for_train = plot_area.clone();
        train_btn.connect_clicked(move |btn| {
            let frames_dir = profiler_data_dir.join("frames");
            let labels_dir = profiler_data_dir.join("labels");
            let train_frames = frames_dir.join("train");
            let train_labels = labels_dir.join("train");
            let val_frames = frames_dir.join("val");
            let val_labels = labels_dir.join("val");

            // Check that prepared dirs exist
            if !train_frames.exists() || !val_frames.exists() {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Error: train/val dirs not found. Run 'Prepare Dataset' first.\n");
                return;
            }

            // Count labeled frames from prepared dirs
            let train_count = crate::trainer::bar_cnn::count_labeled_frames(&train_labels);
            let val_count = crate::trainer::bar_cnn::count_labeled_frames(&val_labels);
            if train_count == 0 {
                let mut end = buffer.end_iter();
                buffer.insert(&mut end, "> Error: no fully-labeled frames in labels/train/.\n");
                return;
            }

            // Probe available CUDA devices
            let mut gpu_info: Vec<(usize, String)> = Vec::new();
            for i in 0..8 {
                if candle_core::Device::new_cuda(i).is_ok() {
                    gpu_info.push((i, format!("CUDA:{}", i)));
                }
            }

            // Build confirmation dialog
            let confirm = gtk4::Window::builder()
                .title("Confirm Training")
                .transient_for(&dialog_ref)
                .modal(true)
                .default_width(420)
                .resizable(false)
                .build();

            let cvbox = gtk4::Box::new(gtk4::Orientation::Vertical, 12);
            cvbox.set_margin_top(16);
            cvbox.set_margin_bottom(16);
            cvbox.set_margin_start(16);
            cvbox.set_margin_end(16);

            let stats_text = format!(
                "Start bar CNN training?\n\n  Train: {} labeled frames\n  Val: {} labeled frames\n\nThis trains a small CNN to predict bar_top, bar_bottom, and fish positions.",
                train_count, val_count,
            );
            let label = gtk4::Label::new(Some(&stats_text));
            label.set_wrap(true);
            label.set_xalign(0.0);
            cvbox.append(&label);

            // Load saved training params
            let saved_cfg = annotator_state.borrow().annotator_config.clone();

            // Epochs spinner
            let epochs_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            epochs_box.set_margin_top(8);
            let epochs_label = gtk4::Label::new(Some("Max epochs:"));
            let epochs_spin = gtk4::SpinButton::with_range(50.0, 2000.0, 50.0);
            epochs_spin.set_value(saved_cfg.profiler_epochs as f64);
            epochs_spin.set_digits(0);
            epochs_box.append(&epochs_label);
            epochs_box.append(&epochs_spin);
            cvbox.append(&epochs_box);

            // Learning rate spinner
            let lr_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            lr_box.set_margin_top(4);
            let lr_label = gtk4::Label::new(Some("Learning rate:"));
            let lr_spin = gtk4::SpinButton::with_range(0.0001, 0.01, 0.0001);
            lr_spin.set_value(saved_cfg.profiler_learning_rate);
            lr_spin.set_digits(4);
            lr_box.append(&lr_label);
            lr_box.append(&lr_spin);
            cvbox.append(&lr_box);

            // Batch size spinner
            let bs_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            bs_box.set_margin_top(4);
            let bs_label = gtk4::Label::new(Some("Batch size:"));
            let bs_spin = gtk4::SpinButton::with_range(8.0, 256.0, 8.0);
            bs_spin.set_value(saved_cfg.profiler_batch_size as f64);
            bs_spin.set_digits(0);
            bs_box.append(&bs_label);
            bs_box.append(&bs_spin);
            cvbox.append(&bs_box);

            // Val split spinner (used by Prepare Dataset)
            let val_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            val_box.set_margin_top(4);
            let val_label = gtk4::Label::new(Some("Validation split:"));
            let val_spin = gtk4::SpinButton::with_range(0.05, 0.50, 0.05);
            val_spin.set_value(saved_cfg.profiler_val_split);
            val_spin.set_digits(2);
            val_box.append(&val_label);
            val_box.append(&val_spin);
            cvbox.append(&val_box);

            // Patience spinner (early stopping)
            let pat_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            pat_box.set_margin_top(4);
            let pat_label = gtk4::Label::new(Some("Patience (early stop):"));
            let pat_spin = gtk4::SpinButton::with_range(0.0, 500.0, 5.0);
            pat_spin.set_value(saved_cfg.profiler_patience as f64);
            pat_spin.set_digits(0);
            pat_box.append(&pat_label);
            pat_box.append(&pat_spin);
            cvbox.append(&pat_box);

            // GPU selection
            let gpu_checks: Vec<(usize, gtk4::CheckButton)> = if gpu_info.is_empty() {
                let no_gpu = gtk4::Label::new(Some("No CUDA devices detected (will use CPU)"));
                no_gpu.set_xalign(0.0);
                no_gpu.set_margin_top(4);
                cvbox.append(&no_gpu);
                Vec::new()
            } else {
                let gpu_label = gtk4::Label::new(Some("Device:"));
                gpu_label.set_xalign(0.0);
                gpu_label.set_margin_top(4);
                cvbox.append(&gpu_label);
                // Only single GPU selection for candle (radio-button style)
                let mut checks = Vec::new();
                let mut first_check: Option<gtk4::CheckButton> = None;
                for (id, name) in &gpu_info {
                    let check = gtk4::CheckButton::with_label(name);
                    if let Some(ref first) = first_check {
                        check.set_group(Some(first));
                    } else {
                        check.set_active(true);
                        first_check = Some(check.clone());
                    }
                    cvbox.append(&check);
                    checks.push((*id, check));
                }
                checks
            };

            // Buttons
            let cbtn_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            cbtn_box.set_halign(gtk4::Align::End);
            cbtn_box.set_margin_top(8);
            let cancel_btn = gtk4::Button::with_label("Cancel");
            let start_btn = gtk4::Button::with_label("Start Training");
            cbtn_box.append(&cancel_btn);
            cbtn_box.append(&start_btn);
            cvbox.append(&cbtn_box);

            confirm.set_child(Some(&cvbox));

            // Cancel button
            {
                let confirm_ref = confirm.clone();
                cancel_btn.connect_clicked(move |_| confirm_ref.close());
            }

            // Start Training button
            let btn = btn.clone();
            let buffer = buffer.clone();
            let text_view = text_view.clone();
            let train_frames = train_frames.clone();
            let train_labels = train_labels.clone();
            let val_frames = val_frames.clone();
            let val_labels = val_labels.clone();
            let confirm_ref = confirm.clone();
            let dialog_for_result = dialog_ref.clone();
            let plot_metrics_for_start = Rc::clone(&plot_metrics_for_train);
            let plot_area_for_start = plot_area_for_train.clone();
            let training_stop_flag = Rc::clone(&training_stop_flag);
            let annotator_state_for_start = Rc::clone(&annotator_state);
            start_btn.connect_clicked(move |_| {
                let epochs = epochs_spin.value() as u32;
                let lr = lr_spin.value();
                let batch_size = bs_spin.value() as usize;
                let val_split = val_spin.value();
                let patience = pat_spin.value() as u32;

                // Save training params to config
                {
                    let mut st = annotator_state_for_start.borrow_mut();
                    st.annotator_config.profiler_epochs = epochs;
                    st.annotator_config.profiler_learning_rate = lr;
                    st.annotator_config.profiler_batch_size = batch_size as u32;
                    st.annotator_config.profiler_val_split = val_split;
                    st.annotator_config.profiler_patience = patience;
                    st.save_annotator_config();
                }

                // Determine device
                let cuda_id = gpu_checks.iter()
                    .find(|(_, check)| check.is_active())
                    .map(|(id, _)| *id);

                confirm_ref.close();
                btn.set_sensitive(false);
                {
                    let mut end = buffer.end_iter();
                    buffer.insert(&mut end, &format!(
                        "> Starting bar CNN training (epochs={}, lr={}, batch={}, patience={}, device={})...\n",
                        epochs, lr, batch_size, patience,
                        cuda_id.map_or("cpu".to_string(), |id| format!("cuda:{}", id)),
                    ));
                }

                let (tx, rx) = async_channel::bounded::<crate::trainer::bar_cnn::CnnTrainingMsg>(256);

                // Create stop flag for this training run
                let stop = Arc::new(AtomicBool::new(false));
                *training_stop_flag.borrow_mut() = Some(Arc::clone(&stop));

                let train_frames = train_frames.clone();
                let train_labels = train_labels.clone();
                let val_frames = val_frames.clone();
                let val_labels = val_labels.clone();
                std::thread::spawn(move || {
                    let device = cuda_id
                        .and_then(|id| candle_core::Device::new_cuda(id).ok())
                        .unwrap_or(candle_core::Device::Cpu);

                    let config = crate::trainer::bar_cnn::TrainConfig {
                        epochs,
                        learning_rate: lr,
                        batch_size,
                        patience,
                    };
                    crate::trainer::bar_cnn::train(config, &train_frames, &train_labels, &val_frames, &val_labels, device, &tx, stop);
                });

                // Poll training messages
                let plot_metrics = Rc::clone(&plot_metrics_for_start);
                let plot_area = plot_area_for_start.clone();
                let dialog_for_popup = dialog_for_result.clone();
                let btn_done = btn.clone();
                let buffer_poll = buffer.clone();
                let text_view_poll = text_view.clone();
                glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
                    while let Ok(msg) = rx.try_recv() {
                        match msg {
                            crate::trainer::bar_cnn::CnnTrainingMsg::Log(text) => {
                                insert_ansi(&buffer_poll, &format!("> {}\n", text));
                                let mark = buffer_poll.create_mark(None, &buffer_poll.end_iter(), false);
                                text_view_poll.scroll_mark_onscreen(&mark);
                                buffer_poll.delete_mark(&mark);
                            }
                            crate::trainer::bar_cnn::CnnTrainingMsg::Epoch {
                                epoch, train_loss, val_loss,
                                mae_bar_top, mae_bar_bottom, mae_fish,
                            } => {
                                let mut m = plot_metrics.borrow_mut();
                                m.epochs.push(epoch as f64);
                                m.columns.entry("train_loss".to_string()).or_default().push(train_loss);
                                m.columns.entry("val_loss".to_string()).or_default().push(val_loss);
                                m.columns.entry("mae_bar_top".to_string()).or_default().push(mae_bar_top);
                                m.columns.entry("mae_bar_bottom".to_string()).or_default().push(mae_bar_bottom);
                                m.columns.entry("mae_fish".to_string()).or_default().push(mae_fish);
                                plot_area.queue_draw();
                            }
                            crate::trainer::bar_cnn::CnnTrainingMsg::Complete {
                                success, epochs_completed, best_val_loss,
                                training_time_secs, final_mae, model_path,
                            } => {
                                btn_done.set_sensitive(true);

                                // Build summary
                                let (title, body) = if success {
                                    let mins = (training_time_secs / 60.0).floor() as u32;
                                    let secs = (training_time_secs % 60.0).round() as u32;
                                    let body = format!(
                                        "Epochs: {}\n\
                                         Training time: {}m {}s\n\n\
                                         Best val loss: {:.6}\n\n\
                                         Final MAE:\n  \
                                         bar_top:    {:.4}\n  \
                                         bar_bottom: {:.4}\n  \
                                         fish:       {:.4}\n\n\
                                         Model saved: {}",
                                        epochs_completed, mins, secs,
                                        best_val_loss,
                                        final_mae[0], final_mae[1], final_mae[2],
                                        model_path,
                                    );
                                    ("Training Complete", body)
                                } else {
                                    ("Training Failed", "Training did not complete successfully.".to_string())
                                };

                                // Desktop notification
                                let notif_body = body.replace('\n', " | ");
                                let _ = std::process::Command::new("notify-send")
                                    .args(["--app-name=idlefishing", "--icon=dialog-information", title, &notif_body])
                                    .spawn();

                                // GTK popup
                                #[allow(deprecated)]
                                let popup = gtk4::MessageDialog::new(
                                    Some(&dialog_for_popup),
                                    gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
                                    if success { gtk4::MessageType::Info } else { gtk4::MessageType::Error },
                                    gtk4::ButtonsType::Ok,
                                    &format!("{}\n\n{}", title, body),
                                );
                                #[allow(deprecated)]
                                popup.connect_response(|dlg, _| dlg.close());
                                popup.show();

                                return glib::ControlFlow::Break;
                            }
                        }
                    }
                    glib::ControlFlow::Continue
                });
            });

            confirm.show();
        });
    }

    dialog.present();
}

// ---------------------------------------------------------------------------
// Simulation Pre-Training Dialog
// ---------------------------------------------------------------------------

/// Draw 2x2 chart grid for simulation training metrics.
pub(super) fn draw_simulation_training_plot(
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
        cr.set_source_rgba(0.5, 0.5, 0.55, 1.0);
        cr.set_font_size(16.0);
        let msg = "No training data — click Start Training";
        let (msg_w, msg_h) = cr.text_extents(msg)
            .map(|e| (e.width(), e.height()))
            .unwrap_or((0.0, 0.0));
        cr.move_to((width - msg_w) / 2.0, (height + msg_h) / 2.0);
        let _ = cr.show_text(msg);
        return;
    }

    let gap = 4.0;
    let cw = (width - gap) / 2.0;
    let ch = (height - gap) / 2.0;

    // Top-left: Mean Reward / Episode (raw + rolling avg)
    draw_chart(cr, 0.0, 0.0, cw, ch, "Mean Reward / Episode", metrics,
        &["mean_reward", "reward_avg"], ChartScale::Linear, false);

    // Top-right: Progress Reached (raw + rolling avg)
    draw_chart(cr, cw + gap, 0.0, cw, ch, "Progress Reached", metrics,
        &["progress_reached", "progress_avg"], ChartScale::Linear, false);

    // Bottom-left: PPO Loss
    draw_chart(cr, 0.0, ch + gap, cw, ch, "PPO Loss", metrics,
        &["policy_loss"], ChartScale::Log, false);

    // Bottom-right: Clicks / Episode (raw + rolling avg)
    draw_chart(cr, cw + gap, ch + gap, cw, ch, "Clicks / Episode", metrics,
        &["clicks", "clicks_avg"], ChartScale::Linear, false);
}

/// Draw GA training charts: Best/Mean/Worst fitness + Diversity per generation.
pub(super) fn draw_ga_training_plot(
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
        cr.set_source_rgba(0.5, 0.5, 0.55, 1.0);
        cr.set_font_size(16.0);
        let msg = "No training data — click Start Training";
        let (msg_w, msg_h) = cr.text_extents(msg)
            .map(|e| (e.width(), e.height()))
            .unwrap_or((0.0, 0.0));
        cr.move_to((width - msg_w) / 2.0, (height + msg_h) / 2.0);
        let _ = cr.show_text(msg);
        return;
    }

    let gap = 4.0;
    let cw = (width - gap) / 2.0;
    let ch = (height - gap) / 2.0;

    // Top-left: Best Fitness / Generation (raw + rolling avg)
    // mean_reward = best fitness, reward_avg = rolling avg of best
    draw_chart(cr, 0.0, 0.0, cw, ch, "Best Fitness / Gen", metrics,
        &["mean_reward", "reward_avg"], ChartScale::Linear, false);

    // Top-right: Mean Population Fitness (raw + rolling avg)
    // progress_reached = mean population fitness, progress_avg = rolling avg
    draw_chart(cr, cw + gap, 0.0, cw, ch, "Mean Pop. Fitness", metrics,
        &["progress_reached", "progress_avg"], ChartScale::Linear, false);

    // Bottom-left: Worst Fitness / Generation
    // policy_loss = worst fitness
    draw_chart(cr, 0.0, ch + gap, cw, ch, "Worst Fitness / Gen", metrics,
        &["policy_loss"], ChartScale::Linear, false);

    // Bottom-right: Diversity (fitness std dev)
    // entropy column stores diversity
    draw_chart(cr, cw + gap, ch + gap, cw, ch, "Diversity (std dev)", metrics,
        &["entropy"], ChartScale::Linear, false);
}

/// Draw the simulation preview: a vertical gauge with bar, fish, and progress.
/// State tuple: (bar_pos, fish_pos, bar_top, bar_bottom, progress, pressing, episode, step)
pub(super) fn draw_simulation_preview(
    cr: &cairo::Context,
    width: f64,
    height: f64,
    state: &(f32, f32, f32, f32, f32, bool, u32, u32),
) {
    let (bar_pos, fish_pos, bar_top, bar_bottom, progress, pressing, episode, step) = *state;

    // Dark background
    cr.set_source_rgb(0.059, 0.059, 0.137);
    cr.rectangle(0.0, 0.0, width, height);
    let _ = cr.fill();

    let margin = 40.0;
    let gauge_w = 60.0;
    let gauge_x = (width - gauge_w) / 2.0;
    let gauge_h = height - margin * 2.0;
    let gauge_y = margin;

    // Gauge background
    cr.set_source_rgba(0.15, 0.15, 0.25, 1.0);
    cr.rectangle(gauge_x, gauge_y, gauge_w, gauge_h);
    let _ = cr.fill();

    // Gauge border
    cr.set_source_rgba(0.4, 0.4, 0.5, 0.8);
    cr.set_line_width(1.5);
    cr.rectangle(gauge_x, gauge_y, gauge_w, gauge_h);
    let _ = cr.stroke();

    // Helper: position (0..1) to pixel Y (0=bottom, 1=top of gauge)
    let pos_to_y = |p: f32| -> f64 {
        gauge_y + gauge_h - (p as f64 * gauge_h)
    };

    // Draw bar (catch zone) — green rectangle
    let bar_y_top = pos_to_y(bar_top);
    let bar_y_bottom = pos_to_y(bar_bottom);
    let bar_h = bar_y_bottom - bar_y_top;
    if pressing {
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
    let bar_center_y = pos_to_y(bar_pos);
    cr.set_source_rgba(0.3, 0.8, 0.4, 0.6);
    cr.set_line_width(1.0);
    cr.move_to(gauge_x + 4.0, bar_center_y);
    cr.line_to(gauge_x + gauge_w - 4.0, bar_center_y);
    let _ = cr.stroke();

    // Draw fish (dot) — bright circle
    let fish_y = pos_to_y(fish_pos);
    let fish_inside = fish_pos >= bar_bottom && fish_pos <= bar_top;
    if fish_inside {
        cr.set_source_rgba(0.973, 0.710, 0.0, 1.0); // gold when inside
    } else {
        cr.set_source_rgba(0.914, 0.271, 0.376, 1.0); // red when outside
    }
    cr.arc(gauge_x + gauge_w / 2.0, fish_y, 6.0, 0.0, std::f64::consts::PI * 2.0);
    let _ = cr.fill();
    // Fish outline
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.8);
    cr.set_line_width(1.0);
    cr.arc(gauge_x + gauge_w / 2.0, fish_y, 6.0, 0.0, std::f64::consts::PI * 2.0);
    let _ = cr.stroke();

    // Progress bar on the right side
    let prog_x = gauge_x + gauge_w + 16.0;
    let prog_w = 14.0;
    // Background
    cr.set_source_rgba(0.15, 0.15, 0.25, 1.0);
    cr.rectangle(prog_x, gauge_y, prog_w, gauge_h);
    let _ = cr.fill();
    // Fill
    let prog_fill_h = progress as f64 * gauge_h;
    cr.set_source_rgba(0.325, 0.847, 0.984, 0.8); // cyan
    cr.rectangle(prog_x, gauge_y + gauge_h - prog_fill_h, prog_w, prog_fill_h);
    let _ = cr.fill();
    // Border
    cr.set_source_rgba(0.4, 0.4, 0.5, 0.8);
    cr.set_line_width(1.0);
    cr.rectangle(prog_x, gauge_y, prog_w, gauge_h);
    let _ = cr.stroke();

    // Labels
    cr.set_source_rgba(0.8, 0.8, 0.85, 1.0);
    cr.set_font_size(11.0);

    // "Bar" label left of gauge
    cr.move_to(gauge_x - 30.0, bar_center_y + 4.0);
    let _ = cr.show_text("Bar");

    // "Fish" label left of gauge
    cr.move_to(gauge_x - 30.0, fish_y + 4.0);
    let _ = cr.show_text("Fish");

    // Progress label
    cr.move_to(prog_x - 2.0, gauge_y - 6.0);
    let _ = cr.show_text("Prog");
    cr.move_to(prog_x, gauge_y + gauge_h + 16.0);
    let _ = cr.show_text(&format!("{:.0}%", progress * 100.0));

    // Status text at top
    cr.set_font_size(13.0);
    cr.set_source_rgba(0.7, 0.7, 0.75, 1.0);
    let status = format!("Episode {}  Step {}  {}", episode, step,
        if pressing { "PRESSING" } else { "released" });
    let status_w = cr.text_extents(&status).map(|e| e.width()).unwrap_or(0.0);
    cr.move_to((width - status_w) / 2.0, 24.0);
    let _ = cr.show_text(&status);

    // Scale labels: 0.0 at bottom, 1.0 at top
    cr.set_font_size(9.0);
    cr.set_source_rgba(0.6, 0.6, 0.65, 1.0);
    cr.move_to(gauge_x - 22.0, gauge_y + 4.0);
    let _ = cr.show_text("1.0");
    cr.move_to(gauge_x - 22.0, gauge_y + gauge_h + 4.0);
    let _ = cr.show_text("0.0");
    cr.move_to(gauge_x - 22.0, gauge_y + gauge_h / 2.0 + 4.0);
    let _ = cr.show_text("0.5");
}

/// Open the simulation pre-training dialog as a secondary window.
pub(super) fn open_simulation_dialog(
    parent: &gtk4::ApplicationWindow,
    model_path: String,
    annotator_state: Rc<RefCell<AnnotatorState>>,
) {
    let dialog = gtk4::Window::builder()
        .title("Simulation Pre-Training")
        .default_width(900)
        .default_height(600)
        .transient_for(parent)
        .modal(false)
        .build();

    let hbox = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    hbox.set_margin_start(8);
    hbox.set_margin_end(8);
    hbox.set_margin_top(8);
    hbox.set_margin_bottom(8);

    // --- Left panel: Parameters (scrollable) ---
    let params_scroll = gtk4::ScrolledWindow::new();
    params_scroll.set_policy(gtk4::PolicyType::Never, gtk4::PolicyType::Automatic);
    params_scroll.set_min_content_width(220);
    params_scroll.set_max_content_width(260);
    params_scroll.set_vexpand(true);

    let params_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    params_box.set_margin_start(4);
    params_box.set_margin_end(4);
    params_box.set_margin_top(4);
    params_box.set_margin_bottom(4);

    // Load current config
    let cfg = crate::config::Config::load(std::path::PathBuf::from("config.toml"))
        .unwrap_or_default();
    let sim_cfg = cfg.simulation.clone();
    let neural_cfg = cfg.neural.clone();
    let training_cfg = cfg.training.clone();

    // Helper to create a labeled SpinButton row
    fn add_spin_f32(
        parent: &gtk4::Box,
        label: &str,
        value: f64,
        min: f64,
        max: f64,
        step: f64,
        digits: u32,
    ) -> gtk4::SpinButton {
        let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
        let lbl = gtk4::Label::new(Some(label));
        lbl.set_halign(gtk4::Align::Start);
        lbl.set_hexpand(true);
        lbl.set_width_chars(12);
        let spin = gtk4::SpinButton::with_range(min, max, step);
        spin.set_digits(digits);
        spin.set_value(value);
        spin.set_width_chars(8);
        row.append(&lbl);
        row.append(&spin);
        parent.append(&row);
        spin
    }

    fn add_spin_u32(
        parent: &gtk4::Box,
        label: &str,
        value: u32,
        min: u32,
        max: u32,
        step: u32,
    ) -> gtk4::SpinButton {
        let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
        let lbl = gtk4::Label::new(Some(label));
        lbl.set_halign(gtk4::Align::Start);
        lbl.set_hexpand(true);
        lbl.set_width_chars(12);
        let spin = gtk4::SpinButton::with_range(min as f64, max as f64, step as f64);
        spin.set_digits(0);
        spin.set_value(value as f64);
        spin.set_width_chars(8);
        row.append(&lbl);
        row.append(&spin);
        parent.append(&row);
        spin
    }

    fn add_section(parent: &gtk4::Box, title: &str) {
        let lbl = gtk4::Label::new(None);
        lbl.set_markup(&format!("<b>{}</b>", title));
        lbl.set_halign(gtk4::Align::Start);
        lbl.set_margin_top(8);
        parent.append(&lbl);
        let sep = gtk4::Separator::new(gtk4::Orientation::Horizontal);
        parent.append(&sep);
    }

    // Physics
    add_section(&params_box, "Physics");
    let sp_gravity = add_spin_f32(&params_box, "Gravity", sim_cfg.gravity as f64, 0.0, 5.0, 0.01, 3);
    let sp_thrust = add_spin_f32(&params_box, "Thrust", sim_cfg.thrust as f64, 0.0, 5.0, 0.01, 3);
    let sp_damping = add_spin_f32(&params_box, "Damping", sim_cfg.damping as f64, 0.0, 10.0, 0.1, 2);
    let sp_max_vel = add_spin_f32(&params_box, "Max Velocity", sim_cfg.max_velocity as f64, 0.0, 30.0, 0.5, 2);
    let sp_bounce = add_spin_f32(&params_box, "Bounce", sim_cfg.bounce as f64, 0.0, 1.0, 0.05, 3);

    // Fish
    add_section(&params_box, "Fish");
    let sp_fish_min_trip = add_spin_f32(&params_box, "Min Trip (s)", sim_cfg.fish_min_trip_secs as f64, 0.1, 10.0, 0.1, 2);
    let sp_fish_max_trip = add_spin_f32(&params_box, "Max Trip (s)", sim_cfg.fish_max_trip_secs as f64, 0.1, 10.0, 0.1, 2);
    let sp_fish_min_pause = add_spin_f32(&params_box, "Min Pause (s)", sim_cfg.fish_min_pause_secs as f64, 0.0, 5.0, 0.1, 2);
    let sp_fish_max_pause = add_spin_f32(&params_box, "Max Pause (s)", sim_cfg.fish_max_pause_secs as f64, 0.0, 5.0, 0.1, 2);
    let sp_fish_min_move = add_spin_f32(&params_box, "Min Move", sim_cfg.fish_min_move as f64, 0.0, 1.0, 0.01, 3);
    let sp_fish_max_move = add_spin_f32(&params_box, "Max Move", sim_cfg.fish_max_move as f64, 0.0, 1.0, 0.01, 3);

    // Bar
    add_section(&params_box, "Bar");
    let sp_bar_size = add_spin_f32(&params_box, "Bar Size", sim_cfg.bar_size as f64, 0.05, 1.0, 0.01, 3);

    // Progress
    add_section(&params_box, "Progress");
    let sp_gain = add_spin_f32(&params_box, "Gain", sim_cfg.progress_gain as f64, 0.0, 2.0, 0.01, 3);
    let sp_drain = add_spin_f32(&params_box, "Drain", sim_cfg.progress_drain as f64, 0.0, 2.0, 0.01, 3);
    let sp_catch = add_spin_f32(&params_box, "Catch Thr.", sim_cfg.catch_threshold as f64, 0.0, 1.0, 0.01, 3);

    // Reward shaping
    add_section(&params_box, "Reward");
    let sp_rew_prog_gain = add_spin_f32(&params_box, "Prog Gain", sim_cfg.reward_progress_gain as f64, 0.0, 50.0, 1.0, 2);
    let sp_rew_prog_loss = add_spin_f32(&params_box, "Prog Loss", sim_cfg.reward_progress_loss as f64, 0.0, 50.0, 1.0, 2);
    let sp_rew_catch = add_spin_f32(&params_box, "Catch Bonus", sim_cfg.reward_catch_bonus as f64, 0.0, 20.0, 0.5, 2);
    let sp_rew_fail = add_spin_f32(&params_box, "Fail Penalty", sim_cfg.reward_fail_penalty as f64, -20.0, 0.0, 0.5, 2);

    // Training
    add_section(&params_box, "Training");
    let sp_episodes = add_spin_u32(&params_box, "Episodes", sim_cfg.num_episodes, 1, 100_000, 100);
    let sp_max_steps = add_spin_u32(&params_box, "Max Steps", sim_cfg.max_steps_per_episode, 10, 10_000, 50);
    let sp_target_rew = add_spin_f32(&params_box, "Target Rew", sim_cfg.target_reward as f64, 0.0, 2.0, 0.05, 3);
    let sp_window = add_spin_u32(&params_box, "Window", sim_cfg.target_window, 5, 500, 5);
    let sp_hold_frames = add_spin_u32(&params_box, "Hold Frames", neural_cfg.min_hold_frames, 1, 30, 1);
    let sp_input_lag = add_spin_u32(&params_box, "Input Lag", sim_cfg.input_lag_frames, 0, 10, 1);
    let sp_obs_noise = add_spin_f32(&params_box, "Obs. Noise", sim_cfg.observation_noise as f64, 0.0, 0.1, 0.005, 4);

    // Neural (PPO-only params) — wrapped in a box for conditional visibility
    let neural_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    add_section(&neural_box, "Neural (PPO)");
    let sp_lr = add_spin_f32(&neural_box, "Learn Rate", training_cfg.learning_rate as f64, 0.00001, 0.1, 0.0001, 5);
    let sp_gamma = add_spin_f32(&neural_box, "Gamma", neural_cfg.gamma as f64, 0.0, 1.0, 0.01, 3);
    let sp_entropy = add_spin_f32(&neural_box, "Entropy", neural_cfg.entropy_coeff as f64, 0.0, 1.0, 0.005, 4);
    let sp_switch_pen = add_spin_f32(&neural_box, "Switch Pen.", neural_cfg.action_switch_penalty as f64, 0.0, 1.0, 0.01, 3);
    let sp_dir_pen = add_spin_f32(&neural_box, "Dir. Penalty", neural_cfg.wrong_direction_penalty as f64, 0.0, 1.0, 0.01, 3);
    neural_box.set_visible(false);
    params_box.append(&neural_box);

    // GA params — wrapped in a box for conditional visibility (hidden by default)
    let ga_box = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
    add_section(&ga_box, "GA");
    let sp_ga_pop = add_spin_u32(&ga_box, "Population", sim_cfg.ga_population, 10, 1000, 10);
    let sp_ga_gen = add_spin_u32(&ga_box, "Generations", sim_cfg.ga_generations, 10, 10_000, 50);
    let sp_ga_eval = add_spin_u32(&ga_box, "Eval Episodes", sim_cfg.ga_eval_episodes, 1, 50, 1);
    let sp_ga_elite = add_spin_u32(&ga_box, "Elitism", sim_cfg.ga_elitism, 1, 50, 1);
    let sp_ga_mut_rate = add_spin_f32(&ga_box, "Mut. Rate", sim_cfg.ga_mutation_rate as f64, 0.0, 1.0, 0.01, 3);
    let sp_ga_mut_scale = add_spin_f32(&ga_box, "Mut. Scale", sim_cfg.ga_mutation_scale as f64, 0.01, 2.0, 0.01, 3);
    let sp_ga_cross = add_spin_f32(&ga_box, "Cross. Rate", sim_cfg.ga_crossover_rate as f64, 0.0, 1.0, 0.05, 3);
    let sp_ga_immig = add_spin_f32(&ga_box, "Immigrant %", sim_cfg.ga_immigrant_rate as f64, 0.0, 0.5, 0.01, 3);
    params_box.append(&ga_box);

    // Auto-persist all simulation params to config.toml when any SpinButton changes
    {
        let spins_f32: Vec<(gtk4::SpinButton, Box<dyn Fn(&mut crate::config::Config, f32)>)> = vec![
            (sp_gravity.clone(), Box::new(|c, v| c.simulation.gravity = v)),
            (sp_thrust.clone(), Box::new(|c, v| c.simulation.thrust = v)),
            (sp_damping.clone(), Box::new(|c, v| c.simulation.damping = v)),
            (sp_max_vel.clone(), Box::new(|c, v| c.simulation.max_velocity = v)),
            (sp_bounce.clone(), Box::new(|c, v| c.simulation.bounce = v)),
            (sp_fish_min_trip.clone(), Box::new(|c, v| c.simulation.fish_min_trip_secs = v)),
            (sp_fish_max_trip.clone(), Box::new(|c, v| c.simulation.fish_max_trip_secs = v)),
            (sp_fish_min_pause.clone(), Box::new(|c, v| c.simulation.fish_min_pause_secs = v)),
            (sp_fish_max_pause.clone(), Box::new(|c, v| c.simulation.fish_max_pause_secs = v)),
            (sp_fish_min_move.clone(), Box::new(|c, v| c.simulation.fish_min_move = v)),
            (sp_fish_max_move.clone(), Box::new(|c, v| c.simulation.fish_max_move = v)),
            (sp_bar_size.clone(), Box::new(|c, v| c.simulation.bar_size = v)),
            (sp_gain.clone(), Box::new(|c, v| c.simulation.progress_gain = v)),
            (sp_drain.clone(), Box::new(|c, v| c.simulation.progress_drain = v)),
            (sp_catch.clone(), Box::new(|c, v| c.simulation.catch_threshold = v)),
            (sp_target_rew.clone(), Box::new(|c, v| c.simulation.target_reward = v)),
            (sp_lr.clone(), Box::new(|c, v| c.training.learning_rate = v)),
            (sp_gamma.clone(), Box::new(|c, v| c.neural.gamma = v)),
            (sp_entropy.clone(), Box::new(|c, v| c.neural.entropy_coeff = v)),
            (sp_switch_pen.clone(), Box::new(|c, v| c.neural.action_switch_penalty = v)),
            (sp_dir_pen.clone(), Box::new(|c, v| c.neural.wrong_direction_penalty = v)),
            (sp_ga_mut_rate.clone(), Box::new(|c, v| c.simulation.ga_mutation_rate = v)),
            (sp_ga_mut_scale.clone(), Box::new(|c, v| c.simulation.ga_mutation_scale = v)),
            (sp_ga_cross.clone(), Box::new(|c, v| c.simulation.ga_crossover_rate = v)),
            (sp_ga_immig.clone(), Box::new(|c, v| c.simulation.ga_immigrant_rate = v)),
            (sp_obs_noise.clone(), Box::new(|c, v| c.simulation.observation_noise = v)),
            (sp_rew_prog_gain.clone(), Box::new(|c, v| c.simulation.reward_progress_gain = v)),
            (sp_rew_prog_loss.clone(), Box::new(|c, v| c.simulation.reward_progress_loss = v)),
            (sp_rew_catch.clone(), Box::new(|c, v| c.simulation.reward_catch_bonus = v)),
            (sp_rew_fail.clone(), Box::new(|c, v| c.simulation.reward_fail_penalty = v)),
        ];
        for (spin, setter) in spins_f32 {
            let setter = Rc::new(setter);
            spin.connect_value_changed(move |s| {
                if let Ok(mut cfg) = crate::config::Config::load(std::path::PathBuf::from("config.toml")) {
                    setter(&mut cfg, s.value() as f32);
                    let _ = cfg.save("config.toml");
                }
            });
        }
        let spins_u32: Vec<(gtk4::SpinButton, Box<dyn Fn(&mut crate::config::Config, u32)>)> = vec![
            (sp_episodes.clone(), Box::new(|c, v| c.simulation.num_episodes = v)),
            (sp_max_steps.clone(), Box::new(|c, v| c.simulation.max_steps_per_episode = v)),
            (sp_window.clone(), Box::new(|c, v| c.simulation.target_window = v)),
            (sp_hold_frames.clone(), Box::new(|c, v| c.neural.min_hold_frames = v)),
            (sp_ga_pop.clone(), Box::new(|c, v| c.simulation.ga_population = v)),
            (sp_ga_gen.clone(), Box::new(|c, v| c.simulation.ga_generations = v)),
            (sp_ga_eval.clone(), Box::new(|c, v| c.simulation.ga_eval_episodes = v)),
            (sp_ga_elite.clone(), Box::new(|c, v| c.simulation.ga_elitism = v)),
            (sp_input_lag.clone(), Box::new(|c, v| c.simulation.input_lag_frames = v)),
        ];
        for (spin, setter) in spins_u32 {
            let setter = Rc::new(setter);
            spin.connect_value_changed(move |s| {
                if let Ok(mut cfg) = crate::config::Config::load(std::path::PathBuf::from("config.toml")) {
                    setter(&mut cfg, s.value() as u32);
                    let _ = cfg.save("config.toml");
                }
            });
        }
    }

    params_scroll.set_child(Some(&params_box));
    hbox.append(&params_scroll);

    // --- Right panel: buttons + plot/console ---
    let right_box = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
    right_box.set_hexpand(true);
    right_box.set_vexpand(true);

    // Method selector row
    let method_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
    let method_label = gtk4::Label::new(Some("Method:"));
    method_label.set_margin_end(4);
    let ga_toggle = gtk4::ToggleButton::with_label("GA");
    ga_toggle.set_active(true);
    let ppo_toggle = gtk4::ToggleButton::with_label("PPO");
    ppo_toggle.set_group(Some(&ga_toggle));
    method_row.append(&method_label);
    method_row.append(&ga_toggle);
    method_row.append(&ppo_toggle);

    // Wire method toggles to show/hide Neural vs GA param sections
    {
        let neural_box = neural_box.clone();
        let ga_box = ga_box.clone();
        ppo_toggle.connect_toggled(move |btn| {
            if btn.is_active() {
                neural_box.set_visible(true);
                ga_box.set_visible(false);
            }
        });
    }
    {
        let neural_box = neural_box.clone();
        let ga_box = ga_box.clone();
        ga_toggle.connect_toggled(move |btn| {
            if btn.is_active() {
                neural_box.set_visible(false);
                ga_box.set_visible(true);
            }
        });
    }

    // Button row
    let btn_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    let start_btn = gtk4::Button::with_label("Start Training");
    let stop_btn = gtk4::Button::with_label("Stop");
    let graphs_toggle = gtk4::ToggleButton::with_label("Graphs");
    graphs_toggle.set_active(true);
    let console_toggle = gtk4::ToggleButton::with_label("Console");
    console_toggle.set_group(Some(&graphs_toggle));
    let preview_toggle = gtk4::ToggleButton::with_label("Preview");
    preview_toggle.set_tooltip_text(Some("Run a visual simulation with current weights"));
    preview_toggle.set_group(Some(&graphs_toggle));
    let close_btn = gtk4::Button::with_label("Close");
    btn_row.append(&method_row);
    btn_row.append(&start_btn);
    btn_row.append(&stop_btn);
    btn_row.append(&graphs_toggle);
    btn_row.append(&console_toggle);
    btn_row.append(&preview_toggle);
    btn_row.append(&close_btn);
    right_box.append(&btn_row);

    // Plot area
    let plot_metrics: Rc<RefCell<TrainingMetrics>> = Rc::new(RefCell::new(TrainingMetrics::default()));
    let ga_mode_flag: Rc<Cell<bool>> = Rc::new(Cell::new(false));
    let plot_area = gtk4::DrawingArea::new();
    plot_area.set_vexpand(true);
    plot_area.set_hexpand(true);
    {
        let metrics_for_draw = Rc::clone(&plot_metrics);
        let ga_mode = Rc::clone(&ga_mode_flag);
        plot_area.set_draw_func(move |_area, cr, width, height| {
            let m = metrics_for_draw.borrow();
            if ga_mode.get() {
                draw_ga_training_plot(cr, width as f64, height as f64, &m);
            } else {
                draw_simulation_training_plot(cr, width as f64, height as f64, &m);
            }
        });
    }

    // Console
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

    // Preview simulation state: (bar_pos, fish_pos, bar_top, bar_bottom, progress, action_pressing, episode, step)
    let preview_state: Rc<RefCell<(f32, f32, f32, f32, f32, bool, u32, u32)>> =
        Rc::new(RefCell::new((0.5, 0.5, 0.625, 0.375, 0.0, false, 0, 0)));

    // Preview DrawingArea
    let preview_area = gtk4::DrawingArea::new();
    preview_area.set_vexpand(true);
    preview_area.set_hexpand(true);
    {
        let state = Rc::clone(&preview_state);
        preview_area.set_draw_func(move |_area, cr, width, height| {
            let s = state.borrow();
            draw_simulation_preview(cr, width as f64, height as f64, &s);
        });
    }

    // Stack to switch between plot, console, and preview
    let view_stack = gtk4::Stack::new();
    view_stack.set_vexpand(true);
    view_stack.set_hexpand(true);
    view_stack.add_named(&plot_area, Some("plot"));
    view_stack.add_named(&scroll, Some("console"));
    view_stack.add_named(&preview_area, Some("preview"));
    view_stack.set_visible_child_name("plot");
    right_box.append(&view_stack);

    hbox.append(&right_box);
    dialog.set_child(Some(&hbox));

    // Stop flags
    let training_stop_flag: Rc<RefCell<Option<Arc<AtomicBool>>>> = Rc::new(RefCell::new(None));
    let preview_stop_flag: Rc<RefCell<Option<Arc<AtomicBool>>>> = Rc::new(RefCell::new(None));

    // Helper: stop preview simulation if running
    let stop_preview = {
        let preview_stop = Rc::clone(&preview_stop_flag);
        move || {
            if let Some(flag) = preview_stop.borrow().as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    };

    // Graphs toggle: show plot view, stop preview
    {
        let view_stack = view_stack.clone();
        let stop_preview = stop_preview.clone();
        graphs_toggle.connect_toggled(move |btn| {
            if btn.is_active() {
                stop_preview();
                view_stack.set_visible_child_name("plot");
            }
        });
    }

    // Console toggle: show console view, stop preview
    {
        let view_stack = view_stack.clone();
        let stop_preview = stop_preview.clone();
        console_toggle.connect_toggled(move |btn| {
            if btn.is_active() {
                stop_preview();
                view_stack.set_visible_child_name("console");
            }
        });
    }

    // Close button
    {
        let dialog = dialog.clone();
        let stop = Rc::clone(&training_stop_flag);
        let stop_preview = stop_preview.clone();
        close_btn.connect_clicked(move |_| {
            if let Some(flag) = stop.borrow().as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            stop_preview();
            dialog.close();
        });
    }

    // Clone SpinButtons for preview (before Start Training moves them)
    let sp_gravity_p = sp_gravity.clone();
    let sp_thrust_p = sp_thrust.clone();
    let sp_damping_p = sp_damping.clone();
    let sp_max_vel_p = sp_max_vel.clone();
    let sp_fish_min_trip_p = sp_fish_min_trip.clone();
    let sp_fish_max_trip_p = sp_fish_max_trip.clone();
    let sp_fish_min_pause_p = sp_fish_min_pause.clone();
    let sp_fish_max_pause_p = sp_fish_max_pause.clone();
    let sp_fish_min_move_p = sp_fish_min_move.clone();
    let sp_fish_max_move_p = sp_fish_max_move.clone();
    let sp_bar_size_p = sp_bar_size.clone();
    let sp_gain_p = sp_gain.clone();
    let sp_drain_p = sp_drain.clone();
    let sp_catch_p = sp_catch.clone();
    let sp_max_steps_p = sp_max_steps.clone();
    let sp_lr_p = sp_lr.clone();
    let sp_gamma_p = sp_gamma.clone();
    let sp_entropy_p = sp_entropy.clone();
    let sp_switch_pen_p = sp_switch_pen.clone();
    let sp_dir_pen_p = sp_dir_pen.clone();
    let sp_hold_frames_p = sp_hold_frames.clone();

    // Start Training button
    {
        let start_btn_ref = start_btn.clone();
        let start_btn_inner = start_btn.clone();
        let plot_metrics = Rc::clone(&plot_metrics);
        let plot_area = plot_area.clone();
        let buffer = buffer.clone();
        let text_view = text_view.clone();
        let dialog_for_result = dialog.clone();
        let training_stop_flag = Rc::clone(&training_stop_flag);
        let model_path = model_path.clone();
        let _annotator_state = Rc::clone(&annotator_state);
        let ga_toggle_for_start = ga_toggle.clone();
        let ga_mode_flag = Rc::clone(&ga_mode_flag);

        start_btn_ref.connect_clicked(move |_| {
            let use_ga = ga_toggle_for_start.is_active();
            ga_mode_flag.set(use_ga);

            // Read current SpinButton values
            let sim_cfg = crate::config::SimulationConfig {
                gravity: sp_gravity.value() as f32,
                thrust: sp_thrust.value() as f32,
                damping: sp_damping.value() as f32,
                max_velocity: sp_max_vel.value() as f32,
                bounce: sp_bounce.value() as f32,
                fish_min_trip_secs: sp_fish_min_trip.value() as f32,
                fish_max_trip_secs: sp_fish_max_trip.value() as f32,
                fish_min_pause_secs: sp_fish_min_pause.value() as f32,
                fish_max_pause_secs: sp_fish_max_pause.value() as f32,
                fish_min_move: sp_fish_min_move.value() as f32,
                fish_max_move: sp_fish_max_move.value() as f32,
                bar_size: sp_bar_size.value() as f32,
                progress_gain: sp_gain.value() as f32,
                progress_drain: sp_drain.value() as f32,
                catch_threshold: sp_catch.value() as f32,
                num_episodes: sp_episodes.value() as u32,
                max_steps_per_episode: sp_max_steps.value() as u32,
                target_reward: sp_target_rew.value() as f32,
                target_window: sp_window.value() as u32,
                steps_per_second: 30.0,
                ga_population: sp_ga_pop.value() as u32,
                ga_generations: sp_ga_gen.value() as u32,
                ga_eval_episodes: sp_ga_eval.value() as u32,
                ga_elitism: sp_ga_elite.value() as u32,
                ga_mutation_rate: sp_ga_mut_rate.value() as f32,
                ga_mutation_scale: sp_ga_mut_scale.value() as f32,
                ga_crossover_rate: sp_ga_cross.value() as f32,
                ga_immigrant_rate: sp_ga_immig.value() as f32,
                reward_progress_gain: sp_rew_prog_gain.value() as f32,
                reward_progress_loss: sp_rew_prog_loss.value() as f32,
                reward_catch_bonus: sp_rew_catch.value() as f32,
                reward_fail_penalty: sp_rew_fail.value() as f32,
                input_lag_frames: sp_input_lag.value() as u32,
                observation_noise: sp_obs_noise.value() as f32,
                ..crate::config::SimulationConfig::default()
            };

            let neural_cfg = crate::config::NeuralConfig {
                gamma: sp_gamma.value() as f32,
                entropy_coeff: sp_entropy.value() as f32,
                action_switch_penalty: sp_switch_pen.value() as f32,
                wrong_direction_penalty: sp_dir_pen.value() as f32,
                min_hold_frames: sp_hold_frames.value() as u32,
                ..crate::config::NeuralConfig::default()
            };

            let training_cfg = crate::config::TrainingConfig {
                learning_rate: sp_lr.value() as f32,
                ..crate::config::TrainingConfig::default()
            };

            // Persist to config.toml
            if let Ok(mut cfg) = crate::config::Config::load(std::path::PathBuf::from("config.toml")) {
                cfg.simulation = sim_cfg.clone();
                cfg.neural.gamma = neural_cfg.gamma;
                cfg.neural.entropy_coeff = neural_cfg.entropy_coeff;
                cfg.neural.action_switch_penalty = neural_cfg.action_switch_penalty;
                cfg.neural.wrong_direction_penalty = neural_cfg.wrong_direction_penalty;
                cfg.neural.min_hold_frames = neural_cfg.min_hold_frames;
                cfg.training.learning_rate = training_cfg.learning_rate;
                let _ = cfg.save("config.toml");
            }

            // Clear previous metrics
            {
                let mut m = plot_metrics.borrow_mut();
                *m = TrainingMetrics::default();
            }
            plot_area.queue_draw();

            start_btn_inner.set_sensitive(false);

            let (tx, rx) = async_channel::bounded::<crate::brain::simulation::SimTrainingMsg>(256);

            let stop = Arc::new(AtomicBool::new(false));
            *training_stop_flag.borrow_mut() = Some(Arc::clone(&stop));

            let model_path = model_path.clone();
            if use_ga {
                // GA overwrites existing weights — warn if model file exists
                let file_exists = std::path::Path::new(&model_path).exists();
                let launch_ga = {
                    let model_path = model_path.clone();
                    let buffer = buffer.clone();
                    let sim_cfg = sim_cfg.clone();
                    move |tx: async_channel::Sender<crate::brain::simulation::SimTrainingMsg>,
                          stop: Arc<AtomicBool>| {
                        {
                            let mut end = buffer.end_iter();
                            buffer.insert(&mut end, &format!(
                                "> Starting GA pre-training (pop={}, gen={})...\n",
                                sim_cfg.ga_population, sim_cfg.ga_generations,
                            ));
                        }
                        let model_path = model_path.clone();
                        let sim_cfg = sim_cfg.clone();
                        std::thread::spawn(move || {
                            crate::brain::simulation::run_ga_pretraining(
                                model_path.into(),
                                sim_cfg,
                                tx,
                                stop,
                            );
                        });
                    }
                };

                if file_exists {
                    // Show overwrite confirmation dialog
                    let start_btn_cancel = start_btn_inner.clone();
                    #[allow(deprecated)]
                    let confirm = gtk4::MessageDialog::new(
                        Some(&dialog_for_result),
                        gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
                        gtk4::MessageType::Warning,
                        gtk4::ButtonsType::YesNo,
                        &format!(
                            "GA training will overwrite existing weights in:\n{}\n\nPPO progress will be lost. Continue?",
                            model_path,
                        ),
                    );
                    let ga_started = Rc::new(Cell::new(false));
                    let ga_started_ref = Rc::clone(&ga_started);
                    #[allow(deprecated)]
                    confirm.connect_response(move |dlg, resp| {
                        dlg.close();
                        if resp == gtk4::ResponseType::Yes {
                            ga_started_ref.set(true);
                            launch_ga(tx.clone(), stop.clone());
                        } else if !ga_started.get() {
                            // Only restore buttons if GA wasn't started
                            // (dialog close after Yes triggers another response)
                            start_btn_cancel.set_sensitive(true);
                        }
                    });
                    confirm.show();
                } else {
                    launch_ga(tx, stop);
                }
            } else {
                {
                    let mut end = buffer.end_iter();
                    buffer.insert(&mut end, &format!(
                        "> Starting PPO pre-training ({} episodes, lr={})...\n",
                        sim_cfg.num_episodes, training_cfg.learning_rate,
                    ));
                }
                std::thread::spawn(move || {
                    crate::brain::simulation::run_pretraining(
                        model_path.into(),
                        sim_cfg,
                        neural_cfg,
                        training_cfg,
                        tx,
                        stop,
                    );
                });
            };

            // Poll training messages
            let plot_metrics = Rc::clone(&plot_metrics);
            let plot_area = plot_area.clone();
            let dialog_for_popup = dialog_for_result.clone();
            let start_btn_done = start_btn_inner.clone();
            let buffer_poll = buffer.clone();
            let text_view_poll = text_view.clone();
            glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
                while let Ok(msg) = rx.try_recv() {
                    match msg {
                        crate::brain::simulation::SimTrainingMsg::Log(text) => {
                            insert_ansi(&buffer_poll, &format!("> {}\n", text));
                            let mark = buffer_poll.create_mark(None, &buffer_poll.end_iter(), false);
                            text_view_poll.scroll_mark_onscreen(&mark);
                            buffer_poll.delete_mark(&mark);
                        }
                        crate::brain::simulation::SimTrainingMsg::Episode {
                            episode,
                            mean_reward,
                            progress_reached,
                            clicks,
                            policy_loss,
                            entropy,
                        } => {
                            let mut m = plot_metrics.borrow_mut();
                            m.epochs.push(episode as f64);
                            m.columns.entry("mean_reward".to_string()).or_default().push(mean_reward as f64);
                            m.columns.entry("progress_reached".to_string()).or_default().push(progress_reached as f64);
                            m.columns.entry("policy_loss".to_string()).or_default().push(policy_loss as f64);
                            m.columns.entry("clicks".to_string()).or_default().push(clicks as f64);
                            m.columns.entry("entropy".to_string()).or_default().push(entropy as f64);

                            // Compute rolling averages (window=50) for smoother trend lines
                            let window = 50;
                            for (raw_key, avg_key) in &[
                                ("mean_reward", "reward_avg"),
                                ("progress_reached", "progress_avg"),
                                ("clicks", "clicks_avg"),
                            ] {
                                if let Some(raw) = m.columns.get(*raw_key) {
                                    let n = raw.len();
                                    let start = n.saturating_sub(window);
                                    let slice = &raw[start..n];
                                    let avg = slice.iter().sum::<f64>() / slice.len() as f64;
                                    m.columns.entry(avg_key.to_string()).or_default().push(avg);
                                }
                            }

                            plot_area.queue_draw();
                        }
                        crate::brain::simulation::SimTrainingMsg::Complete {
                            success,
                            episodes_completed,
                            final_mean_reward,
                            training_time_secs,
                            model_path,
                        } => {
                            start_btn_done.set_sensitive(true);

                            let (title, body) = if success {
                                let mins = (training_time_secs / 60.0).floor() as u32;
                                let secs = (training_time_secs % 60.0).round() as u32;
                                let body = format!(
                                    "Episodes: {}\n\
                                     Training time: {}m {}s\n\n\
                                     Final mean reward: {:.4}\n\n\
                                     Model saved: {}",
                                    episodes_completed, mins, secs,
                                    final_mean_reward,
                                    model_path.display(),
                                );
                                ("Pre-Training Complete", body)
                            } else {
                                ("Pre-Training Failed", "Training did not complete successfully.".to_string())
                            };

                            // Desktop notification
                            let notif_body = body.replace('\n', " | ");
                            let _ = std::process::Command::new("notify-send")
                                .args(["--app-name=idlefishing", "--icon=dialog-information", title, &notif_body])
                                .spawn();

                            // GTK popup
                            #[allow(deprecated)]
                            let popup = gtk4::MessageDialog::new(
                                Some(&dialog_for_popup),
                                gtk4::DialogFlags::MODAL | gtk4::DialogFlags::DESTROY_WITH_PARENT,
                                if success { gtk4::MessageType::Info } else { gtk4::MessageType::Error },
                                gtk4::ButtonsType::Ok,
                                &format!("{}\n\n{}", title, body),
                            );
                            #[allow(deprecated)]
                            popup.connect_response(|dlg, _| dlg.close());
                            popup.show();

                            return glib::ControlFlow::Break;
                        }
                    }
                }
                glib::ControlFlow::Continue
            });
        });
    }

    // Stop button
    {
        let stop_flag = Rc::clone(&training_stop_flag);
        stop_btn.connect_clicked(move |_btn| {
            if let Some(flag) = stop_flag.borrow().as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }

    // Preview toggle: start/stop visual simulation
    {
        let view_stack = view_stack.clone();
        let preview_state = Rc::clone(&preview_state);
        let preview_area = preview_area.clone();
        let preview_stop = Rc::clone(&preview_stop_flag);
        let model_path = model_path.clone();
        preview_toggle.connect_toggled(move |btn| {
            if btn.is_active() {
                // Start preview — switch to preview view and launch sim
                view_stack.set_visible_child_name("preview");

                // Stop any previous preview
                if let Some(flag) = preview_stop.borrow().as_ref() {
                    flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }

                // Read current sim params from SpinButtons
                let sim_cfg = crate::config::SimulationConfig {
                    gravity: sp_gravity_p.value() as f32,
                    thrust: sp_thrust_p.value() as f32,
                    damping: sp_damping_p.value() as f32,
                    max_velocity: sp_max_vel_p.value() as f32,
                    fish_min_trip_secs: sp_fish_min_trip_p.value() as f32,
                    fish_max_trip_secs: sp_fish_max_trip_p.value() as f32,
                    fish_min_pause_secs: sp_fish_min_pause_p.value() as f32,
                    fish_max_pause_secs: sp_fish_max_pause_p.value() as f32,
                    fish_min_move: sp_fish_min_move_p.value() as f32,
                    fish_max_move: sp_fish_max_move_p.value() as f32,
                    bar_size: sp_bar_size_p.value() as f32,
                    progress_gain: sp_gain_p.value() as f32,
                    progress_drain: sp_drain_p.value() as f32,
                    catch_threshold: sp_catch_p.value() as f32,
                    num_episodes: 0,
                    max_steps_per_episode: sp_max_steps_p.value() as u32,
                    target_reward: 0.0,
                    target_window: 0,
                    steps_per_second: 30.0,
                    ..Default::default()
                };

                let neural_cfg = crate::config::NeuralConfig {
                    gamma: sp_gamma_p.value() as f32,
                    entropy_coeff: sp_entropy_p.value() as f32,
                    action_switch_penalty: sp_switch_pen_p.value() as f32,
                    wrong_direction_penalty: sp_dir_pen_p.value() as f32,
                    min_hold_frames: sp_hold_frames_p.value() as u32,
                    ..crate::config::NeuralConfig::default()
                };
                let training_cfg = crate::config::TrainingConfig {
                    learning_rate: sp_lr_p.value() as f32,
                    ..crate::config::TrainingConfig::default()
                };

                let (tx, rx) = async_channel::bounded::<(f32, f32, f32, f32, f32, bool, u32, u32)>(4);

                let stop = Arc::new(AtomicBool::new(false));
                *preview_stop.borrow_mut() = Some(Arc::clone(&stop));

                let model_path = model_path.clone();
                let steps_per_second = sim_cfg.steps_per_second;

                // Background thread: run simulation at real-time speed
                std::thread::spawn(move || {
                    let brain_config = crate::config::BrainConfig {
                        active: BrainActive::Neural,
                        model_path: model_path.into(),
                    };
                    let mut brain = crate::brain::neural::NeuralBrain::new(
                        &brain_config, &neural_cfg, &training_cfg,
                    );
                    let mut sim = crate::brain::simulation::SimEnvironment::new(&sim_cfg);
                    let step_duration = std::time::Duration::from_secs_f64(1.0 / steps_per_second as f64);

                    let mut episode = 0_u32;
                    loop {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) { break; }
                        episode += 1;
                        sim.reset();
                        let mut step_count = 0_u32;

                        for _ in 0..sim_cfg.max_steps_per_episode {
                            if stop.load(std::sync::atomic::Ordering::Relaxed) { return; }
                            step_count += 1;

                            let input = sim.to_skill_check_input();
                            let action = brain.decide(&input);
                            let pressing = action == crate::brain::Action::Press;
                            let (_, done) = sim.step(pressing);

                            let half = sim_cfg.bar_size / 2.0;
                            let bar_top = (sim.bar_position + half).min(1.0);
                            let bar_bottom = (sim.bar_position - half).max(0.0);
                            let bar_center = (bar_top + bar_bottom) / 2.0;

                            let _ = tx.try_send((
                                bar_center, sim.fish_position,
                                bar_top, bar_bottom,
                                sim.progress, pressing, episode, step_count,
                            ));

                            std::thread::sleep(step_duration);
                            if done { break; }
                        }

                        brain.end_round();
                        std::thread::sleep(std::time::Duration::from_millis(500));
                    }
                });

                // Poll frame updates
                let preview_state = Rc::clone(&preview_state);
                let preview_area = preview_area.clone();
                // SAFETY: preview_stop is always populated before this closure is installed
                let stop_for_poll = Arc::clone(preview_stop.borrow().as_ref().unwrap());
                glib::timeout_add_local(std::time::Duration::from_millis(33), move || {
                    if stop_for_poll.load(std::sync::atomic::Ordering::Relaxed) {
                        return glib::ControlFlow::Break;
                    }
                    let mut latest = None;
                    while let Ok(frame) = rx.try_recv() {
                        latest = Some(frame);
                    }
                    if let Some(frame) = latest {
                        *preview_state.borrow_mut() = frame;
                        preview_area.queue_draw();
                    }
                    glib::ControlFlow::Continue
                });
            } else {
                // Toggled off — stop preview (Graphs toggle will handle view switch)
                if let Some(flag) = preview_stop.borrow().as_ref() {
                    flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
    }

    dialog.present();
}
