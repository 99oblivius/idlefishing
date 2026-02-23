//! Human override detection via evdev BTN_LEFT.
//!
//! Spawns a background thread that monitors the mouse for left-click events.
//! Available as a fallback when the GTK click-to-fish channel is not present.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::mpsc;

/// Background evdev monitor handle.
pub struct OverrideDetector {
    _handle: std::thread::JoinHandle<()>,
}

impl OverrideDetector {
    /// Spawn the override detector. Returns (detector, receiver) or None if
    /// no suitable mouse device is found.
    pub fn spawn() -> Option<(Self, mpsc::Receiver<bool>)> {
        let device_path = match find_mouse_device() {
            Ok(p) => p,
            Err(e) => {
                tracing::info!("Override detector unavailable: {:#}", e);
                return None;
            }
        };

        let (tx, rx) = mpsc::channel();

        let handle = std::thread::Builder::new()
            .name("override-detector".into())
            .spawn(move || {
                if let Err(e) = monitor_loop(&device_path, &tx) {
                    tracing::debug!("Override detector exited: {:#}", e);
                }
            })
            .ok()?;

        Some((Self { _handle: handle }, rx))
    }
}

/// Auto-detect a mouse device with BTN_LEFT capability.
fn find_mouse_device() -> anyhow::Result<PathBuf> {
    use std::fs;

    let input_dir = PathBuf::from("/dev/input");
    let mut entries: Vec<_> = fs::read_dir(&input_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("event")
        })
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        match evdev::Device::open(&path) {
            Ok(dev) => {
                // Check if device has BTN_LEFT (mouse button)
                if let Some(keys) = dev.supported_keys() {
                    if keys.contains(evdev::Key::BTN_LEFT) {
                        // Prefer devices that also have REL_X (actual mice, not keyboards)
                        if let Some(rel) = dev.supported_relative_axes() {
                            if rel.contains(evdev::RelativeAxisType::REL_X) {
                                tracing::info!(
                                    "Override detector using device: {} ({})",
                                    path.display(),
                                    dev.name().unwrap_or("unknown")
                                );
                                return Ok(path);
                            }
                        }
                    }
                }
            }
            Err(_) => continue,
        }
    }

    anyhow::bail!("No mouse device with BTN_LEFT + REL_X found")
}

/// Read evdev events in a loop, sending BTN_LEFT state changes.
fn monitor_loop(path: &PathBuf, tx: &mpsc::Sender<bool>) -> anyhow::Result<()> {
    let mut device = evdev::Device::open(path)?;

    // Grab the device to prevent duplicate events? No — we want the game to
    // still receive mouse input. Just monitor passively.

    loop {
        // fetch_events blocks until events are available
        match device.fetch_events() {
            Ok(events) => {
                for ev in events {
                    if ev.event_type() == evdev::EventType::KEY {
                        let key = evdev::Key(ev.code());
                        if key == evdev::Key::BTN_LEFT {
                            let pressed = ev.value() == 1;
                            if tx.send(pressed).is_err() {
                                return Ok(()); // receiver dropped
                            }
                        }
                    }
                }
            }
            Err(e) => {
                // Device disconnected or error
                return Err(e.into());
            }
        }
    }
}
