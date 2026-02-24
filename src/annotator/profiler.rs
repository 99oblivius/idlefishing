//! Profiler state and helpers for the bar-analysis labeling workflow.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::types::ProfilerLabel;
use super::utils::load_image_surface;
use crate::config::ProfilerScalar;

/// Persistent state for the Profiler workflow.
pub(super) struct ProfilerState {
    /// Sorted list of 20x256 profile PNG paths.
    pub frames: Vec<PathBuf>,
    /// Current frame index within `frames`.
    pub current_index: usize,
    /// In-memory label cache, keyed by frame path.
    pub labels: HashMap<PathBuf, ProfilerLabel>,
    /// Which scalar the user is currently placing.
    pub active_scalar: ProfilerScalar,
    /// Whether the user is currently holding click to label.
    pub is_labeling: bool,
    /// Root directory for profiler data (bar_analysis/).
    pub data_dir: PathBuf,
    /// Cached cairo surface for the current profile image.
    pub current_surface: Option<cairo::ImageSurface>,
    /// Dimensions of the current profile image (usually 20x256).
    pub img_width: u32,
    pub img_height: u32,
    /// Current cursor Y in widget coords (for guide line).
    pub cursor_y: f64,
    /// Whether onion skin overlay is visible (toggled with O key).
    pub show_onion: bool,
}

impl ProfilerState {
    pub(super) fn new(data_dir: PathBuf) -> Self {
        let frames_dir = data_dir.join("frames");
        let _ = std::fs::create_dir_all(&frames_dir);
        let _ = std::fs::create_dir_all(data_dir.join("labels"));

        let mut frames = scan_profiler_frames(&frames_dir);
        frames.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        Self {
            frames,
            current_index: 0,
            labels: HashMap::new(),
            active_scalar: ProfilerScalar::Fish,
            is_labeling: false,
            data_dir,
            current_surface: None,
            img_width: 0,
            img_height: 0,
            cursor_y: 0.0,
            show_onion: true,
        }
    }

    pub(super) fn current_frame(&self) -> Option<&Path> {
        self.frames.get(self.current_index).map(|p| p.as_path())
    }

    pub(super) fn load_current(&mut self) {
        if let Some(path) = self.current_frame().map(|p| p.to_path_buf()) {
            if let Some((surface, w, h)) = load_image_surface(&path) {
                self.img_width = w;
                self.img_height = h;
                self.current_surface = Some(surface);
            } else {
                self.current_surface = None;
            }
            // Load label from cache or disk
            if !self.labels.contains_key(&path) {
                if let Some(label) = load_profiler_label(&self.data_dir, &path) {
                    self.labels.insert(path, label);
                }
            }
        }
    }

    pub(super) fn save_label(&mut self, path: &Path) {
        if let Some(label) = self.labels.get_mut(path) {
            if label.modified {
                save_profiler_label(&self.data_dir, path, label);
                label.modified = false;
            }
        }
    }

    pub(super) fn save_current(&mut self) {
        if let Some(path) = self.current_frame().map(|p| p.to_path_buf()) {
            self.save_label(&path);
        }
    }

    pub(super) fn navigate(&mut self, delta: isize) {
        if self.frames.is_empty() {
            return;
        }
        self.save_current();
        let new_idx = self.current_index as isize + delta;
        if new_idx >= 0 && (new_idx as usize) < self.frames.len() {
            self.current_index = new_idx as usize;
            self.load_current();
        }
    }

    pub(super) fn navigate_to(&mut self, target: usize) {
        if self.frames.is_empty() || target == self.current_index {
            return;
        }
        self.save_current();
        self.current_index = target.min(self.frames.len() - 1);
        self.load_current();
    }

    /// Permanently delete the current profiler frame and its label.
    pub(super) fn delete_current_frame(&mut self) {
        if self.frames.is_empty() {
            return;
        }
        let path = self.frames[self.current_index].clone();

        // Remove from label cache
        self.labels.remove(&path);

        // Delete the PNG
        let _ = std::fs::remove_file(&path);

        // Delete the JSON label
        let json = profiler_label_path(&self.data_dir, &path);
        let _ = std::fs::remove_file(&json);

        tracing::info!("Deleted profiler frame: {}", path.display());

        // Remove from list and adjust index
        self.frames.remove(self.current_index);
        if self.frames.is_empty() {
            self.current_index = 0;
            self.current_surface = None;
        } else {
            if self.current_index >= self.frames.len() {
                self.current_index = self.frames.len() - 1;
            }
            self.load_current();
        }
    }

    pub(super) fn refresh_frames(&mut self) {
        self.save_current();
        let current_path = self.current_frame().map(|p| p.to_path_buf());
        let frames_dir = self.data_dir.join("frames");
        let mut frames = scan_profiler_frames(&frames_dir);
        frames.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let new_index = if let Some(ref current) = current_path {
            frames.iter().position(|p| p == current).unwrap_or(0)
        } else {
            0
        };
        self.frames = frames;
        self.current_index = new_index;
        self.load_current();
    }

    pub(super) fn labeled_count(&self) -> usize {
        self.frames
            .iter()
            .filter(|p| {
                self.labels
                    .get(*p)
                    .map(|l| l.bar_top.is_some() || l.bar_bottom.is_some() || l.fish.is_some())
                    .unwrap_or_else(|| {
                        profiler_label_path(&self.data_dir, p).exists()
                    })
            })
            .count()
    }

    pub(super) fn status_text(&self) -> String {
        if self.frames.is_empty() {
            return "Profiler: No frames".to_string();
        }
        let labeled = self.labeled_count();
        format!(
            "Frame {}/{} -- {} -- {} labeled",
            self.current_index + 1,
            self.frames.len(),
            self.active_scalar.label(),
            labeled,
        )
    }

    /// Set the active scalar for the current frame from a cursor Y position.
    /// `norm` is [0.0, 1.0] where 0.0 = bottom (row 255), 1.0 = top (row 0).
    pub(super) fn set_scalar(&mut self, norm: f32) {
        let path = match self.current_frame() {
            Some(p) => p.to_path_buf(),
            None => return,
        };
        let label = self.labels.entry(path).or_insert_with(|| ProfilerLabel {
            bar_top: None,
            bar_bottom: None,
            fish: None,
            modified: false,
        });
        let val = Some(norm.clamp(0.0, 1.0));
        match self.active_scalar {
            ProfilerScalar::BarTop => label.bar_top = val,
            ProfilerScalar::BarBottom => label.bar_bottom = val,
            ProfilerScalar::Fish => label.fish = val,
        }
        label.modified = true;
    }
}

/// Scan a directory for profile PNG frames.
pub(super) fn scan_profiler_frames(frames_dir: &Path) -> Vec<PathBuf> {
    let mut frames = Vec::new();
    if let Ok(entries) = std::fs::read_dir(frames_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map_or(false, |e| e == "png") {
                frames.push(path);
            }
        }
    }
    frames
}

/// Path for a profiler label JSON sidecar.
pub(super) fn profiler_label_path(data_dir: &Path, frame_path: &Path) -> PathBuf {
    let stem = frame_path.file_stem().unwrap_or_default();
    data_dir.join("labels").join(format!("{}.json", stem.to_string_lossy()))
}

/// Load a profiler label from disk.
pub(super) fn load_profiler_label(data_dir: &Path, frame_path: &Path) -> Option<ProfilerLabel> {
    let json_path = profiler_label_path(data_dir, frame_path);
    let data = std::fs::read_to_string(&json_path).ok()?;
    serde_json::from_str::<ProfilerLabel>(&data).ok()
}

/// Save a profiler label to disk.
pub(super) fn save_profiler_label(data_dir: &Path, frame_path: &Path, label: &ProfilerLabel) {
    let labels_dir = data_dir.join("labels");
    let _ = std::fs::create_dir_all(&labels_dir);
    let json_path = profiler_label_path(data_dir, frame_path);
    if let Ok(json) = serde_json::to_string_pretty(label) {
        let _ = std::fs::write(&json_path, json);
    }
}

/// Next sequence number for profiler frame naming (ba_NNNNNN.png).
pub(super) fn next_profiler_seq(frames_dir: &Path) -> u32 {
    let mut max_seq = 0u32;
    if let Ok(entries) = std::fs::read_dir(frames_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(stem) = name.strip_suffix(".png") {
                if let Some(num_str) = stem.strip_prefix("ba_") {
                    if let Ok(n) = num_str.parse::<u32>() {
                        max_seq = max_seq.max(n);
                    }
                }
            }
        }
    }
    max_seq + 1
}

/// Convert cursor widget Y to normalized profiler scalar [0.0, 1.0].
/// Returns None if cursor is outside the image area.
pub(super) fn profiler_cursor_to_norm(
    profiler: &ProfilerState,
    state_zoom: f64,
    state_pan_y: f64,
    _wx: f64,
    wy: f64,
    widget_w: f64,
    widget_h: f64,
) -> Option<f32> {
    let img_w = profiler.img_width as f64;
    let img_h = profiler.img_height as f64;
    if img_w < 1.0 || img_h < 1.0 {
        return None;
    }
    let base = (widget_w / img_w).min(widget_h / img_h);
    let scale = base * state_zoom;
    let oy = (widget_h - img_h * scale) / 2.0 + state_pan_y;
    let row_y = (wy - oy) / scale;
    let norm = 1.0 - row_y / (img_h - 1.0);
    Some((norm as f32).clamp(0.0, 1.0))
}
