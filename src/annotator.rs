//! GTK4 annotation corrector for training data.
//!
//! Opens a window showing captured training images with draggable bounding-box
//! corners. Exports corrected labels as both JSON sidecars and YOLO `.txt` files.

use gtk4::glib;
use gtk4::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use crate::brain::Brain as _;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// A single annotation (bounding quadrilateral + class).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Annotation {
    pub class: u8,
    pub label: String,
    /// Four corners: TL, TR, BR, BL in pixel coordinates.
    pub corners: [[f64; 2]; 4],
}

/// JSON sidecar format written alongside each image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LabelSidecar {
    pub width: u32,
    pub height: u32,
    pub annotations: Vec<Annotation>,
}

// ---------------------------------------------------------------------------
// Training mode / Profiler types
// ---------------------------------------------------------------------------

/// Which training workflow is active in the annotator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrainingMode {
    /// YOLO bounding-box annotation (existing default behavior).
    Detector,
    /// Bar-analysis scalar labeling on 20×256 profile images.
    Profiler,
    /// Gameplay RL training (unimplemented — greyed out).
    Agent,
}

/// Which scalar value the user is placing in Profiler mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfilerScalar {
    BarTop,
    BarBottom,
    Fish,
}

impl ProfilerScalar {
    fn label(self) -> &'static str {
        match self {
            Self::BarTop => "Bar Top",
            Self::BarBottom => "Bar Bottom",
            Self::Fish => "Fish",
        }
    }

}

/// Label data for a single profiler frame (JSON sidecar).
/// Only the three scalar positions matter for CNN training.
/// Old files may contain extra keys (skill_corners, progress_corners)
/// which are silently ignored on load thanks to default serde behavior.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ProfilerLabel {
    bar_top: Option<f32>,
    bar_bottom: Option<f32>,
    fish: Option<f32>,
    #[serde(skip)]
    modified: bool,
}

/// Persistent state for the Profiler workflow.
struct ProfilerState {
    /// Sorted list of 20×256 profile PNG paths.
    frames: Vec<PathBuf>,
    /// Current frame index within `frames`.
    current_index: usize,
    /// In-memory label cache, keyed by frame path.
    labels: HashMap<PathBuf, ProfilerLabel>,
    /// Which scalar the user is currently placing.
    active_scalar: ProfilerScalar,
    /// Whether the user is currently holding click to label.
    is_labeling: bool,
    /// Root directory for profiler data (bar_analysis/).
    data_dir: PathBuf,
    /// Cached cairo surface for the current profile image.
    current_surface: Option<cairo::ImageSurface>,
    /// Dimensions of the current profile image (usually 20×256).
    img_width: u32,
    img_height: u32,
    /// Current cursor Y in widget coords (for guide line).
    cursor_y: f64,
    /// Whether onion skin overlay is visible (toggled with O key).
    show_onion: bool,
}

impl ProfilerState {
    fn new(data_dir: PathBuf) -> Self {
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

    fn current_frame(&self) -> Option<&Path> {
        self.frames.get(self.current_index).map(|p| p.as_path())
    }

    fn load_current(&mut self) {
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

    fn save_label(&mut self, path: &Path) {
        if let Some(label) = self.labels.get_mut(path) {
            if label.modified {
                save_profiler_label(&self.data_dir, path, label);
                label.modified = false;
            }
        }
    }

    fn save_current(&mut self) {
        if let Some(path) = self.current_frame().map(|p| p.to_path_buf()) {
            self.save_label(&path);
        }
    }

    fn navigate(&mut self, delta: isize) {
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

    fn navigate_to(&mut self, target: usize) {
        if self.frames.is_empty() || target == self.current_index {
            return;
        }
        self.save_current();
        self.current_index = target.min(self.frames.len() - 1);
        self.load_current();
    }

    /// Permanently delete the current profiler frame and its label.
    fn delete_current_frame(&mut self) {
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

    fn refresh_frames(&mut self) {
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

    fn labeled_count(&self) -> usize {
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

    fn status_text(&self) -> String {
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
    fn set_scalar(&mut self, norm: f32) {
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
fn scan_profiler_frames(frames_dir: &Path) -> Vec<PathBuf> {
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
fn profiler_label_path(data_dir: &Path, frame_path: &Path) -> PathBuf {
    let stem = frame_path.file_stem().unwrap_or_default();
    data_dir.join("labels").join(format!("{}.json", stem.to_string_lossy()))
}

/// Load a profiler label from disk.
fn load_profiler_label(data_dir: &Path, frame_path: &Path) -> Option<ProfilerLabel> {
    let json_path = profiler_label_path(data_dir, frame_path);
    let data = std::fs::read_to_string(&json_path).ok()?;
    serde_json::from_str::<ProfilerLabel>(&data).ok()
}

/// Save a profiler label to disk.
fn save_profiler_label(data_dir: &Path, frame_path: &Path, label: &ProfilerLabel) {
    let labels_dir = data_dir.join("labels");
    let _ = std::fs::create_dir_all(&labels_dir);
    let json_path = profiler_label_path(data_dir, frame_path);
    if let Ok(json) = serde_json::to_string_pretty(label) {
        let _ = std::fs::write(&json_path, json);
    }
}

/// Next sequence number for profiler frame naming (ba_NNNNNN.png).
fn next_profiler_seq(frames_dir: &Path) -> u32 {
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
fn profiler_cursor_to_norm(
    profiler: &ProfilerState,
    state: &AnnotatorState,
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
    let scale = base * state.zoom;
    let oy = (widget_h - img_h * scale) / 2.0 + state.pan_y;
    let row_y = (wy - oy) / scale;
    let norm = 1.0 - row_y / (img_h - 1.0);
    Some((norm as f32).clamp(0.0, 1.0))
}

use crate::runtime::ProfilerCaptureFrame;

/// What kind of drag is in progress.
#[derive(Clone, Copy, Debug, PartialEq)]
enum DragMode {
    /// Dragging a single corner: (annotation_idx, corner_idx)
    Corner(usize, usize),
    /// Dragging an edge along its orthogonal: (annotation_idx, edge_idx, last_img_x, last_img_y)
    /// Edge i connects corners[i] and corners[(i+1)%4].
    Edge(usize, usize, f64, f64),
    /// Panning an entire quad: (annotation_idx, last_img_x, last_img_y)
    Pan(usize, f64, f64),
}

/// Internal state for the annotator UI.
struct AnnotatorState {
    images: Vec<PathBuf>,
    current_index: usize,
    annotations: Vec<Annotation>,
    dragging: Option<DragMode>,
    modified: bool,
    img_width: u32,
    img_height: u32,
    /// Cached pixbuf-like data for current image.
    current_surface: Option<cairo::ImageSurface>,
    /// Data directory root (parent of images/, labels_raw/, labels/).
    data_dir: PathBuf,
    /// Zoom level (1.0 = fit-to-window, >1.0 = zoomed in).
    zoom: f64,
    /// Pan offset in widget coords (applied after zoom).
    pan_x: f64,
    pan_y: f64,
    /// In-memory clipboard for copy/paste of annotations between images.
    clipboard: Vec<Annotation>,
    /// Active training mode (Detector / Profiler / Agent).
    training_mode: TrainingMode,
    /// Profiler workflow state (bar-analysis labeling).
    profiler: ProfilerState,
    /// Persistent annotator settings (training params, mode).
    annotator_config: crate::config::AnnotatorConfig,
    /// Whether the human is currently pressing in the Agent fish area.
    agent_pressing: bool,
    /// Whether the pipeline is loading (PipeWire + models initializing).
    pipeline_loading: bool,
    /// Whether the pipeline is fully running (for Agent click-to-fish).
    pipeline_running: bool,
    /// Live data snapshot from the runtime (updated by glib timer).
    live_data: crate::brain::AgentLiveData,
}

const CLASS_NAMES: [&str; 3] = ["bite", "skillbar", "progressbar"];
const CLASS_COLORS: [(f64, f64, f64); 3] = [
    (1.0, 0.2, 0.2), // red = bite
    (0.2, 1.0, 0.2), // green = skillbar
    (0.3, 0.3, 1.0), // blue = progressbar
];
const CORNER_RADIUS: f64 = 8.0;
const GRAB_RADIUS: f64 = 15.0;

// ---------------------------------------------------------------------------
// YOLO export helper
// ---------------------------------------------------------------------------

/// Convert 4 corners to YOLO-pose format:
/// `"class cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4"`
/// with normalized coords. Keypoints are the 4 corners (TL, TR, BR, BL)
/// with visibility=2 (visible).
pub fn corners_to_yolo(class: u8, corners: &[[f64; 2]; 4], img_w: u32, img_h: u32) -> String {
    let xs: Vec<f64> = corners.iter().map(|c| c[0]).collect();
    let ys: Vec<f64> = corners.iter().map(|c| c[1]).collect();
    let min_x = xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_x = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min_y = ys.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_y = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // Bbox center is derived from corners; width/height get 7.5% padding
    // so the detection box stays tight on the gauge with minimal context.
    const BBOX_PAD: f64 = 0.075;
    let cx = ((min_x + max_x) / 2.0) / img_w as f64;
    let cy = ((min_y + max_y) / 2.0) / img_h as f64;
    let w = (max_x - min_x) * (1.0 + BBOX_PAD) / img_w as f64;
    let h = (max_y - min_y) * (1.0 + BBOX_PAD) / img_h as f64;

    // Keypoints: 4 corners normalised, each with visibility=2
    let kpts: String = corners
        .iter()
        .map(|c| {
            format!(
                "{:.6} {:.6} 2",
                (c[0] / img_w as f64).clamp(0.0, 1.0),
                (c[1] / img_h as f64).clamp(0.0, 1.0),
            )
        })
        .collect::<Vec<_>>()
        .join(" ");

    format!(
        "{} {:.6} {:.6} {:.6} {:.6} {}",
        class,
        cx.clamp(0.0, 1.0),
        cy.clamp(0.0, 1.0),
        w.clamp(0.0, 1.0),
        h.clamp(0.0, 1.0),
        kpts,
    )
}

// ---------------------------------------------------------------------------
// File I/O helpers
// ---------------------------------------------------------------------------

/// Find the best Python interpreter: prefer .venv/bin/python (resolved via exe dir), then system python.
fn find_python() -> PathBuf {
    // Try relative to the executable's directory (for installed/release builds)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let venv = exe_dir.join(".venv/bin/python");
            if venv.exists() {
                return venv;
            }
        }
    }
    // Try relative to cwd (for dev builds / cargo run)
    let venv_cwd = PathBuf::from(".venv/bin/python");
    if venv_cwd.exists() {
        return venv_cwd;
    }
    PathBuf::from("python")
}

fn labels_raw_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("labels_raw")
}

fn labels_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("labels")
}

fn json_path_for_image(data_dir: &Path, image_path: &Path) -> PathBuf {
    let stem = image_path.file_stem().unwrap_or_default();
    labels_raw_dir(data_dir).join(format!("{}.json", stem.to_string_lossy()))
}

fn yolo_path_for_image(data_dir: &Path, image_path: &Path) -> PathBuf {
    let stem = image_path.file_stem().unwrap_or_default();
    labels_dir(data_dir).join(format!("{}.txt", stem.to_string_lossy()))
}

fn load_annotations(data_dir: &Path, image_path: &Path) -> Vec<Annotation> {
    let json_path = json_path_for_image(data_dir, image_path);
    if let Ok(data) = std::fs::read_to_string(&json_path) {
        if let Ok(sidecar) = serde_json::from_str::<LabelSidecar>(&data) {
            return sidecar.annotations;
        }
    }
    Vec::new()
}

fn save_annotations(
    data_dir: &Path,
    image_path: &Path,
    annotations: &[Annotation],
    img_w: u32,
    img_h: u32,
) {
    let _ = std::fs::create_dir_all(labels_raw_dir(data_dir));
    let _ = std::fs::create_dir_all(labels_dir(data_dir));

    // Write JSON sidecar
    let sidecar = LabelSidecar {
        width: img_w,
        height: img_h,
        annotations: annotations.to_vec(),
    };
    let json_path = json_path_for_image(data_dir, image_path);
    if let Ok(json) = serde_json::to_string_pretty(&sidecar) {
        let _ = std::fs::write(&json_path, json);
    }

    // Write YOLO .txt
    let yolo_path = yolo_path_for_image(data_dir, image_path);
    let yolo_lines: Vec<String> = annotations
        .iter()
        .map(|a| corners_to_yolo(a.class, &a.corners, img_w, img_h))
        .collect();
    let _ = std::fs::write(&yolo_path, yolo_lines.join("\n"));
}

/// Build a cairo ImageSurface from an image file.
fn load_image_surface(path: &Path) -> Option<(cairo::ImageSurface, u32, u32)> {
    let img = image::open(path).ok()?.to_rgb8();
    let (w, h) = img.dimensions();
    let mut surface =
        cairo::ImageSurface::create(cairo::Format::ARgb32, w as i32, h as i32).ok()?;
    let stride = surface.stride() as usize;
    {
        let mut data = surface.data().ok()?;
        let src = img.as_raw();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let si = (y * w as usize + x) * 3;
                let di = y * stride + x * 4;
                data[di] = src[si + 2]; // B
                data[di + 1] = src[si + 1]; // G
                data[di + 2] = src[si]; // R
                data[di + 3] = 255; // A
            }
        }
    }
    Some((surface, w, h))
}

// ---------------------------------------------------------------------------
// Coordinate transforms
// ---------------------------------------------------------------------------

/// Compute base scale to fit image in widget (before zoom).
fn base_scale(img_w: u32, img_h: u32, widget_w: f64, widget_h: f64) -> f64 {
    (widget_w / img_w as f64).min(widget_h / img_h as f64)
}

// ---------------------------------------------------------------------------
// AnnotatorState methods
// ---------------------------------------------------------------------------

impl AnnotatorState {
    /// Get the full view transform: (effective_scale, offset_x, offset_y).
    /// This combines fit-to-window base scale, zoom, and pan.
    fn view_transform(&self, widget_w: f64, widget_h: f64) -> (f64, f64, f64) {
        let bs = base_scale(self.img_width, self.img_height, widget_w, widget_h);
        let scale = bs * self.zoom;
        // Center the image, then apply pan
        let ox = (widget_w - self.img_width as f64 * scale) / 2.0 + self.pan_x;
        let oy = (widget_h - self.img_height as f64 * scale) / 2.0 + self.pan_y;
        (scale, ox, oy)
    }

    /// Convert widget coords to image pixel coords.
    fn widget_to_image(&self, wx: f64, wy: f64, widget_w: f64, widget_h: f64) -> (f64, f64) {
        let (scale, ox, oy) = self.view_transform(widget_w, widget_h);
        ((wx - ox) / scale, (wy - oy) / scale)
    }

    /// Convert image pixel coords to widget coords.
    fn image_to_widget(&self, ix: f64, iy: f64, widget_w: f64, widget_h: f64) -> (f64, f64) {
        let (scale, ox, oy) = self.view_transform(widget_w, widget_h);
        (ox + ix * scale, oy + iy * scale)
    }

    /// Zoom centered on a widget point.
    fn zoom_at(&mut self, widget_x: f64, widget_y: f64, widget_w: f64, widget_h: f64, factor: f64) {
        // Get image coords under cursor before zoom
        let (ix, iy) = self.widget_to_image(widget_x, widget_y, widget_w, widget_h);

        self.zoom = (self.zoom * factor).clamp(0.5, 20.0);

        // After zoom, compute where that image point ended up
        let bs = base_scale(self.img_width, self.img_height, widget_w, widget_h);
        let new_scale = bs * self.zoom;
        let center_ox = (widget_w - self.img_width as f64 * new_scale) / 2.0;
        let center_oy = (widget_h - self.img_height as f64 * new_scale) / 2.0;
        // Adjust pan so the image point stays under the cursor
        self.pan_x = widget_x - (center_ox + ix * new_scale);
        self.pan_y = widget_y - (center_oy + iy * new_scale);
    }

    fn new(data_dir: PathBuf) -> Self {
        let images_dir = data_dir.join("images");
        let mut images: Vec<PathBuf> = Vec::new();

        // Search images/, images/train/, and images/val/ for images
        let search_dirs = [
            images_dir.clone(),
            images_dir.join("train"),
            images_dir.join("val"),
        ];
        for dir in &search_dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(ext) = path.extension() {
                        let ext = ext.to_string_lossy().to_lowercase();
                        if ext == "png" || ext == "jpg" || ext == "jpeg" {
                            // Skip augmented images (they only exist for training)
                            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                            if !AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
                                images.push(path);
                            }
                        }
                    }
                }
            }
        }
        // Sort by filename (basename) so numbering determines order regardless
        // of which subdirectory the image lives in. This keeps newly collected
        // images (in flat images/) after already-split images (in train/val/).
        images.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        // Profiler data lives in bar_analysis/ sibling to training_data/
        let profiler_dir = data_dir.parent()
            .unwrap_or(data_dir.as_path())
            .join("bar_analysis");

        // Load persistent annotator settings from config.toml
        let annotator_config = crate::config::Config::load("config.toml")
            .map(|c| c.annotator)
            .unwrap_or_default();

        let training_mode = match annotator_config.mode.as_str() {
            "profiler" => TrainingMode::Profiler,
            "agent" => TrainingMode::Agent,
            _ => TrainingMode::Detector,
        };

        let mut profiler = ProfilerState::new(profiler_dir);
        profiler.active_scalar = match annotator_config.profiler_active_scalar.as_str() {
            "bar_top" => ProfilerScalar::BarTop,
            "bar_bottom" => ProfilerScalar::BarBottom,
            _ => ProfilerScalar::Fish,
        };
        profiler.show_onion = annotator_config.profiler_show_onion;

        Self {
            images,
            current_index: 0,
            annotations: Vec::new(),
            dragging: None,
            modified: false,
            img_width: 0,
            img_height: 0,
            current_surface: None,
            data_dir,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            clipboard: Vec::new(),
            training_mode,
            profiler,
            annotator_config,
            agent_pressing: false,
            pipeline_loading: false,
            pipeline_running: false,
            live_data: Default::default(),
        }
    }

    /// Persist the annotator config section to config.toml without clobbering other sections.
    fn save_annotator_config(&self) {
        if let Ok(mut cfg) = crate::config::Config::load("config.toml") {
            cfg.annotator = self.annotator_config.clone();
            let _ = cfg.save("config.toml");
        }
    }

    /// Rescan the images directories, preserving the current image position if possible.
    fn refresh_images(&mut self) {
        if self.modified {
            self.save_current();
        }
        let current_path = self.current_image().map(|p| p.to_path_buf());

        let images_dir = self.data_dir.join("images");
        let mut images: Vec<PathBuf> = Vec::new();
        let search_dirs = [
            images_dir.clone(),
            images_dir.join("train"),
            images_dir.join("val"),
        ];
        for dir in &search_dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(ext) = path.extension() {
                        let ext = ext.to_string_lossy().to_lowercase();
                        if ext == "png" || ext == "jpg" || ext == "jpeg" {
                            // Skip augmented images (they only exist for training)
                            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                            if !AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
                                images.push(path);
                            }
                        }
                    }
                }
            }
        }
        images.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        // Try to preserve position by finding the same image
        let new_index = if let Some(ref current) = current_path {
            images.iter().position(|p| p == current).unwrap_or(0)
        } else {
            0
        };

        self.images = images;
        self.current_index = new_index;
        self.load_current();
    }

    fn current_image(&self) -> Option<&Path> {
        self.images.get(self.current_index).map(|p| p.as_path())
    }

    fn load_current(&mut self) {
        if let Some(path) = self.current_image().map(|p| p.to_path_buf()) {
            // If no JSON sidecar exists yet, mark as modified so an empty
            // annotation file gets written when we navigate away. This marks
            // the image as "reviewed" even if nothing was annotated.
            let is_new = !json_path_for_image(&self.data_dir, &path).exists();
            self.annotations = load_annotations(&self.data_dir, &path);
            if let Some((surface, w, h)) = load_image_surface(&path) {
                self.img_width = w;
                self.img_height = h;
                self.current_surface = Some(surface);
            } else {
                self.current_surface = None;
            }
            self.modified = is_new;
        } else {
            self.modified = false;
        }
        self.dragging = None;
    }

    fn save_current(&mut self) {
        if let Some(path) = self.current_image().map(|p| p.to_path_buf()) {
            save_annotations(
                &self.data_dir,
                &path,
                &self.annotations,
                self.img_width,
                self.img_height,
            );
            self.modified = false;
        }
    }

    /// Extract the tag (category prefix) from an image filename.
    /// E.g., "bite_001_f001.png" → "bite", "skillbar_003_f002.png" → "skillbar".
    fn image_tag(path: &Path) -> &str {
        let name = path.file_stem().unwrap_or_default().to_str().unwrap_or("");
        name.split('_').next().unwrap_or(name)
    }

    /// Navigate to the first image of the next tag group (PageDown).
    fn navigate_next_tag(&mut self) {
        if self.images.is_empty() {
            return;
        }
        let current_tag = Self::image_tag(&self.images[self.current_index]);
        // Find the first image with a different tag after the current position
        for i in (self.current_index + 1)..self.images.len() {
            if Self::image_tag(&self.images[i]) != current_tag {
                self.navigate_to(i);
                return;
            }
        }
        // If no next tag, go to last image
        self.navigate_to(self.images.len() - 1);
    }

    /// Navigate to the last image of the previous tag group (PageUp).
    fn navigate_prev_tag(&mut self) {
        if self.images.is_empty() || self.current_index == 0 {
            return;
        }
        let current_tag = Self::image_tag(&self.images[self.current_index]);
        // If we're at the start of a tag group, jump to start of previous group
        // If we're in the middle, jump to start of current group
        let mut target = self.current_index;
        // First, go backwards to find the start of the current tag
        while target > 0 && Self::image_tag(&self.images[target - 1]) == current_tag {
            target -= 1;
        }
        // If we were already at the start, go to start of the previous tag
        if target == self.current_index && target > 0 {
            let prev_tag = Self::image_tag(&self.images[target - 1]);
            target -= 1;
            while target > 0 && Self::image_tag(&self.images[target - 1]) == prev_tag {
                target -= 1;
            }
        }
        self.navigate_to(target);
    }

    /// Navigate to a specific index, saving current and propagating annotations.
    fn navigate_to(&mut self, target: usize) {
        if self.images.is_empty() || target == self.current_index {
            return;
        }
        if self.modified {
            self.save_current();
        }
        let prev_annotations = self.annotations.clone();
        self.current_index = target.min(self.images.len() - 1);
        self.load_current();
        // Propagate annotations to unreviewed images
        if self.annotations.is_empty() && !prev_annotations.is_empty() {
            let target_path = self.images[self.current_index].clone();
            if !json_path_for_image(&self.data_dir, &target_path).exists() {
                self.annotations = prev_annotations;
                self.modified = true;
            }
        }
    }

    fn navigate(&mut self, delta: isize) {
        if self.images.is_empty() {
            return;
        }
        if self.modified {
            self.save_current();
        }
        let prev_annotations = self.annotations.clone();
        let new_idx = self.current_index as isize + delta;
        if new_idx >= 0 && (new_idx as usize) < self.images.len() {
            self.current_index = new_idx as usize;
            self.load_current();

            // When navigating to an unreviewed image (either direction),
            // copy annotations from the image we just left
            if self.annotations.is_empty() && !prev_annotations.is_empty() {
                let target_path = self.images[self.current_index].clone();
                if !json_path_for_image(&self.data_dir, &target_path).exists() {
                    self.annotations = prev_annotations;
                    self.modified = true;
                }
            }
        }
    }

    /// Permanently delete the current image and all associated label files.
    /// Navigates to the next image (or previous if at the end).
    fn delete_current(&mut self) {
        if self.images.is_empty() {
            return;
        }
        let path = self.images[self.current_index].clone();

        // Delete the image file
        let _ = std::fs::remove_file(&path);

        // Delete JSON sidecar
        let json = json_path_for_image(&self.data_dir, &path);
        let _ = std::fs::remove_file(&json);

        // Delete YOLO .txt label
        let yolo = yolo_path_for_image(&self.data_dir, &path);
        let _ = std::fs::remove_file(&yolo);

        // Also check split subdirs for labels
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        for sub in &["train", "val"] {
            let sub_label = self.data_dir.join("labels").join(sub).join(format!("{}.txt", stem));
            let _ = std::fs::remove_file(&sub_label);
        }

        tracing::info!("Deleted image and labels: {}", path.display());

        // Remove from list
        self.images.remove(self.current_index);
        self.modified = false;

        // Adjust index
        if self.images.is_empty() {
            self.current_index = 0;
            self.annotations.clear();
            self.current_surface = None;
        } else {
            if self.current_index >= self.images.len() {
                self.current_index = self.images.len() - 1;
            }
            self.load_current();
        }
    }

    fn reviewed_count(&self) -> usize {
        // Count images that have a JSON sidecar
        self.images
            .iter()
            .filter(|p| json_path_for_image(&self.data_dir, p).exists())
            .count()
    }

    fn status_text(&self) -> String {
        if self.images.is_empty() {
            return "No images found".to_string();
        }
        let reviewed = self.reviewed_count();
        let total = self.images.len();
        let pct = if total > 0 {
            (reviewed as f64 / total as f64 * 100.0) as u32
        } else {
            0
        };
        format!(
            "{}/{} ({}% reviewed)",
            self.current_index + 1,
            total,
            pct
        )
    }

    /// Find the nearest corner within grab radius. Returns (annot_idx, corner_idx).
    fn find_corner_at(
        &self,
        img_x: f64,
        img_y: f64,
        widget_w: f64,
        widget_h: f64,
    ) -> Option<(usize, usize)> {
        let (scale, _, _) = self.view_transform(widget_w, widget_h);
        let grab_r_img = GRAB_RADIUS / scale; // grab radius in image coords

        let mut best: Option<(usize, usize, f64)> = None;
        for (ai, ann) in self.annotations.iter().enumerate() {
            for (ci, corner) in ann.corners.iter().enumerate() {
                let dx = corner[0] - img_x;
                let dy = corner[1] - img_y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < grab_r_img {
                    if best.is_none() || dist < best.unwrap().2 {
                        best = Some((ai, ci, dist));
                    }
                }
            }
        }
        best.map(|(ai, ci, _)| (ai, ci))
    }

    /// Find which annotation contains the given image point (for right-click class cycling).
    fn find_annotation_at(&self, img_x: f64, img_y: f64) -> Option<usize> {
        for (i, ann) in self.annotations.iter().enumerate() {
            // Simple point-in-quad test using cross products
            if point_in_quad(img_x, img_y, &ann.corners) {
                return Some(i);
            }
        }
        None
    }

    /// Find the nearest edge within grab radius. Returns (annot_idx, edge_idx).
    /// Edge i connects corners[i] and corners[(i+1)%4].
    fn find_edge_at(
        &self,
        img_x: f64,
        img_y: f64,
        widget_w: f64,
        widget_h: f64,
    ) -> Option<(usize, usize)> {
        let (scale, _, _) = self.view_transform(widget_w, widget_h);
        let grab_r_img = GRAB_RADIUS / scale;

        let mut best: Option<(usize, usize, f64)> = None;
        for (ai, ann) in self.annotations.iter().enumerate() {
            for ei in 0..4 {
                let p0 = ann.corners[ei];
                let p1 = ann.corners[(ei + 1) % 4];
                let dist = point_to_segment_dist(img_x, img_y, p0, p1);
                if dist < grab_r_img {
                    if best.is_none() || dist < best.unwrap().2 {
                        best = Some((ai, ei, dist));
                    }
                }
            }
        }
        best.map(|(ai, ei, _)| (ai, ei))
    }

    /// Spawn a new annotation box centered at (img_x, img_y).
    /// The box size is proportional to the current view so it always
    /// appears as a reasonable rectangle on screen regardless of zoom.
    fn add_box_at(&mut self, img_x: f64, img_y: f64, widget_w: f64, widget_h: f64) {
        let (scale, _, _) = self.view_transform(widget_w, widget_h);
        // Target ~60x120 widget-pixels, converted to image-pixels via scale
        let hw = 30.0 / scale;
        let hh = 60.0 / scale;
        let iw = self.img_width as f64;
        let ih = self.img_height as f64;
        let annotation = Annotation {
            class: 0,
            label: CLASS_NAMES[0].to_string(),
            corners: [
                [(img_x - hw).clamp(0.0, iw), (img_y - hh).clamp(0.0, ih)],
                [(img_x + hw).clamp(0.0, iw), (img_y - hh).clamp(0.0, ih)],
                [(img_x + hw).clamp(0.0, iw), (img_y + hh).clamp(0.0, ih)],
                [(img_x - hw).clamp(0.0, iw), (img_y + hh).clamp(0.0, ih)],
            ],
        };
        self.annotations.push(annotation);
        self.modified = true;
    }
}

/// Check if 4 corners are in counter-clockwise order using the signed area (shoelace formula).
/// Returns true if CCW, false if clockwise or degenerate.
fn is_ccw(corners: &[[f64; 2]; 4]) -> bool {
    let mut sum = 0.0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        sum += (corners[j][0] - corners[i][0]) * (corners[j][1] + corners[i][1]);
    }
    sum < 0.0 // negative = counter-clockwise in screen coords (Y-down)
}

/// Count annotations with non-CCW vertices across all images.
fn count_non_ccw_annotations(data_dir: &Path, images: &[PathBuf]) -> usize {
    let mut count = 0;
    for img in images {
        let anns = load_annotations(data_dir, img);
        for ann in &anns {
            if !is_ccw(&ann.corners) {
                count += 1;
            }
        }
    }
    count
}

/// Distance from point (px, py) to line segment [a, b].
fn point_to_segment_dist(px: f64, py: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return ((px - a[0]).powi(2) + (py - a[1]).powi(2)).sqrt();
    }
    let t = ((px - a[0]) * dx + (py - a[1]) * dy) / len_sq;
    let t = t.clamp(0.0, 1.0);
    let proj_x = a[0] + t * dx;
    let proj_y = a[1] + t * dy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

/// Simple point-in-quadrilateral test using winding/cross product.
fn point_in_quad(px: f64, py: f64, corners: &[[f64; 2]; 4]) -> bool {
    let mut positive = 0;
    let mut negative = 0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let dx = corners[j][0] - corners[i][0];
        let dy = corners[j][1] - corners[i][1];
        let cross = dx * (py - corners[i][1]) - dy * (px - corners[i][0]);
        if cross > 0.0 {
            positive += 1;
        } else if cross < 0.0 {
            negative += 1;
        }
    }
    positive == 0 || negative == 0
}

// ---------------------------------------------------------------------------
// Horizontal-flip augmentation helpers
// ---------------------------------------------------------------------------

/// Flip a single YOLO-pose label line horizontally.
/// Format: `class cx cy w h kx1 ky1 v1 kx2 ky2 v2 kx3 ky3 v3 kx4 ky4 v4`
/// Keypoint order is [TL, TR, BR, BL]; after hflip becomes [TR', TL', BL', BR']
/// so we swap indices [1, 0, 3, 2].
fn flip_yolo_label_lr(line: &str) -> Option<String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 17 {
        return None; // not a valid 4-keypoint pose line
    }
    let class = parts[0];
    let cx: f64 = parts[1].parse().ok()?;
    let cy = parts[2];
    let w = parts[3];
    let h = parts[4];

    // Parse 4 keypoints (each: kx ky vis)
    let mut kpts = Vec::with_capacity(4);
    for i in 0..4 {
        let base = 5 + i * 3;
        let kx: f64 = parts[base].parse().ok()?;
        let ky = parts[base + 1];
        let vis = parts[base + 2];
        kpts.push((kx, ky, vis));
    }

    let cx_new = 1.0 - cx;
    // Flip kx and reorder [1, 0, 3, 2]
    let reorder = [1, 0, 3, 2];
    let kpts_str: Vec<String> = reorder
        .iter()
        .map(|&i| {
            let (kx, ky, vis) = &kpts[i];
            format!("{:.6} {} {}", 1.0 - kx, ky, vis)
        })
        .collect();

    Some(format!(
        "{} {:.6} {} {} {} {}",
        class,
        cx_new,
        cy,
        w,
        h,
        kpts_str.join(" "),
    ))
}

// ---------------------------------------------------------------------------
// Native dataset preparation (replaces split_dataset.py)
// ---------------------------------------------------------------------------

/// Prepare the dataset for training: convert labels, shuffle, split into train/val.
/// The `log` callback receives progress messages for display in the console.
const AUG_SUFFIXES: &[&str] = &["_hflip", "_vflip", "_rot90", "_rot180", "_rot270"];

fn prepare_dataset(
    data_dir: &Path,
    val_ratio: f64,
    log: &dyn Fn(&str),
    progress: &dyn Fn(u32, u32, &str),
) -> anyhow::Result<()> {
    use rand::seq::SliceRandom;

    let images_dir = data_dir.join("images");
    let labels_dir = data_dir.join("labels");
    let labels_raw_dir = data_dir.join("labels_raw");

    // Step 1: Move files from train/val back to flat dirs for clean re-split.
    // This must happen BEFORE converting labels so fresh conversions aren't
    // overwritten by stale .txt files from the split subdirs.
    for sub in &["train", "val"] {
        let img_sub = images_dir.join(sub);
        let lbl_sub = labels_dir.join(sub);
        if img_sub.exists() {
            for entry in std::fs::read_dir(&img_sub)?.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension() {
                    let ext = ext.to_string_lossy().to_lowercase();
                    if ext == "png" || ext == "jpg" || ext == "jpeg" {
                        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                        if AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
                            let _ = std::fs::remove_file(&p); // discard stale augmentations
                        } else {
                            let dest = images_dir.join(p.file_name().unwrap());
                            let _ = std::fs::rename(&p, &dest);
                        }
                    }
                }
            }
        }
        if lbl_sub.exists() {
            for entry in std::fs::read_dir(&lbl_sub)?.flatten() {
                let p = entry.path();
                if p.extension().map_or(false, |ext| ext == "txt") {
                    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                    if AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
                        let _ = std::fs::remove_file(&p); // discard stale augmentations
                    } else {
                        let dest = labels_dir.join(p.file_name().unwrap());
                        let _ = std::fs::rename(&p, &dest);
                    }
                }
                // Remove stale cache files
                if p.extension().map_or(false, |ext| ext == "cache") {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
        // Remove stale caches in labels dir too
        if labels_dir.exists() {
            for entry in std::fs::read_dir(&labels_dir)?.flatten() {
                if entry.path().extension().map_or(false, |ext| ext == "cache") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }

    // Step 2: Convert labels_raw/*.json → labels/*.txt (YOLO-pose format).
    // Done after flattening so fresh conversions overwrite any stale .txt files.
    if labels_raw_dir.exists() {
        std::fs::create_dir_all(&labels_dir)?;
        let mut converted = 0;
        let mut entries: Vec<_> = std::fs::read_dir(&labels_raw_dir)?
            .flatten()
            .filter(|e| e.path().extension().map_or(false, |ext| ext == "json"))
            .collect();
        entries.sort_by_key(|e| e.path());

        for entry in &entries {
            let json_path = entry.path();
            let data = std::fs::read_to_string(&json_path)?;
            let sidecar: LabelSidecar = serde_json::from_str(&data)?;

            let lines: Vec<String> = sidecar
                .annotations
                .iter()
                .filter(|ann| ann.corners.len() == 4)
                .map(|ann| {
                    corners_to_yolo(ann.class, &ann.corners, sidecar.width, sidecar.height)
                })
                .collect();

            let stem = json_path.file_stem().unwrap().to_string_lossy();
            let txt_path = labels_dir.join(format!("{}.txt", stem));
            std::fs::write(&txt_path, lines.join("\n"))?;
            converted += 1;
        }
        log(&format!("Converted {} raw labels to YOLO-pose format", converted));
    } else {
        log("No labels_raw/ directory found, using existing .txt labels");
    }

    // Step 3: Collect all image files from flat images/ dir
    let mut image_files: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&images_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(ext) = p.extension() {
                    let ext = ext.to_string_lossy().to_lowercase();
                    if ext == "png" || ext == "jpg" || ext == "jpeg" {
                        image_files.push(p);
                    }
                }
            }
        }
    }
    image_files.sort();
    log(&format!("Found {} images", image_files.len()));

    if image_files.is_empty() {
        anyhow::bail!("No images found in {}/", images_dir.display());
    }

    // Step 4: Filter to only images with .txt label siblings
    let mut skipped = 0;
    let labeled: Vec<PathBuf> = image_files
        .into_iter()
        .filter(|img| {
            let stem = img.file_stem().unwrap().to_string_lossy();
            let label_path = labels_dir.join(format!("{}.txt", stem));
            if label_path.exists() {
                true
            } else {
                skipped += 1;
                false
            }
        })
        .collect();

    if skipped > 0 {
        log(&format!("Skipped {} images without label files", skipped));
    }
    log(&format!("Using {} labeled images", labeled.len()));

    if labeled.is_empty() {
        anyhow::bail!("No labeled images found");
    }

    // Step 5: Shuffle + split
    let mut rng = rand::thread_rng();
    let mut shuffled = labeled;
    shuffled.shuffle(&mut rng);

    let val_count = (shuffled.len() as f64 * val_ratio).ceil() as usize;
    let val_count = val_count.max(1).min(shuffled.len() - 1);
    let (val_files, train_files) = shuffled.split_at(val_count);

    log(&format!(
        "Split: {} train, {} val",
        train_files.len(),
        val_files.len()
    ));

    // Step 6: Create subdirs and move files
    for sub in &["train", "val"] {
        std::fs::create_dir_all(images_dir.join(sub))?;
        std::fs::create_dir_all(labels_dir.join(sub))?;
    }

    let move_files = |files: &[PathBuf], subset: &str| -> anyhow::Result<()> {
        for img_path in files {
            let name = img_path.file_name().unwrap();
            let stem = img_path.file_stem().unwrap().to_string_lossy();
            std::fs::rename(img_path, images_dir.join(subset).join(name))?;
            let label_src = labels_dir.join(format!("{}.txt", stem));
            if label_src.exists() {
                std::fs::rename(&label_src, labels_dir.join(subset).join(format!("{}.txt", stem)))?;
            }
        }
        Ok(())
    };

    move_files(train_files, "train")?;
    move_files(val_files, "val")?;

    // Step 6.5: Generate augmentations in train/ only.
    // Bite-only (class 0): hflip with label transform (bite is horizontally symmetric).
    // No negative augmentation — online Ultralytics augments handle variance.
    {
        let train_images = images_dir.join("train");
        let train_labels = labels_dir.join("train");

        // Collect bite-only training images (not themselves augmentations)
        let mut bite_list: Vec<std::path::PathBuf> = Vec::new();

        let mut img_entries: Vec<_> = std::fs::read_dir(&train_images)?
            .flatten()
            .filter(|e| {
                let p = e.path();
                p.is_file()
                    && p.extension()
                        .map_or(false, |ext| matches!(ext.to_string_lossy().as_ref(), "png" | "jpg" | "jpeg"))
            })
            .collect();
        img_entries.sort_by_key(|e| e.path());

        for entry in &img_entries {
            let img_path = entry.path();
            let stem = img_path.file_stem().unwrap().to_string_lossy().to_string();

            if AUG_SUFFIXES.iter().any(|suf| stem.ends_with(suf)) {
                continue;
            }

            let label_path = train_labels.join(format!("{}.txt", stem));
            if !label_path.exists() {
                continue;
            }

            let label_content = std::fs::read_to_string(&label_path)?;
            let lines: Vec<&str> = label_content.lines().filter(|l| !l.trim().is_empty()).collect();

            if !lines.is_empty() && lines.iter().all(|l| l.starts_with("0 ")) {
                bite_list.push(img_path);
            }
        }

        let total_augs = bite_list.len() as u32;
        let mut aug_done = 0u32;
        let mut aug_count = 0u32;

        for img_path in &bite_list {
            let stem = img_path.file_stem().unwrap().to_string_lossy().to_string();
            let ext = img_path.extension().unwrap().to_string_lossy().to_string();

            let label_path = train_labels.join(format!("{}.txt", stem));
            let label_content = std::fs::read_to_string(&label_path)?;
            let lines: Vec<&str> = label_content.lines().filter(|l| !l.trim().is_empty()).collect();

            let img = match image::open(img_path) {
                Ok(i) => i,
                Err(_) => { aug_done += 1; continue; }
            };

            aug_done += 1;
            let fname = img_path.file_name().unwrap().to_string_lossy();
            progress(aug_done, total_augs, &format!("Flipping horizontal: {}", fname));

            img.fliph().save(train_images.join(format!("{}_hflip.{}", stem, ext)))?;

            let flipped_lines: Vec<String> = lines
                .iter()
                .filter_map(|l| flip_yolo_label_lr(l))
                .collect();
            std::fs::write(train_labels.join(format!("{}_hflip.txt", stem)), flipped_lines.join("\n"))?;
            aug_count += 1;
        }

        log(&format!(
            "Generated {} augmentations (bite hflip only)",
            aug_count
        ));
    }

    // Step 7: Write dataset.yaml
    let yaml_content = format!(
        "# Auto-generated dataset config (YOLO-pose with 4 corner keypoints)\n\
         path: {}\n\
         train: images/train\n\
         val: images/val\n\
         \n\
         # 4 keypoints (corners: TL, TR, BR, BL), each with x,y,visibility (3D)\n\
         kpt_shape: [4, 3]\n\
         \n\
         names:\n\
         \x20 0: bite\n\
         \x20 1: skillbar\n\
         \x20 2: progressbar\n",
        std::fs::canonicalize(data_dir)?.display()
    );
    std::fs::write(data_dir.join("dataset.yaml"), yaml_content)?;
    log("Written dataset.yaml");
    log("Dataset ready.");

    Ok(())
}

/// Recursively copy a directory tree.
fn copy_dir_recursive(src: &Path, dst: &Path) -> anyhow::Result<u64> {
    std::fs::create_dir_all(dst)?;
    let mut count = 0u64;
    for entry in std::fs::read_dir(src)?.flatten() {
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            count += copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path)?;
            count += 1;
        }
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// Training Dialog
// ---------------------------------------------------------------------------

/// ANSI SGR color code → GDK RGBA name.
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
fn insert_ansi(buffer: &gtk4::TextBuffer, text: &str) {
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
                            // SGR sequence — parse color codes
                            if params.is_empty() || params == "0" {
                                current_tag = None; // reset
                            } else {
                                for part in params.split(';') {
                                    if let Ok(code) = part.parse::<u32>() {
                                        if code == 0 {
                                            current_tag = None;
                                        } else if code == 1 {
                                            // bold — keep current color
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
                // OSC or other — consume next char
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
fn poll_console_channel(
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
fn poll_training_channel(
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
fn show_training_complete(parent: &gtk4::Window, result_json: Option<&str>, success: bool) {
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

// ---------------------------------------------------------------------------
// Training metrics plot
// ---------------------------------------------------------------------------

/// Parsed training metrics from YOLO results.csv.
#[derive(Clone, Debug, Default)]
struct TrainingMetrics {
    epochs: Vec<f64>,
    columns: HashMap<String, Vec<f64>>,
}

/// Find the most recently modified `results.csv` under the `runs/` directory.
fn find_latest_results_csv() -> Option<PathBuf> {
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
fn parse_results_csv(path: &Path) -> Option<TrainingMetrics> {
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
enum ChartScale {
    /// Linear scale (default).
    Linear,
    /// Logarithmic scale — for losses tending toward 0.
    /// Values are mapped via log10. Values <= 0 are clamped to a small epsilon.
    Log,
    /// Inverted log scale — for metrics tending toward 1.
    /// Values are mapped via -log10(1 - x). Shows detail near 1.0.
    /// e.g. 0.9 → 1, 0.99 → 2, 0.999 → 3
    InvLog,
}

/// Draw a single chart in the given region of the Cairo context.
fn draw_chart(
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
                    // Use the single value (if any) ± 10%, or [0, 1] if empty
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

        // Y axis label — show the real (unscaled) value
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

    // Restore outer save — fully isolates this chart's state
    let _ = cr.restore();
}

/// Draw all 4 charts on the training plot DrawingArea.
fn draw_training_plot(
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

/// Open the training management dialog as a secondary window.
fn open_training_dialog(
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
// Profiler CNN Training Dialog
// ---------------------------------------------------------------------------

/// Draw the profiler training plot: 1×2 grid with Loss (MSE) and Per-Scalar MAE.
fn draw_profiler_training_plot(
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
fn open_profiler_training_dialog(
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
fn draw_simulation_training_plot(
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
fn draw_ga_training_plot(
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
fn draw_simulation_preview(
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
fn open_simulation_dialog(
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
                                model_path,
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
                        model_path,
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
                                    model_path,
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
                        active: "neural".to_string(),
                        model_path,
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

// ---------------------------------------------------------------------------
// Collection Dialog
// ---------------------------------------------------------------------------

/// Open the training data collection dialog.
///
/// Provides Start/Stop control over the PipeWire capture + evdev mouse
/// listener pipeline. Mouse button 4 (side) captures a "bite" snapshot,
/// mouse button 5 (extra) captures a "skillbar" sequence (6 frames / 10s).
fn open_collect_dialog(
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
                    *flag.lock().unwrap() = true;
                }
            }
        });
    }

    dialog.present();
}

/// Auto-detect an evdev mouse device with BTN_EXTRA capability.
fn find_mouse_device() -> anyhow::Result<PathBuf> {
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
async fn run_collect_gui(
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
            if *flag1.lock().unwrap() {
                break;
            }
            let frame_ref2 = frame_ref.clone();
            match tokio::task::spawn_blocking(move || {
                let result = source.next_frame();
                match result {
                    Ok(frame) => {
                        *frame_ref2.lock().unwrap() = Some(frame);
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
            if *flag2.lock().unwrap() {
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
                    if *flag2.lock().unwrap() {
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
        if *shutdown_flag.lock().unwrap() {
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
                    if *shutdown_flag.lock().unwrap() { break; }

                    let frame = latest_frame.lock().unwrap().clone();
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
                if *shutdown_flag.lock().unwrap() {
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
                let norm = profiler_cursor_to_norm(&st.profiler, &st, wx, wy, da.width() as f64, da.height() as f64);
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
                    let norm = profiler_cursor_to_norm(&st.profiler, &st, wx, wy, da.width() as f64, da.height() as f64);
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
                if let Some(norm) = profiler_cursor_to_norm(&st.profiler, &st, wx, wy, widget_w, widget_h) {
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
        brain_toggle.set_active(cfg_for_brain.brain.active == "neural");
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
        let label = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| cfg.brain.model_path.clone());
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
                let is_active = entry_path.to_string_lossy() == current_model
                    || format!("{}", entry_path.display()) == current_model;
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
                            cfg.brain.model_path = format!("{}", entry_path.display());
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
                            cfg.brain.model_path = model_path.clone();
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
                                let old_path_str = format!("{}", entry_path.display());
                                if let Ok(mut cfg) = crate::config::Config::load(PathBuf::from("config.toml")) {
                                    if cfg.brain.model_path == old_path_str {
                                        cfg.brain.model_path = format!("{}", new_path.display());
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
                    cfg.brain.model_path = model_path.clone();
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
                    "neural".to_string()
                } else {
                    "off".to_string()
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
                                    if *flag2.lock().unwrap() {
                                        let _ = shutdown_watch_tx.send(true);
                                        break;
                                    }
                                }
                            });

                            if let Err(e) = crate::runtime::run_async(
                                config, otx, shutdown_watch_rx, bite_atomic, bar_atomic,
                                profiler_flag, profiler_tx, Some(ho_rx), pipeline_ready,
                                agent_live,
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
                    *flag.lock().unwrap() = true;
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
                    "neural".to_string()
                } else {
                    "off".to_string()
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
                    TrainingMode::Detector => "detector",
                    TrainingMode::Profiler => "profiler",
                    TrainingMode::Agent => "agent",
                }.to_string();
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
            st.annotator_config.profiler_active_scalar = "bar_top".to_string();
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
            st.annotator_config.profiler_active_scalar = "bar_bottom".to_string();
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
            st.annotator_config.profiler_active_scalar = "fish".to_string();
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
                *capture_tx.lock().unwrap() = Some(tx);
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
                *capture_tx.lock().unwrap() = None;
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
                        st.annotator_config.profiler_active_scalar = "bar_top".to_string();
                        st.save_annotator_config();
                        drop(st);
                        scalar_menu_btn.set_label("Bar Top");
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    k if k == GdkKey::_2 => {
                        let mut st = state.borrow_mut();
                        st.profiler.active_scalar = ProfilerScalar::BarBottom;
                        st.annotator_config.profiler_active_scalar = "bar_bottom".to_string();
                        st.save_annotator_config();
                        drop(st);
                        scalar_menu_btn.set_label("Bar Bottom");
                        da.queue_draw();
                        return glib::Propagation::Stop;
                    }
                    k if k == GdkKey::_3 => {
                        let mut st = state.borrow_mut();
                        st.profiler.active_scalar = ProfilerScalar::Fish;
                        st.annotator_config.profiler_active_scalar = "fish".to_string();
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
                flag.lock().unwrap().clone_from(&true);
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

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

fn draw_annotator(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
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

fn draw_profiler(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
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
fn draw_agent_page(cr: &cairo::Context, width: f64, height: f64, state: &AnnotatorState) {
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
        ("Weight file", brain_cfg.model_path.clone()),
        ("Active brain", brain_cfg.active.clone()),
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
