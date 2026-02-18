//! GTK4 annotation corrector for training data.
//!
//! Opens a window showing captured training images with draggable bounding-box
//! corners. Exports corrected labels as both JSON sidecars and YOLO `.txt` files.

use gtk4::glib;
use gtk4::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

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
        return;
    }

    // Compute Y range in scaled domain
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
        if lo >= hi {
            lo = to_scale(0.01);
            hi = to_scale(if scale == ChartScale::InvLog { 0.99 } else { 1.0 });
        }
        // For log scale, clamp to nearest magnitude (integer powers of 10)
        if scale == ChartScale::Log {
            lo = lo.floor();
            hi = hi.ceil();
        } else {
            let pad = (hi - lo) * 0.05;
            lo -= pad;
            hi += pad;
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
            imgsz_spin.set_value(640.0);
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
            epochs_spin.set_value(2000.0);
            epochs_spin.set_digits(0);
            epochs_box.append(&epochs_label);
            epochs_box.append(&epochs_spin);
            vbox.append(&epochs_box);

            // Patience selector
            let patience_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            patience_box.set_margin_top(4);
            let patience_label = gtk4::Label::new(Some("Early stop patience:"));
            let patience_spin = gtk4::SpinButton::with_range(10.0, 500.0, 10.0);
            patience_spin.set_value(50.0);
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
            start_btn.connect_clicked(move |_| {
                let imgsz = imgsz_spin.value() as u32;
                let epochs = epochs_spin.value() as u32;
                let patience = patience_spin.value() as u32;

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

    // Load first image
    state.borrow_mut().load_current();

    // Main vertical box
    let vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 0);

    // Drawing area (fills most of window)
    let drawing_area = gtk4::DrawingArea::new();
    drawing_area.set_vexpand(true);
    drawing_area.set_hexpand(true);

    // Draw callback
    {
        let state = Rc::clone(&state);
        drawing_area.set_draw_func(move |_area, cr, width, height| {
            draw_annotator(cr, width as f64, height as f64, &state.borrow());
        });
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
        cursor_ctrl.connect_motion(move |_ctrl, wx, wy| {
            *cursor_pos.borrow_mut() = (wx, wy);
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

    vbox.append(&drawing_area);

    // --- Management toolbar ---
    let toolbar = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    toolbar.set_margin_start(8);
    toolbar.set_margin_end(8);
    toolbar.set_margin_top(4);
    toolbar.set_margin_bottom(2);

    let run_btn = gtk4::ToggleButton::with_label("Run");
    run_btn.set_tooltip_text(Some("Start/stop the capture + vision + controller pipeline"));
    let overlay_btn = gtk4::ToggleButton::with_label("Overlay");
    overlay_btn.set_tooltip_text(Some("Show/hide the debug overlay window (requires Run)"));
    overlay_btn.set_sensitive(false); // Only available when Run is active
    let training_btn = gtk4::Button::with_label("Training...");
    let collect_btn = gtk4::Button::with_label("Collect...");
    collect_btn.set_tooltip_text(Some("Capture training data with mouse triggers"));

    let close_app_btn = gtk4::Button::with_label("Quit");
    close_app_btn.set_tooltip_text(Some("Close the application"));

    // CCW warning label (bright orange, centered)
    let ccw_label = gtk4::Label::new(None);
    ccw_label.set_hexpand(true);
    ccw_label.set_halign(gtk4::Align::Center);
    ccw_label.set_markup("<span foreground='#FF8C00' weight='bold'></span>");

    toolbar.append(&run_btn);
    toolbar.append(&overlay_btn);
    toolbar.append(&collect_btn);
    toolbar.append(&training_btn);
    toolbar.append(&ccw_label);
    toolbar.append(&close_app_btn);
    vbox.append(&toolbar);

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

    // Run toggle: start/stop capture + vision + controller pipeline
    {
        let pipeline_thread_ref = Rc::clone(&pipeline_thread);
        let pipeline_shutdown_ref = Rc::clone(&pipeline_shutdown);
        let overlay_rx_ref = Rc::clone(&overlay_rx);
        let overlay_btn = overlay_btn.clone();
        let overlay_window_ref = Rc::clone(&overlay_window);
        run_btn.connect_toggled(move |btn| {
            if btn.is_active() {
                btn.set_label("Stop");
                let flag = Arc::new(Mutex::new(false));
                *pipeline_shutdown_ref.borrow_mut() = Some(flag.clone());

                let (otx, orx) = async_channel::bounded::<crate::overlay::OverlayState>(4);
                *overlay_rx_ref.borrow_mut() = Some(orx);
                overlay_btn.set_sensitive(true);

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
                            let config = crate::config::Config::load(PathBuf::from("config.toml"))
                                .unwrap_or_default();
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
                                config, otx, shutdown_watch_rx,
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
                // Turn off overlay if it's on
                if overlay_btn.is_active() {
                    overlay_btn.set_active(false);
                }
                overlay_btn.set_sensitive(false);
                *overlay_rx_ref.borrow_mut() = None;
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
        overlay_btn.connect_toggled(move |btn| {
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

    // (Training + Collection dialog buttons are wired up after update_ui is defined below)

    // --- Bottom bar ---
    let bottom_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
    bottom_bar.set_margin_start(8);
    bottom_bar.set_margin_end(8);
    bottom_bar.set_margin_top(4);
    bottom_bar.set_margin_bottom(4);

    let prev_btn = gtk4::Button::with_label("\u{2190} Prev");
    let status_label = gtk4::Label::new(Some(&state.borrow().status_text()));
    status_label.set_hexpand(true);
    let next_btn = gtk4::Button::with_label("Next \u{2192}");
    let clear_btn = gtk4::Button::with_label("Clear");
    clear_btn.set_tooltip_text(Some("Remove all annotations from current image"));
    let delete_img_btn = gtk4::Button::with_label("Delete Image");
    delete_img_btn.set_tooltip_text(Some("Permanently delete this image and its labels (Shift+Delete)"));
    let save_btn = gtk4::Button::with_label("Save");

    // Filename label
    let filename_label = gtk4::Label::new(None);
    {
        let st = state.borrow();
        if let Some(p) = st.current_image() {
            filename_label.set_text(
                &p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy(),
            );
        }
    }

    bottom_bar.append(&prev_btn);
    bottom_bar.append(&status_label);
    bottom_bar.append(&filename_label);
    bottom_bar.append(&next_btn);
    bottom_bar.append(&clear_btn);
    bottom_bar.append(&delete_img_btn);
    bottom_bar.append(&save_btn);
    vbox.append(&bottom_bar);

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
        let filename_label = filename_label.clone();
        let ccw_label = ccw_label.clone();
        move || {
            let st = state.borrow();
            status_label.set_text(&st.status_text());
            if let Some(p) = st.current_image() {
                filename_label.set_text(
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
            da.queue_draw();
        }
    };

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        prev_btn.connect_clicked(move |_| {
            state.borrow_mut().navigate(-1);
            update_ui();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        next_btn.connect_clicked(move |_| {
            state.borrow_mut().navigate(1);
            update_ui();
        });
    }

    {
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        clear_btn.connect_clicked(move |_| {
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
        delete_img_btn.connect_clicked(move |_| {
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
        save_btn.connect_clicked(move |_| {
            state.borrow_mut().save_current();
            update_ui();
        });
    }

    // Training dialog button (needs update_ui for refresh after split)
    {
        let window_ref = window.clone();
        let data_dir = state.borrow().data_dir.clone();
        let state = Rc::clone(&state);
        let update_ui = update_ui.clone();
        training_btn.connect_clicked(move |_| {
            open_training_dialog(&window_ref, &data_dir, Rc::clone(&state), update_ui.clone());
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
        key_ctrl.connect_key_pressed(move |_ctrl, key, _code, modifiers| {
            use gtk4::gdk::Key as GdkKey;
            use gtk4::gdk::ModifierType;

            match key {
                k if k == GdkKey::Left => {
                    state.borrow_mut().navigate(-1);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Right => {
                    state.borrow_mut().navigate(1);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::s && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    state.borrow_mut().save_current();
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::c && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    // Copy current annotations to in-memory clipboard
                    let st = state.borrow();
                    let copied = st.annotations.clone();
                    let count = copied.len();
                    drop(st);
                    state.borrow_mut().clipboard = copied;
                    tracing::info!("Copied {} annotation(s) to clipboard", count);
                    glib::Propagation::Stop
                }
                k if k == GdkKey::v && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    // Paste clipboard annotations onto current image (append)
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
                    glib::Propagation::Stop
                }
                k if k == GdkKey::q && modifiers.contains(ModifierType::CONTROL_MASK) => {
                    // Close via the window which triggers connect_close_request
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
                    // Reset zoom and pan
                    let mut st = state.borrow_mut();
                    st.zoom = 1.0;
                    st.pan_x = 0.0;
                    st.pan_y = 0.0;
                    drop(st);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::n => {
                    // Add new box at center of current view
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
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Delete && modifiers.contains(ModifierType::SHIFT_MASK) => {
                    // Shift+Delete: permanently delete image and labels
                    state.borrow_mut().delete_current();
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Delete || k == GdkKey::BackSpace => {
                    // Delete all annotations on current image
                    let mut st = state.borrow_mut();
                    if !st.annotations.is_empty() {
                        st.annotations.clear();
                        st.modified = true;
                        drop(st);
                        update_ui();
                    }
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Home => {
                    state.borrow_mut().navigate_to(0);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::End => {
                    let last = state.borrow().images.len().saturating_sub(1);
                    state.borrow_mut().navigate_to(last);
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Page_Up => {
                    state.borrow_mut().navigate_prev_tag();
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::Page_Down => {
                    state.borrow_mut().navigate_next_tag();
                    update_ui();
                    glib::Propagation::Stop
                }
                k if k == GdkKey::F5 => {
                    // Refresh image list (rescan directories)
                    state.borrow_mut().refresh_images();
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
