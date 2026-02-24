//! Internal state for the annotator UI.

use std::path::{Path, PathBuf};

use super::profiler::ProfilerState;
use super::types::*;
use super::utils::*;

/// Internal state for the annotator UI.
pub(super) struct AnnotatorState {
    pub images: Vec<PathBuf>,
    pub current_index: usize,
    pub annotations: Vec<Annotation>,
    pub dragging: Option<DragMode>,
    pub modified: bool,
    pub img_width: u32,
    pub img_height: u32,
    /// Cached pixbuf-like data for current image.
    pub current_surface: Option<cairo::ImageSurface>,
    /// Data directory root (parent of images/, labels_raw/, labels/).
    pub data_dir: PathBuf,
    /// Zoom level (1.0 = fit-to-window, >1.0 = zoomed in).
    pub zoom: f64,
    /// Pan offset in widget coords (applied after zoom).
    pub pan_x: f64,
    pub pan_y: f64,
    /// In-memory clipboard for copy/paste of annotations between images.
    pub clipboard: Vec<Annotation>,
    /// Active training mode (Detector / Profiler / Agent).
    pub training_mode: TrainingMode,
    /// Profiler workflow state (bar-analysis labeling).
    pub profiler: ProfilerState,
    /// Persistent annotator settings (training params, mode).
    pub annotator_config: crate::config::AnnotatorConfig,
    /// Whether the human is currently pressing in the Agent fish area.
    pub agent_pressing: bool,
    /// Whether the pipeline is loading (PipeWire + models initializing).
    pub pipeline_loading: bool,
    /// Whether the pipeline is fully running (for Agent click-to-fish).
    pub pipeline_running: bool,
    /// Live data snapshot from the runtime (updated by glib timer).
    pub live_data: crate::brain::AgentLiveData,
}

// ---------------------------------------------------------------------------
// AnnotatorState methods
// ---------------------------------------------------------------------------

impl AnnotatorState {
    /// Get the full view transform: (effective_scale, offset_x, offset_y).
    /// This combines fit-to-window base scale, zoom, and pan.
    pub(super) fn view_transform(&self, widget_w: f64, widget_h: f64) -> (f64, f64, f64) {
        let bs = base_scale(self.img_width, self.img_height, widget_w, widget_h);
        let scale = bs * self.zoom;
        // Center the image, then apply pan
        let ox = (widget_w - self.img_width as f64 * scale) / 2.0 + self.pan_x;
        let oy = (widget_h - self.img_height as f64 * scale) / 2.0 + self.pan_y;
        (scale, ox, oy)
    }

    /// Convert widget coords to image pixel coords.
    pub(super) fn widget_to_image(&self, wx: f64, wy: f64, widget_w: f64, widget_h: f64) -> (f64, f64) {
        let (scale, ox, oy) = self.view_transform(widget_w, widget_h);
        ((wx - ox) / scale, (wy - oy) / scale)
    }

    /// Convert image pixel coords to widget coords.
    pub(super) fn image_to_widget(&self, ix: f64, iy: f64, widget_w: f64, widget_h: f64) -> (f64, f64) {
        let (scale, ox, oy) = self.view_transform(widget_w, widget_h);
        (ox + ix * scale, oy + iy * scale)
    }

    /// Zoom centered on a widget point.
    pub(super) fn zoom_at(&mut self, widget_x: f64, widget_y: f64, widget_w: f64, widget_h: f64, factor: f64) {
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

    pub(super) fn new(data_dir: PathBuf) -> Self {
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

        let training_mode = TrainingMode::from_annotator_mode(annotator_config.mode);

        let mut profiler = ProfilerState::new(profiler_dir);
        profiler.active_scalar = annotator_config.profiler_active_scalar;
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
    pub(super) fn save_annotator_config(&self) {
        if let Ok(mut cfg) = crate::config::Config::load("config.toml") {
            cfg.annotator = self.annotator_config.clone();
            let _ = cfg.save("config.toml");
        }
    }

    /// Rescan the images directories, preserving the current image position if possible.
    pub(super) fn refresh_images(&mut self) {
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

    pub(super) fn current_image(&self) -> Option<&Path> {
        self.images.get(self.current_index).map(|p| p.as_path())
    }

    pub(super) fn load_current(&mut self) {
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

    pub(super) fn save_current(&mut self) {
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
    /// E.g., "bite_001_f001.png" -> "bite", "skillbar_003_f002.png" -> "skillbar".
    pub(super) fn image_tag(path: &Path) -> &str {
        let name = path.file_stem().unwrap_or_default().to_str().unwrap_or("");
        name.split('_').next().unwrap_or(name)
    }

    /// Navigate to the first image of the next tag group (PageDown).
    pub(super) fn navigate_next_tag(&mut self) {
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
    pub(super) fn navigate_prev_tag(&mut self) {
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
    pub(super) fn navigate_to(&mut self, target: usize) {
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

    pub(super) fn navigate(&mut self, delta: isize) {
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
    pub(super) fn delete_current(&mut self) {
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

    pub(super) fn reviewed_count(&self) -> usize {
        // Count images that have a JSON sidecar
        self.images
            .iter()
            .filter(|p| json_path_for_image(&self.data_dir, p).exists())
            .count()
    }

    pub(super) fn status_text(&self) -> String {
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
    pub(super) fn find_corner_at(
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
                    if best.map_or(true, |(_, _, d)| dist < d) {
                        best = Some((ai, ci, dist));
                    }
                }
            }
        }
        best.map(|(ai, ci, _)| (ai, ci))
    }

    /// Find which annotation contains the given image point (for right-click class cycling).
    pub(super) fn find_annotation_at(&self, img_x: f64, img_y: f64) -> Option<usize> {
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
    pub(super) fn find_edge_at(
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
                    if best.map_or(true, |(_, _, d)| dist < d) {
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
    pub(super) fn add_box_at(&mut self, img_x: f64, img_y: f64, widget_w: f64, widget_h: f64) {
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
