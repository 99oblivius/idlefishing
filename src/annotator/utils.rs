//! Utility functions for the annotator module: I/O, geometry, dataset preparation.

use std::path::{Path, PathBuf};

use super::types::{Annotation, LabelSidecar, AUG_SUFFIXES};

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
pub(super) fn find_python() -> PathBuf {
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

pub(super) fn labels_raw_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("labels_raw")
}

pub(super) fn labels_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("labels")
}

pub(super) fn json_path_for_image(data_dir: &Path, image_path: &Path) -> PathBuf {
    let stem = image_path.file_stem().unwrap_or_default();
    labels_raw_dir(data_dir).join(format!("{}.json", stem.to_string_lossy()))
}

pub(super) fn yolo_path_for_image(data_dir: &Path, image_path: &Path) -> PathBuf {
    let stem = image_path.file_stem().unwrap_or_default();
    labels_dir(data_dir).join(format!("{}.txt", stem.to_string_lossy()))
}

pub(super) fn load_annotations(data_dir: &Path, image_path: &Path) -> Vec<Annotation> {
    let json_path = json_path_for_image(data_dir, image_path);
    if let Ok(data) = std::fs::read_to_string(&json_path) {
        if let Ok(sidecar) = serde_json::from_str::<LabelSidecar>(&data) {
            return sidecar.annotations;
        }
    }
    Vec::new()
}

pub(super) fn save_annotations(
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
pub(super) fn load_image_surface(path: &Path) -> Option<(cairo::ImageSurface, u32, u32)> {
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
pub(super) fn base_scale(img_w: u32, img_h: u32, widget_w: f64, widget_h: f64) -> f64 {
    (widget_w / img_w as f64).min(widget_h / img_h as f64)
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Check if 4 corners are in counter-clockwise order using the signed area (shoelace formula).
/// Returns true if CCW, false if clockwise or degenerate.
pub(super) fn is_ccw(corners: &[[f64; 2]; 4]) -> bool {
    let mut sum = 0.0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        sum += (corners[j][0] - corners[i][0]) * (corners[j][1] + corners[i][1]);
    }
    sum < 0.0 // negative = counter-clockwise in screen coords (Y-down)
}

/// Count annotations with non-CCW vertices across all images.
pub(super) fn count_non_ccw_annotations(data_dir: &Path, images: &[PathBuf]) -> usize {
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
pub(super) fn point_to_segment_dist(px: f64, py: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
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
pub(super) fn point_in_quad(px: f64, py: f64, corners: &[[f64; 2]; 4]) -> bool {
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

pub(super) fn prepare_dataset(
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
                            let Some(fname) = p.file_name() else { continue };
                            let dest = images_dir.join(fname);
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
                        let Some(fname) = p.file_name() else { continue };
                        let dest = labels_dir.join(fname);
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

    // Step 2: Convert labels_raw/*.json -> labels/*.txt (YOLO-pose format).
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

            let stem = json_path.file_stem().unwrap_or_default().to_string_lossy();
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
            let stem = img.file_stem().unwrap_or_default().to_string_lossy();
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
            let Some(name) = img_path.file_name() else { anyhow::bail!("path has no file name: {}", img_path.display()) };
            let stem = img_path.file_stem().unwrap_or_default().to_string_lossy();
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
    // No negative augmentation -- online Ultralytics augments handle variance.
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
            let stem = img_path.file_stem().unwrap_or_default().to_string_lossy().to_string();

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
            let stem = img_path.file_stem().unwrap_or_default().to_string_lossy().to_string();
            let ext = img_path.extension().unwrap_or_default().to_string_lossy().to_string();

            let label_path = train_labels.join(format!("{}.txt", stem));
            let label_content = std::fs::read_to_string(&label_path)?;
            let lines: Vec<&str> = label_content.lines().filter(|l| !l.trim().is_empty()).collect();

            let img = match image::open(img_path) {
                Ok(i) => i,
                Err(_) => { aug_done += 1; continue; }
            };

            aug_done += 1;
            let fname = img_path.file_name().unwrap_or_default().to_string_lossy();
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
pub(super) fn copy_dir_recursive(src: &Path, dst: &Path) -> anyhow::Result<u64> {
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
