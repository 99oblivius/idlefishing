//! YOLO object detector using ONNX Runtime with optional CUDA acceleration.

use anyhow::{anyhow, Result};
use image::RgbImage;
use nalgebra::Point2;
use ndarray_017 as ndarray17;

use super::bite::BiteDetection;
use super::shapes::{BarPair, Quadrilateral};

/// Detection classes corresponding to YOLO model output
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionClass {
    Bite = 0,
    SkillBar = 1,
    ProgressBar = 2,
}

impl TryFrom<u8> for DetectionClass {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(DetectionClass::Bite),
            1 => Ok(DetectionClass::SkillBar),
            2 => Ok(DetectionClass::ProgressBar),
            _ => Err(anyhow!("Invalid detection class: {}", value)),
        }
    }
}

/// Single YOLO-pose detection with bounding box and corner keypoints.
#[derive(Debug, Clone)]
pub struct Detection {
    /// Bounding box: [center_x, center_y, width, height] in pixels
    pub bbox: [f32; 4],
    pub confidence: f32,
    pub class: DetectionClass,
    /// 4 corner keypoints in pixel coords: [(x, y, visibility); 4]
    /// Order: TL, TR, BR, BL.  Empty if model has no keypoint head.
    pub keypoints: Vec<(f32, f32, f32)>,
}

/// Combined detection result from YOLO inference
#[derive(Debug, Clone)]
pub struct DetectionResult {
    pub bite: Option<BiteDetection>,
    pub bar_pair: Option<BarPair>,
}

impl Default for DetectionResult {
    fn default() -> Self {
        Self {
            bite: None,
            bar_pair: None,
        }
    }
}

/// YOLO object detector using ONNX runtime
pub struct YoloDetector {
    session: ort::session::Session,
    input_size: u32,
    confidence_threshold: f32,
    /// Per-class confidence override for bite detections.
    bite_confidence: f32,
    /// Per-class confidence override for bar (skill + progress) detections.
    bar_confidence: f32,
    /// Whether CUDA execution provider was loaded successfully.
    pub cuda_active: bool,
    /// Duration of the last inference call in milliseconds.
    pub last_inference_ms: f32,
}

impl YoloDetector {
    /// Load YOLO model from ONNX file
    ///
    /// Returns Ok(None) if file doesn't exist (graceful fallback),
    /// Ok(Some(detector)) if loaded successfully,
    /// Err on actual failures
    pub fn load(path: &str, input_size: u32, confidence: f32, bite_confidence: Option<f32>, bar_confidence: Option<f32>) -> Result<Option<Self>> {
        if !std::path::Path::new(path).exists() {
            return Ok(None);
        }

        let builder = ort::session::Session::builder()?;

        // Build CUDA EP with cuDNN + performance opts enabled.
        // - Exhaustive conv search: benchmarks all cuDNN kernels (default)
        // - TF32: reduced-precision matmul on Ampere+ GPUs (~2x throughput)
        // - NHWC: preferred layout for Tensor Cores
        // - Conv bias fusion: fuses Conv + Bias into one kernel
        // - CUDA graphs: reduces launch overhead (safe with fixed YOLO input size)
        use ort::execution_providers::cuda::ConvAlgorithmSearch;
        let cuda_ep = ort::execution_providers::CUDAExecutionProvider::default()
            .with_conv_algorithm_search(ConvAlgorithmSearch::Exhaustive)
            .with_tf32(true)
            .with_prefer_nhwc(true)
            .with_fuse_conv_bias(true)
            .build();

        // CUDA execution provider is required - no CPU fallback
        let (session, cuda_active) = match builder
            .clone()
            .with_execution_providers([cuda_ep])?
            .commit_from_file(path)
        {
            Ok(s) => {
                tracing::info!(
                    "ONNX Runtime: CUDA EP active (cuDNN 9, Exhaustive search, TF32, NHWC)"
                );
                (s, true)
            }
            Err(e) => {
                anyhow::bail!("CUDA EP required but unavailable: {:#}. GPU acceleration is required.", e);
            }
        };

        // Read actual input size from ONNX model metadata instead of trusting config.
        // Models exported with dynamic=False have fixed [1, 3, H, W] input shape.
        let model_input_size = {
            let inputs = session.inputs();
            if let Some(input) = inputs.first() {
                if let ort::value::ValueType::Tensor { shape, .. } = input.dtype() {
                    let dims: Vec<i64> = shape.iter().copied().collect();
                    // Expected: [1, 3, H, W] where H == W for YOLO
                    if dims.len() == 4 && dims[2] > 0 && dims[2] == dims[3] {
                        let model_sz = dims[2] as u32;
                        if model_sz != input_size {
                            tracing::warn!(
                                "ONNX model input size ({0}x{0}) differs from config ({1}x{1}); using model's size",
                                model_sz, input_size
                            );
                        }
                        model_sz
                    } else {
                        tracing::warn!("Unexpected ONNX input shape {:?}; falling back to config size {}", dims, input_size);
                        input_size
                    }
                } else {
                    input_size
                }
            } else {
                input_size
            }
        };

        Ok(Some(Self {
            session,
            input_size: model_input_size,
            confidence_threshold: confidence,
            bite_confidence: bite_confidence.unwrap_or(confidence),
            bar_confidence: bar_confidence.unwrap_or(confidence),
            cuda_active,
            last_inference_ms: 0.0,
        }))
    }

    pub fn set_bite_confidence(&mut self, threshold: f32) {
        self.bite_confidence = threshold;
    }

    pub fn set_bar_confidence(&mut self, threshold: f32) {
        self.bar_confidence = threshold;
    }

    /// Run full detection pipeline on a frame
    pub fn detect(&mut self, frame: &RgbImage) -> Result<DetectionResult> {
        let orig_width = frame.width();
        let orig_height = frame.height();

        // Preprocess: resize, normalize, convert to NCHW
        let input_tensor = self.preprocess(frame);

        // Run inference and extract output data (copy to owned array to release session borrow)
        let infer_start = std::time::Instant::now();
        let (rows, cols, owned_data) = {
            let input_value = ort::value::Tensor::from_array(input_tensor)?;
            let outputs = self.session.run(ort::inputs![input_value])?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;

            // Output shape: [1, 4+classes+kpts*3, N] — e.g. [1, 19, N] for pose, [1, 7, N] for detect
            if shape.len() != 3 || shape[0] != 1 {
                anyhow::bail!("Unexpected YOLO output shape: {:?}", &shape[..]);
            }
            (shape[1] as usize, shape[2] as usize, data.to_vec())
        };
        self.last_inference_ms = infer_start.elapsed().as_secs_f32() * 1000.0;

        // Create a 2D view [rows, N] from owned data
        let output_2d = ndarray17::ArrayView2::from_shape((rows, cols), &owned_data)
            .map_err(|e| anyhow!("Failed to reshape output: {}", e))?;

        // Postprocess: parse detections, apply NMS
        let detections = self.postprocess(&output_2d, orig_width, orig_height);

        // Convert to structured result
        Ok(Self::to_detection_result(&detections))
    }

    /// Preprocess frame: letterbox resize, normalize to [0,1], convert to NCHW
    fn preprocess(&self, frame: &RgbImage) -> ndarray17::Array4<f32> {
        let orig_w = frame.width() as f32;
        let orig_h = frame.height() as f32;
        let input_size_f = self.input_size as f32;

        // Calculate letterbox scaling
        let scale = (input_size_f / orig_w).min(input_size_f / orig_h);
        let new_w = (orig_w * scale) as u32;
        let new_h = (orig_h * scale) as u32;

        // Resize image (Nearest is fastest, fine for UI element detection)
        let resized = image::imageops::resize(
            frame,
            new_w,
            new_h,
            image::imageops::FilterType::Nearest,
        );

        // Calculate padding
        let pad_x = (self.input_size - new_w) / 2;
        let pad_y = (self.input_size - new_h) / 2;
        let sz = self.input_size as usize;

        // Build NCHW tensor directly — fill with gray (114/255), then overwrite
        // the resized region. Avoids creating an intermediate padded image.
        let gray_val = 114.0 / 255.0;
        let mut input = ndarray17::Array4::<f32>::from_elem((1, 3, sz, sz), gray_val);
        let raw = resized.as_raw();
        let rw = new_w as usize;

        for y in 0..new_h as usize {
            let row_offset = y * rw * 3;
            let out_y = y + pad_y as usize;
            for x in 0..rw {
                let si = row_offset + x * 3;
                let out_x = x + pad_x as usize;
                input[[0, 0, out_y, out_x]] = raw[si] as f32 / 255.0;
                input[[0, 1, out_y, out_x]] = raw[si + 1] as f32 / 255.0;
                input[[0, 2, out_y, out_x]] = raw[si + 2] as f32 / 255.0;
            }
        }

        input
    }

    /// Postprocess YOLO-pose output: parse detections with keypoints, apply
    /// confidence threshold, scale coords back to original image space, run NMS.
    ///
    /// Output layout: `[rows, N]` where rows = 4 (bbox) + num_classes + num_kpts*3.
    /// For our model: 4 + 3 + 4*3 = 19 rows (pose), or 4 + 3 = 7 rows (detection-only).
    fn postprocess(
        &self,
        output: &ndarray17::ArrayView2<f32>,
        orig_width: u32,
        orig_height: u32,
    ) -> Vec<Detection> {
        let num_classes = 3;
        let total_rows = output.shape()[0];
        let num_predictions = output.shape()[1];

        // Determine how many keypoints the model outputs.
        // rows = 4 (bbox) + num_classes + num_kpts * 3
        let kpt_rows = total_rows.saturating_sub(4 + num_classes);
        let num_kpts = kpt_rows / 3;
        let has_keypoints = num_kpts == 4 && kpt_rows == 12;

        if has_keypoints {
            tracing::debug!("YOLO-pose output: {} rows, {} kpts, {} predictions",
                total_rows, num_kpts, num_predictions);
        }

        // Calculate letterbox parameters for coordinate scaling
        let input_size_f = self.input_size as f32;
        let scale = (input_size_f / orig_width as f32).min(input_size_f / orig_height as f32);
        let new_w = orig_width as f32 * scale;
        let new_h = orig_height as f32 * scale;
        let pad_x = (input_size_f - new_w) / 2.0;
        let pad_y = (input_size_f - new_h) / 2.0;

        let mut detections = Vec::new();

        // Parse each prediction
        for i in 0..num_predictions {
            // Extract bbox coordinates (in input space)
            let cx = output[[0, i]];
            let cy = output[[1, i]];
            let w = output[[2, i]];
            let h = output[[3, i]];

            // Extract class scores
            let mut max_score = 0.0f32;
            let mut max_class = 0u8;
            for c in 0..num_classes {
                let score = output[[4 + c, i]];
                if score > max_score {
                    max_score = score;
                    max_class = c as u8;
                }
            }

            // Apply per-class confidence threshold
            let class_threshold = match max_class {
                0 => self.bite_confidence,     // Bite
                1 | 2 => self.bar_confidence,  // SkillBar, ProgressBar
                _ => self.confidence_threshold,
            };
            if max_score < class_threshold {
                continue;
            }

            // Scale bbox back to original image space
            let orig_cx = ((cx - pad_x) / scale).clamp(0.0, orig_width as f32);
            let orig_cy = ((cy - pad_y) / scale).clamp(0.0, orig_height as f32);
            let orig_w = w / scale;
            let orig_h = h / scale;

            // Extract and scale keypoints
            let keypoints = if has_keypoints {
                let kpt_base = 4 + num_classes; // row index where keypoints start
                (0..num_kpts)
                    .map(|k| {
                        let kx = output[[kpt_base + k * 3, i]];
                        let ky = output[[kpt_base + k * 3 + 1, i]];
                        let kv = output[[kpt_base + k * 3 + 2, i]];
                        // Scale keypoint coords from input space to original image space
                        let ox = (kx - pad_x) / scale;
                        let oy = (ky - pad_y) / scale;
                        (ox, oy, kv)
                    })
                    .collect()
            } else {
                Vec::new()
            };

            if let Ok(class) = DetectionClass::try_from(max_class) {
                detections.push(Detection {
                    bbox: [orig_cx, orig_cy, orig_w, orig_h],
                    confidence: max_score,
                    class,
                    keypoints,
                });
            }
        }

        // Apply non-maximum suppression
        Self::nms(&mut detections, 0.45);

        detections
    }

    /// Non-maximum suppression by IoU
    fn nms(detections: &mut Vec<Detection>, iou_threshold: f32) {
        // Sort by confidence (descending)
        detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());

        let mut keep = vec![true; detections.len()];

        for i in 0..detections.len() {
            if !keep[i] {
                continue;
            }

            for j in (i + 1)..detections.len() {
                if !keep[j] {
                    continue;
                }

                // Only suppress detections of the same class
                if detections[i].class != detections[j].class {
                    continue;
                }

                let iou = Self::calculate_iou(&detections[i].bbox, &detections[j].bbox);
                if iou > iou_threshold {
                    keep[j] = false;
                }
            }
        }

        // Filter out suppressed detections
        let mut i = 0;
        detections.retain(|_| {
            let keep_this = keep[i];
            i += 1;
            keep_this
        });
    }

    /// Calculate IoU between two bounding boxes in [cx, cy, w, h] format
    fn calculate_iou(bbox1: &[f32; 4], bbox2: &[f32; 4]) -> f32 {
        let [cx1, cy1, w1, h1] = *bbox1;
        let [cx2, cy2, w2, h2] = *bbox2;

        // Convert to [x1, y1, x2, y2] format
        let x1_min = cx1 - w1 / 2.0;
        let y1_min = cy1 - h1 / 2.0;
        let x1_max = cx1 + w1 / 2.0;
        let y1_max = cy1 + h1 / 2.0;

        let x2_min = cx2 - w2 / 2.0;
        let y2_min = cy2 - h2 / 2.0;
        let x2_max = cx2 + w2 / 2.0;
        let y2_max = cy2 + h2 / 2.0;

        // Calculate intersection
        let inter_x_min = x1_min.max(x2_min);
        let inter_y_min = y1_min.max(y2_min);
        let inter_x_max = x1_max.min(x2_max);
        let inter_y_max = y1_max.min(y2_max);

        let inter_w = (inter_x_max - inter_x_min).max(0.0);
        let inter_h = (inter_y_max - inter_y_min).max(0.0);
        let inter_area = inter_w * inter_h;

        // Calculate union
        let area1 = w1 * h1;
        let area2 = w2 * h2;
        let union_area = area1 + area2 - inter_area;

        if union_area > 0.0 {
            inter_area / union_area
        } else {
            0.0
        }
    }

    /// Convert raw detections to structured result.
    ///
    /// Uses corner keypoints for Quadrilateral geometry when available (pose model),
    /// falls back to axis-aligned bounding box otherwise (detection-only model).
    fn to_detection_result(detections: &[Detection]) -> DetectionResult {
        let mut result = DetectionResult::default();

        // Find best bite detection
        let best_bite = detections
            .iter()
            .filter(|d| d.class == DetectionClass::Bite)
            .max_by(|a, b| a.confidence.partial_cmp(&b.confidence).unwrap());

        if let Some(bite) = best_bite {
            let [cx, cy, w, h] = bite.bbox;
            result.bite = Some(BiteDetection {
                confidence: bite.confidence,
                center_x: cx as u32,
                center_y: cy as u32,
                radius: ((w.max(h)) / 2.0) as u32,
            });
        }

        // Find best skill bar and progress bar
        let best_skill = detections
            .iter()
            .filter(|d| d.class == DetectionClass::SkillBar)
            .max_by(|a, b| a.confidence.partial_cmp(&b.confidence).unwrap());

        let best_progress = detections
            .iter()
            .filter(|d| d.class == DetectionClass::ProgressBar)
            .max_by(|a, b| a.confidence.partial_cmp(&b.confidence).unwrap());

        if let (Some(skill), Some(progress)) = (best_skill, best_progress) {
            result.bar_pair = Some(BarPair {
                skill_bar: Self::detection_to_quad(skill),
                progress_bar: Self::detection_to_quad(progress),
                skill_confidence: Some(skill.confidence),
                progress_confidence: Some(progress.confidence),
            });
        }

        result
    }

    /// Convert a detection to a Quadrilateral.
    ///
    /// If the detection has 4 corner keypoints (pose model), uses those directly
    /// for an oriented/distorted quadrilateral.  Otherwise falls back to an
    /// axis-aligned rectangle from the bounding box.
    fn detection_to_quad(det: &Detection) -> Quadrilateral {
        if det.keypoints.len() == 4 {
            // Use keypoint corners: TL, TR, BR, BL
            let corners = [
                Point2::new(det.keypoints[0].0, det.keypoints[0].1),
                Point2::new(det.keypoints[1].0, det.keypoints[1].1),
                Point2::new(det.keypoints[2].0, det.keypoints[2].1),
                Point2::new(det.keypoints[3].0, det.keypoints[3].1),
            ];

            // Compute area via shoelace formula
            let area = 0.5
                * ((corners[0].x * corners[1].y - corners[1].x * corners[0].y)
                    + (corners[1].x * corners[2].y - corners[2].x * corners[1].y)
                    + (corners[2].x * corners[3].y - corners[3].x * corners[2].y)
                    + (corners[3].x * corners[0].y - corners[0].x * corners[3].y))
                    .abs();

            // Approximate aspect ratio from edge lengths
            let top = ((corners[1].x - corners[0].x).powi(2)
                + (corners[1].y - corners[0].y).powi(2))
            .sqrt();
            let left = ((corners[3].x - corners[0].x).powi(2)
                + (corners[3].y - corners[0].y).powi(2))
            .sqrt();
            let short = top.min(left).max(1.0);
            let long = top.max(left);

            Quadrilateral {
                corners,
                area,
                aspect_ratio: long / short,
            }
        } else {
            // Fallback: axis-aligned bbox
            let [cx, cy, w, h] = det.bbox;
            let half_w = w / 2.0;
            let half_h = h / 2.0;

            Quadrilateral {
                corners: [
                    Point2::new(cx - half_w, cy - half_h),
                    Point2::new(cx + half_w, cy - half_h),
                    Point2::new(cx + half_w, cy + half_h),
                    Point2::new(cx - half_w, cy + half_h),
                ],
                area: w * h,
                aspect_ratio: w.max(h) / w.min(h).max(1.0),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detection_to_quad_bbox_fallback() {
        let det = Detection {
            bbox: [100.0, 50.0, 20.0, 10.0],
            confidence: 0.9,
            class: DetectionClass::SkillBar,
            keypoints: Vec::new(),
        };
        let quad = YoloDetector::detection_to_quad(&det);

        assert_eq!(quad.corners[0], Point2::new(90.0, 45.0)); // TL
        assert_eq!(quad.corners[1], Point2::new(110.0, 45.0)); // TR
        assert_eq!(quad.corners[2], Point2::new(110.0, 55.0)); // BR
        assert_eq!(quad.corners[3], Point2::new(90.0, 55.0)); // BL
        assert_eq!(quad.area, 200.0);
        assert_eq!(quad.aspect_ratio, 2.0);
    }

    #[test]
    fn test_detection_to_quad_keypoints() {
        let det = Detection {
            bbox: [100.0, 100.0, 30.0, 200.0],
            confidence: 0.9,
            class: DetectionClass::SkillBar,
            keypoints: vec![
                (90.0, 10.0, 2.0),   // TL
                (110.0, 10.0, 2.0),  // TR
                (115.0, 210.0, 2.0), // BR (slightly rotated)
                (85.0, 210.0, 2.0),  // BL
            ],
        };
        let quad = YoloDetector::detection_to_quad(&det);

        // Should use keypoint corners, not bbox
        assert_eq!(quad.corners[0], Point2::new(90.0, 10.0));
        assert_eq!(quad.corners[1], Point2::new(110.0, 10.0));
        assert_eq!(quad.corners[2], Point2::new(115.0, 210.0));
        assert_eq!(quad.corners[3], Point2::new(85.0, 210.0));
        assert!(quad.area > 0.0);
        assert!(quad.aspect_ratio > 1.0);
    }

    #[test]
    fn test_nms_suppresses_overlapping() {
        let mut detections = vec![
            Detection {
                bbox: [100.0, 100.0, 50.0, 50.0],
                confidence: 0.9,
                class: DetectionClass::Bite,
                keypoints: Vec::new(),
            },
            Detection {
                bbox: [105.0, 105.0, 50.0, 50.0],
                confidence: 0.8,
                class: DetectionClass::Bite,
                keypoints: Vec::new(),
            },
        ];

        YoloDetector::nms(&mut detections, 0.45);
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].confidence, 0.9);
    }

    #[test]
    fn test_detection_class_try_from() {
        assert_eq!(DetectionClass::try_from(0).unwrap(), DetectionClass::Bite);
        assert_eq!(DetectionClass::try_from(1).unwrap(), DetectionClass::SkillBar);
        assert_eq!(DetectionClass::try_from(2).unwrap(), DetectionClass::ProgressBar);
        assert!(DetectionClass::try_from(3).is_err());
    }

    #[test]
    fn test_calculate_iou() {
        let bbox1 = [100.0, 100.0, 50.0, 50.0];
        let iou = YoloDetector::calculate_iou(&bbox1, &bbox1);
        assert_eq!(iou, 1.0);

        let bbox2 = [200.0, 200.0, 50.0, 50.0];
        let iou = YoloDetector::calculate_iou(&bbox1, &bbox2);
        assert_eq!(iou, 0.0);

        let bbox3 = [125.0, 100.0, 50.0, 50.0];
        let iou = YoloDetector::calculate_iou(&bbox1, &bbox3);
        assert!(iou > 0.0 && iou < 1.0);
    }
}
