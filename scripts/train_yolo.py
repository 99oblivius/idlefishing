#!/usr/bin/env python3
"""Train a YOLOv8-nano-pose model on fishing game screenshots and export to ONNX.

Usage:
    python scripts/train_yolo.py --data training_data/dataset.yaml --epochs 100

Prerequisites:
    pip install -r scripts/requirements.txt

Dataset structure (YOLO-pose format):
    training_data/
        dataset.yaml          (includes kpt_shape: [4, 3])
        images/
            train/
            val/
        labels/
            train/
            val/

Label format (per line):
    class cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
    Keypoints are 4 corners: TL, TR, BR, BL

Label classes:
    0: bite        - bite indicator (exclamation circle)
    1: skillbar    - skill check bar
    2: progressbar - progress gauge
"""

import argparse
import json
import sys
from pathlib import Path


def detect_gpus():
    """Detect available CUDA GPUs and return info."""
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "id": i,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 1),
            })
        return gpus
    except ImportError:
        return []


def create_dataset_yaml(data_dir: Path) -> Path:
    """Create a dataset.yaml if one doesn't exist."""
    yaml_path = data_dir / "dataset.yaml"
    if yaml_path.exists():
        return yaml_path

    content = f"""# Auto-generated dataset config (YOLO-pose with 4 corner keypoints)
path: {data_dir.resolve()}
train: images/train
val: images/val

# 4 keypoints (corners: TL, TR, BR, BL), each with x,y coords (2D)
kpt_shape: [4, 3]

names:
  0: bite
  1: skillbar
  2: progressbar
"""
    yaml_path.write_text(content)
    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8-nano-pose on fishing game screenshots"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="training_data/dataset.yaml",
        help="Path to dataset YAML file (default: training_data/dataset.yaml)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2000,
        help="Max training epochs; early stopping will halt sooner (default: 2000)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stopping patience: stop after N epochs with no val improvement (default: 50)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/detector.onnx",
        help="Output ONNX model path (default: models/detector.onnx)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size, -1 for auto (default: -1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on (e.g. 'cpu', '0', '0,1')",
    )
    parser.add_argument(
        "--list-gpus",
        action="store_true",
        help="Print GPU info as JSON and exit",
    )
    args = parser.parse_args()

    # GPU listing mode for the GUI to query available hardware
    if args.list_gpus:
        gpus = detect_gpus()
        print(json.dumps(gpus))
        sys.exit(0)

    from ultralytics import YOLO

    # Resolve paths
    data_path = Path(args.data)
    output_path = Path(args.output)

    # Auto-create dataset yaml if pointing to directory
    if data_path.is_dir():
        data_path = create_dataset_yaml(data_path)
    elif not data_path.exists():
        data_dir = data_path.parent
        if data_dir.exists():
            data_path = create_dataset_yaml(data_dir)
        else:
            raise FileNotFoundError(
                f"Dataset path not found: {data_path}\n"
                "Create training_data/ with images/ and labels/ subdirectories first."
            )

    # Auto-detect GPUs if no device specified
    if args.device is None:
        gpus = detect_gpus()
        if gpus:
            device_str = ",".join(str(g["id"]) for g in gpus)
            gpu_desc = ", ".join(f"GPU {g['id']}: {g['name']} ({g['vram_gb']}GB)" for g in gpus)
            print(f"Auto-detected {len(gpus)} GPU(s): {gpu_desc}")
            args.device = device_str
        else:
            print("No CUDA GPUs detected, using CPU")
            args.device = "cpu"

    # Multi-GPU requires an explicit batch size (AutoBatch not supported with DDP)
    num_gpus = len(args.device.split(",")) if args.device not in ("cpu", "") else 1
    if num_gpus > 1 and args.batch < 1:
        args.batch = 16 * num_gpus
        print(f"Multi-GPU: auto-batch not supported, using batch={args.batch} ({num_gpus} GPUs x 16)")

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Task: pose (4-corner keypoint detection)")
    print(f"Dataset: {data_path}")
    print(f"Epochs: {args.epochs} (patience: {args.patience})")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print(f"Output: {output_path}")
    print()

    # Load pretrained YOLOv8-nano-pose
    model = YOLO("yolov8n-pose.pt")

    # Train with early stopping + aggressive augmentation to reduce
    # false negatives on small UI elements.
    train_args = {
        "data": str(data_path),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "name": "fishing_detector",
        "project": "runs/pose",
        "exist_ok": True,
        "verbose": True,
        "device": args.device,
        # Augmentation — moderate geometric + color jitter.
        # No mosaic/mixup/flips (HUD elements need spatial context).
        "mosaic": 0.0,              # disabled (breaks HUD spatial context)
        "mixup": 0.0,               # disabled (blending breaks HUD element context)
        "copy_paste": 0.0,          # disabled
        "degrees": 10.0,            # rotation ±10°
        "scale": 0.3,               # scale jitter ±30%
        "translate": 0.15,          # translation ±15%
        "shear": 3.0,               # shear ±3°
        "perspective": 0.0003,      # mild perspective warp
        "hsv_h": 0.0,               # no hue shift (UI colors are meaningful)
        "hsv_s": 0.40,              # saturation ±0.40 (fog desaturates)
        "hsv_v": 0.50,              # brightness ±0.50 (fog reduces contrast)
        "fliplr": 0.0,              # no horizontal flip (asymmetric UI)
        "flipud": 0.0,              # no vertical flip
        # Cosine LR with warmup for stable convergence
        "cos_lr": True,
        "rect": False,
    }

    # Patch albumentations to use photometric-only transforms (no flips/spatial).
    # Ultralytics auto-applies albumentations when installed; we override with
    # fog + contrast augmentation to improve robustness in low-visibility scenes.
    try:
        import albumentations as A
        from ultralytics.data.augment import Albumentations

        _orig_init = Albumentations.__init__

        def _patched_init(self, p=1.0):
            self.p = p
            self.transform = A.Compose([
                A.RandomBrightnessContrast(
                    brightness_limit=0.3, contrast_limit=0.4, p=0.5,
                ),
                A.RandomFog(
                    fog_coef_lower=0.1, fog_coef_upper=0.4, alpha_coef=0.1, p=0.2,
                ),
            ])
            print("Albumentations: patched with fog/contrast pipeline (photometric only)")

        Albumentations.__init__ = _patched_init
    except ImportError:
        print("Albumentations not installed, skipping fog/contrast augmentation")

    import csv
    import shutil
    import time

    t0 = time.time()
    results = model.train(**train_args)
    elapsed = time.time() - t0

    # The trainer writes everything to save_dir (runs/pose/fishing_detector/).
    save_dir = Path(model.trainer.save_dir)
    results_csv = save_dir / "results.csv"
    best_pt = save_dir / "weights" / "best.pt"

    # Parse results.csv — this is the authoritative record of every epoch.
    # Columns are like: epoch, train/box_loss, ..., metrics/precision(B), metrics/recall(B), ...
    metrics = {
        "training_time_s": round(elapsed, 1),
        "epochs_completed": model.trainer.epoch + 1,  # 0-indexed
    }

    # Read the final epoch row from CSV for val metrics
    if results_csv.exists():
        with open(results_csv) as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = {k.strip(): v.strip() for k, v in rows[-1].items()}
            for csv_col, metric_name in {
                "metrics/precision(B)": "precision",
                "metrics/recall(B)": "recall",
                "metrics/mAP50(B)": "mAP50",
                "metrics/mAP50-95(B)": "mAP50-95",
                "metrics/precision(P)": "pose_precision",
                "metrics/recall(P)": "pose_recall",
                "metrics/mAP50(P)": "pose_mAP50",
                "metrics/mAP50-95(P)": "pose_mAP50-95",
                "val/box_loss": "val_box_loss",
                "val/pose_loss": "val_pose_loss",
                "val/cls_loss": "val_cls_loss",
                "val/dfl_loss": "val_dfl_loss",
            }.items():
                if csv_col in last and last[csv_col]:
                    metrics[metric_name] = round(float(last[csv_col]), 4)

    # Export best weights to ONNX
    print(f"\nExporting to ONNX: {output_path}")
    best_model = YOLO(str(best_pt))
    best_model.export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=True,
        dynamic=False,
        opset=17,
    )

    # The export writes next to the .pt file: best.onnx
    exported_onnx = best_pt.with_suffix(".onnx")
    if exported_onnx.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exported_onnx), str(output_path))
        print(f"Model saved to: {output_path}")
        size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"Model size: {size_mb:.1f} MB")
        metrics["model_path"] = str(output_path)
        metrics["model_size_mb"] = round(size_mb, 1)

    # Print structured result line for GUI parsing
    print(f"__TRAINING_RESULT__{json.dumps(metrics)}")


if __name__ == "__main__":
    main()
