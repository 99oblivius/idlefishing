#!/usr/bin/env python3
"""Convert raw JSON labels to YOLO-pose format and split into train/val.

Usage:
    python scripts/split_dataset.py [--data training_data/] [--val-ratio 0.15]

Reads:
    training_data/labels_raw/*.json   (corner annotations)
    training_data/images/*.png        (captured frames)

Creates:
    training_data/images/train/  training_data/images/val/
    training_data/labels/train/  training_data/labels/val/
    training_data/dataset.yaml

YOLO-pose label format (per line):
    class cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
    - cx/cy/w/h: bounding box (normalised 0..1)
    - x/y: keypoint coordinates (normalised 0..1)
    - v: visibility flag (2 = visible)

Corner ordering: TL, TR, BR, BL (consistent with annotation convention).
"""

import argparse
import json
import random
import shutil
from pathlib import Path


CLASS_NAMES = {0: "bite", 1: "skillbar", 2: "progressbar"}


def corners_to_yolo_pose(corners, img_w, img_h):
    """Convert 4 corners [(x,y), ...] to YOLO-pose format.

    Returns (cx, cy, w, h, kpts) where all values are normalised 0..1
    and kpts is a flat list [x1, y1, v1, x2, y2, v2, x3, y3, v3, x4, y4, v4].
    """
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]

    # Axis-aligned bounding box enclosing all corners
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # Bbox gets 10% padding so detection includes visual context (glow,
    # border) while keypoints stay tight on the actual gauge edges.
    BBOX_PAD = 0.10
    cx = (x_min + x_max) / 2.0 / img_w
    cy = (y_min + y_max) / 2.0 / img_h
    w = (x_max - x_min) * (1.0 + BBOX_PAD) / img_w
    h = (y_max - y_min) * (1.0 + BBOX_PAD) / img_h

    # Keypoints: normalised coordinates + visibility=2 (visible)
    kpts = []
    for x, y in corners:
        kpts.extend([x / img_w, y / img_h, 2])

    return cx, cy, w, h, kpts


def convert_raw_labels(data_dir):
    """Convert labels_raw/*.json -> labels/*.txt in YOLO-pose format."""
    raw_dir = data_dir / "labels_raw"
    labels_dir = data_dir / "labels"
    labels_dir.mkdir(exist_ok=True)

    converted = 0
    for json_path in sorted(raw_dir.glob("*.json")):
        data = json.loads(json_path.read_text())
        img_w = data["width"]
        img_h = data["height"]

        lines = []
        for ann in data["annotations"]:
            cls = ann["class"]
            corners = ann["corners"]
            if len(corners) != 4:
                print(f"  Warning: {json_path.name} has {len(corners)} corners, skipping")
                continue

            cx, cy, w, h, kpts = corners_to_yolo_pose(corners, img_w, img_h)
            kpts_str = " ".join(f"{v:.6f}" if i % 3 != 2 else str(int(v))
                                for i, v in enumerate(kpts))
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kpts_str}")

        txt_path = labels_dir / f"{json_path.stem}.txt"
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        converted += 1

    print(f"Converted {converted} raw labels to YOLO-pose format")
    return converted


def main():
    parser = argparse.ArgumentParser(description="Convert + split dataset for YOLO-pose")
    parser.add_argument("--data", type=str, default="training_data/",
                        help="Training data directory")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Fraction of data for validation (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    data_dir = Path(args.data)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    # Step 1: Move any files from train/val subdirs back to the flat directory
    #         so we can re-split cleanly. This must happen BEFORE converting
    #         labels so fresh conversions aren't overwritten by stale .txt files.
    for sub in ("train", "val"):
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            for p in (images_dir / sub).glob(ext):
                p.rename(images_dir / p.name)
        for p in (labels_dir / sub).glob("*.txt"):
            p.rename(labels_dir / p.name)
        # Remove stale cache files
        for cache in (labels_dir / sub).glob("*.cache"):
            cache.unlink()
        for cache in (labels_dir).glob("*.cache"):
            cache.unlink()

    # Step 2: Convert raw JSON labels to YOLO-pose .txt format
    #         Done after flattening so fresh conversions overwrite stale .txt files.
    if (data_dir / "labels_raw").exists():
        convert_raw_labels(data_dir)
    else:
        print("No labels_raw/ directory found, using existing .txt labels")

    # Step 3: Collect all image files from the flat directory
    image_files = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in images_dir.glob(ext):
            if p.parent == images_dir:
                image_files.append(p)
    image_files.sort()

    if not image_files:
        print(f"No images found in {images_dir}/")
        return

    print(f"Found {len(image_files)} images")

    # Only include images that have a sibling .txt label file
    skipped = 0
    labeled_files = []
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            labeled_files.append(img_path)
        else:
            skipped += 1
    image_files = labeled_files
    if skipped:
        print(f"Skipped {skipped} images without label files")
    print(f"Using {len(image_files)} labeled images")

    # Shuffle and split
    random.seed(args.seed)
    shuffled = list(image_files)
    random.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * args.val_ratio))
    val_files = shuffled[:val_count]
    train_files = shuffled[val_count:]

    print(f"Split: {len(train_files)} train, {len(val_files)} val")

    # Create subdirectories
    for sub in ("train", "val"):
        (images_dir / sub).mkdir(exist_ok=True)
        (labels_dir / sub).mkdir(exist_ok=True)

    # Move files
    def move_files(file_list, subset):
        for img_path in file_list:
            label_path = labels_dir / f"{img_path.stem}.txt"
            shutil.move(str(img_path), str(images_dir / subset / img_path.name))
            if label_path.exists():
                shutil.move(str(label_path), str(labels_dir / subset / label_path.name))

    move_files(train_files, "train")
    move_files(val_files, "val")

    # Count class distribution
    for subset in ("train", "val"):
        counts = {"negative": 0}
        for lbl in (labels_dir / subset).glob("*.txt"):
            content = lbl.read_text().strip()
            if not content:
                counts["negative"] += 1
            else:
                for line in content.splitlines():
                    cls = int(line.split()[0])
                    name = CLASS_NAMES.get(cls, f"class_{cls}")
                    counts[name] = counts.get(name, 0) + 1
        print(f"  {subset}: {counts}")

    # Write dataset.yaml (YOLO-pose format with keypoint config)
    yaml_path = data_dir / "dataset.yaml"
    yaml_content = f"""# Auto-generated dataset config (YOLO-pose with 4 corner keypoints)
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
    yaml_path.write_text(yaml_content)
    print(f"\nCreated {yaml_path}")


if __name__ == "__main__":
    main()
