"""
src/data/gtsdb_preprocessing.py
---------------------------------
GTSDB Dataset Preparation Pipeline:
  1. Expects raw GTSDB data in a local directory (or downloads it).
  2. Converts CSV annotations [x1,y1,x2,y2,class_id] -> normalized YOLO format.
  3. Splits into Train (70%) / Val (20%) / Test (10%).
  4. Outputs standard YOLO directory structure + dataset.yaml.

GTSDB Annotation format (gt.txt):
  <filename>;<x1>;<y1>;<x2>;<y2>;<class_id>
  e.g. 00000.ppm;811;155;973;299;0

43 traffic sign classes (GTSDB class IDs 0-42).
"""

import os
import sys
import csv
import shutil
import random
import argparse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# ─────────────────────────────────────────────
# GTSDB class mapping (43 classes)
# ─────────────────────────────────────────────
GTSDB_CLASS_NAMES = [
    "speed_limit_20", "speed_limit_30", "speed_limit_50",
    "speed_limit_60", "speed_limit_70", "speed_limit_80",
    "end_speed_limit_80", "speed_limit_100", "speed_limit_120",
    "no_overtaking", "no_overtaking_trucks", "priority_road_next",
    "priority_road", "yield", "stop", "no_vehicles",
    "no_trucks", "no_entry", "danger", "left_curve",
    "right_curve", "double_curve", "uneven_road", "slippery_road",
    "narrowing_road", "road_works", "traffic_signals", "pedestrians",
    "children_crossing", "cyclists_crossing", "snowflake_ice",
    "wildlife_crossing", "end_restrictions", "turn_right_ahead",
    "turn_left_ahead", "go_ahead", "go_ahead_or_right",
    "go_ahead_or_left", "keep_right", "keep_left", "roundabout",
    "end_no_overtaking", "end_no_overtaking_trucks"
]

# Broader 4-category groupings for reference only
CATEGORY_MAP = {
    "prohibitory": list(range(0, 10)) + [15, 16],
    "danger":      list(range(18, 31)),
    "mandatory":   list(range(33, 41)),
    "other":       [10, 11, 12, 13, 14, 17, 31, 32, 41, 42],
}

# ─────────────────────────────────────────────
# Core conversion utilities
# ─────────────────────────────────────────────

def xyxy_to_yolo(x1: int, y1: int, x2: int, y2: int,
                 img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Convert absolute [x1,y1,x2,y2] -> normalized [x_c, y_c, w, h]."""
    x_c = ((x1 + x2) / 2) / img_w
    y_c = ((y1 + y2) / 2) / img_h
    w   = (x2 - x1) / img_w
    h   = (y2 - y1) / img_h
    return round(x_c, 6), round(y_c, 6), round(w, 6), round(h, 6)


def parse_gtsdb_annotations(gt_file: Path) -> Dict[str, List[dict]]:
    """
    Parse GTSDB gt.txt (semicolon-delimited) into a dict keyed by filename.
    Each value is a list of annotation dicts: {x1, y1, x2, y2, class_id}.
    """
    annotations: Dict[str, List[dict]] = {}
    with open(gt_file, "r") as f:
        reader = csv.reader(f, delimiter=";")
        for row in reader:
            if len(row) < 6:
                continue
            fname, x1, y1, x2, y2, cls = row[0], int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5])
            if 0 <= cls <= 42:
                annotations.setdefault(fname, []).append(
                    {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "class_id": cls}
                )
            else:
                print(f"[WARN] Invalid class_id {cls} in {fname}, skipping.")
    return annotations


def process_dataset(
    raw_dir: Path,
    output_dir: Path,
    img_size: int = 640,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> None:
    """
    Full pipeline:
      raw_dir/         -> output_dir/
        gt.txt              images/train/ images/val/ images/test/
        00000.ppm           labels/train/ labels/val/ labels/test/
        00001.ppm
        ...
    """
    random.seed(seed)
    np.random.seed(seed)

    gt_file = raw_dir / "gt.txt"
    if not gt_file.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_file}")

    # Collect all image files in rawdir (PPM format)
    all_images = sorted(raw_dir.glob("*.ppm"))
    if not all_images:
        # If JPG/PNG were pre-converted
        all_images = sorted(list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.png")))
    if not all_images:
        raise FileNotFoundError(f"No image files found in: {raw_dir}")

    print(f"[INFO] Found {len(all_images)} raw images.")
    annotations = parse_gtsdb_annotations(gt_file)

    # Keep only images that HAVE annotations (detection task)
    annotated = [img for img in all_images if img.name in annotations]
    unannotated = [img for img in all_images if img.name not in annotations]
    print(f"[INFO] Annotated: {len(annotated)} | Background (no sign): {len(unannotated)}")

    # Shuffle and split
    random.shuffle(annotated)
    n = len(annotated)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    splits = {
        "train": annotated[:n_train],
        "val":   annotated[n_train:n_train + n_val],
        "test":  annotated[n_train + n_val:],
    }

    # Create output directories
    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Process images + labels
    stats = {"train": 0, "val": 0, "test": 0}
    for split, img_list in splits.items():
        print(f"\n[INFO] Processing {split}: {len(img_list)} images...")
        for img_path in tqdm(img_list, desc=split):
            # Load and resize image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [WARN] Cannot read: {img_path.name}, skipping.")
                continue
            orig_h, orig_w = img.shape[:2]
            img_resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

            # Save resized image as JPG
            out_img_path = output_dir / "images" / split / (img_path.stem + ".jpg")
            cv2.imwrite(str(out_img_path), img_resized, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Convert and write labels
            out_lbl_path = output_dir / "labels" / split / (img_path.stem + ".txt")
            anns = annotations.get(img_path.name, [])
            lines = []
            for ann in anns:
                xc, yc, w, h = xyxy_to_yolo(
                    ann["x1"], ann["y1"], ann["x2"], ann["y2"], orig_w, orig_h
                )
                # Clamp to [0, 1]
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                w  = max(0.001, min(1.0, w))
                h  = max(0.001, min(1.0, h))
                lines.append(f"{ann['class_id']} {xc} {yc} {w} {h}")

            with open(out_lbl_path, "w") as lf:
                lf.write("\n".join(lines))
            stats[split] += 1

    print(f"\n[INFO] Dataset created:")
    for split, count in stats.items():
        print(f"  {split}: {count} images")

    # Write dataset.yaml
    write_dataset_yaml(output_dir)
    print(f"\n[SUCCESS] YOLO-formatted dataset saved to: {output_dir}")


def write_dataset_yaml(output_dir: Path) -> None:
    """Write the YOLO-compatible dataset.yaml config file."""
    yaml_content = f"""# GTSDB Dataset - YOLO Format
# Generated by gtsdb_preprocessing.py

path: {output_dir.resolve().as_posix()}
train: images/train
val:   images/val
test:  images/test

nc: {len(GTSDB_CLASS_NAMES)}
names:
"""
    for i, name in enumerate(GTSDB_CLASS_NAMES):
        yaml_content += f"  {i}: {name}\n"

    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"[INFO] dataset.yaml written to: {yaml_path}")


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GTSDB -> YOLO Format Converter")
    parser.add_argument(
        "--raw_dir", type=str, required=True,
        help="Path to raw GTSDB directory containing .ppm images and gt.txt"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./data/gtsdb_yolo",
        help="Output directory for YOLO-formatted dataset"
    )
    parser.add_argument(
        "--img_size", type=int, default=640,
        help="Target image size (square, default: 640)"
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.70
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.20
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )
    args = parser.parse_args()

    process_dataset(
        raw_dir=Path(args.raw_dir),
        output_dir=Path(args.output_dir),
        img_size=args.img_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
