"""
ablation.py
------------
Automated ablation study: trains and evaluates M1, M2, M3 sequentially
and generates a comparative results table.

Usage:
  py -3.11 ablation.py --dataset_root ./data/gtsdb_yolo --epochs 50

Results are saved to:
  ./runs/ablation/
    ├── m1_baseline/
    ├── m2_dino_fusion/
    ├── m3_full_model/
    └── ablation_results.csv
"""

import argparse
import sys
import os
import csv
import json
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from src.training.trainer import Trainer, DEFAULT_CONFIG


ABLATION_MODELS = [
    {
        "name": "M1_YOLOv8_Baseline",
        "run_name": "m1_baseline",
        "mode": "m1",
        "description": "YOLOv8n baseline (no DINO, no fusion)",
    },
    {
        "name": "M2_YOLOv8_DINO_Fusion",
        "run_name": "m2_dino_fusion",
        "mode": "m2",
        "description": "YOLOv8n + DINO cross-attention fusion (no context module)",
    },
    {
        "name": "M3_Full_Model",
        "run_name": "m3_full_model",
        "mode": "m3",
        "description": "YOLOv8n + DINO fusion + Context-Aware Attention (full model)",
    },
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Automated ablation study: train M1, M2, M3"
    )
    parser.add_argument("--dataset_root", type=str, default="./data/gtsdb_yolo")
    parser.add_argument("--num_classes",  type=int,   default=43)
    parser.add_argument("--img_size",     type=int,   default=640)
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument("--epochs",       type=int,   default=50,
                        help="Epochs per model (phase1; phase3 disabled for ablation)")
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--save_dir",     type=str,   default="./runs/ablation")
    parser.add_argument("--num_workers",  type=int,   default=2)
    parser.add_argument("--yolo_weights", type=str,   default="yolov8n.pt")
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--models",       type=str,   nargs="+", default=["m1", "m2", "m3"],
                        choices=["m1", "m2", "m3"],
                        help="Which models to train (default: all)")
    return parser.parse_args()


def run_ablation():
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for model_spec in ABLATION_MODELS:
        if model_spec["mode"] not in args.models:
            continue

        print("\n" + "╔" + "═"*58 + "╗")
        print(f"║  {model_spec['name']:<56}║")
        print(f"║  {model_spec['description']:<56}║")
        print("╚" + "═"*58 + "╝\n")

        config = {
            **DEFAULT_CONFIG,
            "mode":          model_spec["mode"],
            "yolo_weights":  args.yolo_weights,
            "dataset_root":  args.dataset_root,
            "num_classes":   args.num_classes,
            "img_size":      args.img_size,
            "batch_size":    args.batch_size,
            "num_workers":   args.num_workers,
            "phase1_epochs": args.epochs,
            "phase3_epochs": 0,        # Disable Phase 3 for fair ablation
            "phase1_lr":     args.lr,
            "run_name":      model_spec["run_name"],
            "save_dir":      str(save_dir),
            "seed":          args.seed,
            "log_interval":  20,
        }

        t_start = time.time()
        trainer = Trainer(config)
        trainer.train()
        elapsed = time.time() - t_start

        # Collect best results
        best_ckpt_path = save_dir / model_spec["run_name"] / "best.pt"
        if best_ckpt_path.exists():
            import torch
            ckpt = torch.load(best_ckpt_path, map_location="cpu")
            metrics = ckpt.get("metrics", {})
        else:
            metrics = {"mAP50": 0.0, "precision": 0.0, "recall": 0.0}

        row = {
            "Model":       model_spec["name"],
            "Mode":        model_spec["mode"].upper(),
            "Description": model_spec["description"],
            "mAP@0.5":     f"{metrics.get('mAP50', 0):.4f}",
            "Precision":   f"{metrics.get('precision', 0):.4f}",
            "Recall":      f"{metrics.get('recall', 0):.4f}",
            "TrainTime_s": f"{elapsed:.1f}",
        }
        results.append(row)

        print(f"\n[RESULT] {model_spec['name']}: "
              f"mAP@0.5={row['mAP@0.5']}  "
              f"P={row['Precision']}  "
              f"R={row['Recall']}  "
              f"time={row['TrainTime_s']}s")

    # ── Save results table ────────────────────────────────────────────
    csv_path = save_dir / "ablation_results.csv"
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "="*60)
    print("  ABLATION STUDY COMPLETE")
    print("="*60)
    print(f"\n{'Model':<30} {'mAP@0.5':>8} {'Precision':>10} {'Recall':>8}")
    print("-" * 60)
    for row in results:
        print(f"{row['Model']:<30} {row['mAP@0.5']:>8} {row['Precision']:>10} {row['Recall']:>8}")
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    run_ablation()
