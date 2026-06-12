"""
train.py
---------
Main training entry point.

Usage:
  # Train the full model (M3) with defaults:
  py -3.11 train.py

  # Train M1 baseline:
  py -3.11 train.py --mode m1 --run_name yolov8_baseline

  # Train M2:
  py -3.11 train.py --mode m2 --run_name yolov8_dino_fusion

  # Custom config:
  py -3.11 train.py --mode m3 --batch_size 2 --phase1_epochs 100 --run_name full_model_v1
"""

import argparse
import sys
import os

# Ensure src/ is on path
sys.path.insert(0, os.path.dirname(__file__))

from src.training.trainer import Trainer, DEFAULT_CONFIG


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Hybrid DINO-YOLOv8 Traffic Sign Detector"
    )

    # Model
    parser.add_argument("--mode",        type=str, default="m3",
                        choices=["m1", "m2", "m3"],
                        help="Model variant: m1=baseline, m2=+DINO, m3=full")
    parser.add_argument("--yolo_weights", type=str, default="yolov8n.pt",
                        help="Path to YOLOv8 checkpoint")

    # Dataset
    parser.add_argument("--dataset_root", type=str, default="./data/gtsdb_yolo",
                        help="Path to YOLO-formatted GTSDB dataset")
    parser.add_argument("--num_classes", type=int, default=43)
    parser.add_argument("--img_size",    type=int, default=640)

    # Training
    parser.add_argument("--batch_size",     type=int,   default=4)
    parser.add_argument("--num_workers",    type=int,   default=2)
    parser.add_argument("--phase1_epochs",  type=int,   default=50)
    parser.add_argument("--phase3_epochs",  type=int,   default=20)
    parser.add_argument("--phase1_lr",      type=float, default=1e-4)
    parser.add_argument("--phase3_lr",      type=float, default=1e-5)
    parser.add_argument("--grad_clip",      type=float, default=10.0)
    parser.add_argument("--warmup_epochs",  type=int,   default=3)

    # Fusion
    parser.add_argument("--fusion_dim",      type=int, default=256)
    parser.add_argument("--num_cross_heads", type=int, default=8)
    parser.add_argument("--num_ctx_heads",   type=int, default=8)
    parser.add_argument("--dropout",         type=float, default=0.1)

    # DINO fine-tuning
    parser.add_argument("--dino_unfreeze_n", type=int, default=2,
                        help="Number of top DINO blocks to unfreeze in Phase 3")

    # Logging
    parser.add_argument("--run_name",    type=str, default="hybrid_m3")
    parser.add_argument("--save_dir",    type=str, default="./runs")
    parser.add_argument("--save_every",  type=int, default=5)
    parser.add_argument("--log_interval",type=int, default=10)
    parser.add_argument("--no_amp",      action="store_true",
                        help="Disable mixed precision training")

    # Misc
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    config = {
        **DEFAULT_CONFIG,
        "mode":          args.mode,
        "yolo_weights":  args.yolo_weights,
        "dataset_root":  args.dataset_root,
        "num_classes":   args.num_classes,
        "img_size":      args.img_size,
        "batch_size":    args.batch_size,
        "num_workers":   args.num_workers,
        "phase1_epochs": args.phase1_epochs,
        "phase3_epochs": args.phase3_epochs,
        "phase1_lr":     args.phase1_lr,
        "phase3_lr":     args.phase3_lr,
        "grad_clip":     args.grad_clip,
        "warmup_epochs": args.warmup_epochs,
        "fusion_dim":    args.fusion_dim,
        "num_cross_heads": args.num_cross_heads,
        "num_ctx_heads": args.num_ctx_heads,
        "dropout":       args.dropout,
        "dino_unfreeze_n": args.dino_unfreeze_n,
        "run_name":      args.run_name,
        "save_dir":      args.save_dir,
        "save_every":    args.save_every,
        "log_interval":  args.log_interval,
        "use_amp":       not args.no_amp,
        "seed":          args.seed,
    }

    print("\n" + "="*60)
    print(f"  Hybrid DINO-YOLOv8 Training  [mode={args.mode.upper()}]")
    print("="*60)

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
