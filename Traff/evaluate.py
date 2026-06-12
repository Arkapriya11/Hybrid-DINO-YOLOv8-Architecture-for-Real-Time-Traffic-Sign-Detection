"""
evaluate.py
-----------
Evaluation script: load a trained checkpoint and compute mAP@0.5,
Precision, Recall on the test split. Optionally generates explainability
visualizations for a random subset of test images.

Usage:
  py -3.11 evaluate.py --checkpoint ./runs/hybrid_m3/best.pt --split test

  # With visualization:
  py -3.11 evaluate.py --checkpoint ./runs/hybrid_m3/best.pt --visualize --n_vis 10
"""

import argparse
import sys
import os
import json
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from src.model.hybrid_detector import HybridDetector
from src.data.dataset          import build_dataloader
from src.utils.metrics         import DetectionMetrics
from src.training.trainer      import Trainer
from src.data.gtsdb_preprocessing import GTSDB_CLASS_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Detector")
    parser.add_argument("--checkpoint",  type=str, required=True)
    parser.add_argument("--dataset_root",type=str, default="./data/gtsdb_yolo")
    parser.add_argument("--split",       type=str, default="test",
                        choices=["train", "val", "test"])
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--conf_thresh", type=float, default=0.25)
    parser.add_argument("--nms_thresh",  type=float, default=0.45)
    parser.add_argument("--visualize",   action="store_true",
                        help="Generate explainability visualizations")
    parser.add_argument("--n_vis",       type=int, default=5,
                        help="Number of images to visualize")
    parser.add_argument("--vis_dir",     type=str, default="./runs/visualizations")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load checkpoint
    print(f"[Evaluate] Loading checkpoint: {args.checkpoint}")
    ckpt   = torch.load(args.checkpoint, map_location="cpu")
    config = ckpt["config"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluate] Device: {device}")

    # Build model and load weights
    model = HybridDetector(
        mode          = config["mode"],
        yolo_weights  = config["yolo_weights"],
        num_classes   = config["num_classes"],
        img_size      = config["img_size"],
        fusion_dim    = config.get("fusion_dim", 256),
        num_cross_heads = config.get("num_cross_heads", 8),
        num_ctx_heads = config.get("num_ctx_heads", 8),
        dropout       = config.get("dropout", 0.1),
        dino_frozen   = True,
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    print(f"[Evaluate] Model mode: {config['mode'].upper()}")
    print(f"[Evaluate] Evaluating on split: {args.split}")

    # DataLoader
    loader = build_dataloader(
        root        = config.get("dataset_root", args.dataset_root),
        split       = args.split,
        img_size    = config["img_size"],
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        augment     = False,
    )

    # Evaluate
    metrics = DetectionMetrics(num_classes=config["num_classes"])

    with torch.no_grad():
        for batch_idx, (imgs, targets) in enumerate(loader):
            imgs    = imgs.to(device)
            targets = [t.to(device) for t in targets]

            out       = model(imgs)
            preds_raw = out["predictions"]
            preds_nms = Trainer._postprocess(preds_raw, config["img_size"],
                                             args.conf_thresh, args.nms_thresh)
            metrics.update(preds_nms, targets, config["img_size"])

            if batch_idx % 10 == 0:
                print(f"  [{batch_idx}/{len(loader)}] processed...")

    results = metrics.compute()

    print("\n" + "="*50)
    print(f"  Evaluation Results  [{config['mode'].upper()}]  [{args.split}]")
    print("="*50)
    print(f"  mAP@0.5:   {results['mAP50']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print("="*50)

    # Save results
    out_dir = Path(args.checkpoint).parent
    result_path = out_dir / f"eval_{args.split}_results.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Evaluate] Results saved to: {result_path}")

    # Optional: generate visualizations
    if args.visualize:
        print(f"\n[Evaluate] Generating {args.n_vis} explainability visualizations...")
        _generate_visualizations(model, loader, args, config, device)


def _generate_visualizations(model, loader, args, config, device):
    from src.explainability.visualize import visualize_prediction
    import cv2

    vis_dir = Path(args.vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for imgs, targets in loader:
        for i in range(len(imgs)):
            if count >= args.n_vis:
                return

            img_t = imgs[i:i+1].to(device)

            # Denormalize for visualization (reverse ImageNet norm)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_vis = imgs[i] * std + mean
            img_np  = img_vis.permute(1, 2, 0).clamp(0, 1).numpy().astype(np.float32)

            save_path = str(vis_dir / f"vis_{count:04d}.png")
            visualize_prediction(
                model       = model,
                img_tensor  = img_t,
                img_np      = img_np,
                save_path   = save_path,
                img_size    = config["img_size"],
                class_names = GTSDB_CLASS_NAMES,
            )
            count += 1


if __name__ == "__main__":
    main()
