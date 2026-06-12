"""
src/training/trainer.py
------------------------
Custom PyTorch training loop for the Hybrid DINO-YOLOv8 detector.

Features:
  - Phased training (Phase 1/2: frozen DINO, Phase 3: partial DINO fine-tune).
  - Mixed precision (AMP) when CUDA is available.
  - Gradient clipping for training stability.
  - TensorBoard logging (loss + metrics per epoch).
  - Best model checkpoint saving (based on mAP@0.5).
  - Early stopping support.
  - Configurable via a simple dict config.
"""

import os
import time
import math
import json
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.model.hybrid_detector import HybridDetector, MODE_M1, MODE_M2, MODE_M3
from src.training.losses       import HybridDetectionLoss
from src.utils.metrics         import DetectionMetrics, LossTracker
from src.data.dataset          import build_dataloader

try:
    from ultralytics.utils.nms import non_max_suppression
    print("[Trainer] Using NMS from ultralytics.utils.nms")
except ImportError:
    from ultralytics.utils.ops import non_max_suppression
    print("[Trainer] Using NMS from ultralytics.utils.ops")


# ─────────────────────────────────────────────────────────────────────────────
# Default training configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG: Dict[str, Any] = {
    # Dataset
    "dataset_root":  "./data/gtsdb_yolo",
    "num_classes":   43,
    "img_size":      640,
    "batch_size":    4,         # Keep low for laptop (2-8)
    "num_workers":   2,

    # Model
    "mode":          "m3",      # m1, m2, or m3
    "yolo_weights":  "yolov8n.pt",
    "fusion_dim":    256,
    "num_cross_heads": 8,
    "num_ctx_heads": 8,
    "dropout":       0.1,

    # Phase 1 / 2 training (DINO frozen)
    "phase1_epochs": 50,
    "phase1_lr":     1e-4,
    "phase1_wd":     5e-4,

    # Phase 3 training (DINO partial unfreeze, optional)
    "phase3_epochs": 20,
    "phase3_lr":     1e-5,
    "phase3_wd":     5e-4,
    "dino_unfreeze_n": 2,       # Top N blocks to unfreeze

    # Regularization
    "grad_clip":     10.0,
    "warmup_epochs": 3,
    "lr_scheduler":  "cosine",  # 'cosine' or 'step'

    # Checkpointing
    "save_dir":      "./runs",
    "run_name":      "hybrid_m3",
    "save_every":    5,         # Save checkpoint every N epochs
    "early_stop_patience": 20,

    # Misc
    "seed": 42,
    "use_amp": True,            # Mixed precision (auto-disabled on CPU)
    "log_interval": 10,         # Log every N batches
}


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Full training orchestrator for the Hybrid Detector.

    Usage:
        trainer = Trainer(config)
        trainer.train()
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self._setup()

    def _setup(self) -> None:
        cfg = self.config

        # Seed
        torch.manual_seed(cfg["seed"])

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Trainer] Using device: {self.device}")

        # Save directory
        self.save_dir = Path(cfg["save_dir"]) / cfg["run_name"]
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        with open(self.save_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.save_dir / "tb_logs"))

        # DataLoaders
        print("[Trainer] Building dataloaders...")
        self.train_loader = build_dataloader(
            root        = cfg["dataset_root"],
            split       = "train",
            img_size    = cfg["img_size"],
            batch_size  = cfg["batch_size"],
            num_workers = cfg["num_workers"],
            augment     = True,
        )
        self.val_loader = build_dataloader(
            root        = cfg["dataset_root"],
            split       = "val",
            img_size    = cfg["img_size"],
            batch_size  = cfg["batch_size"],
            num_workers = cfg["num_workers"],
            augment     = False,
        )

        # Model
        print(f"[Trainer] Building HybridDetector (mode={cfg['mode']})...")
        self.model = HybridDetector(
            mode          = cfg["mode"],
            yolo_weights  = cfg["yolo_weights"],
            num_classes   = cfg["num_classes"],
            img_size      = cfg["img_size"],
            fusion_dim    = cfg["fusion_dim"],
            num_cross_heads = cfg["num_cross_heads"],
            num_ctx_heads = cfg["num_ctx_heads"],
            dropout       = cfg["dropout"],
            dino_frozen   = True,
        ).to(self.device)

        # Loss
        self.criterion = HybridDetectionLoss(self.model)

        # AMP
        use_amp = cfg["use_amp"] and torch.cuda.is_available()
        self.scaler = GradScaler() if use_amp else None
        self.use_amp = use_amp
        print(f"[Trainer] Mixed precision (AMP): {use_amp}")

        # Metrics
        self.train_loss_tracker = LossTracker()
        self.val_metrics = DetectionMetrics(num_classes=cfg["num_classes"])

        # State
        self.best_map  = 0.0
        self.no_improve = 0
        self.global_step = 0

    # ─────────────────────────────────────────────────────────────────────
    # Main training entry point
    # ─────────────────────────────────────────────────────────────────────

    def train(self) -> None:
        """Run the full phased training pipeline."""
        cfg = self.config

        # ── Phase 1+2: DINO frozen ────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  PHASE 1/2: Training with frozen DINO")
        print(f"  Epochs: {cfg['phase1_epochs']}")
        print(f"{'='*60}")

        self.model.set_phase(1)
        self._run_phase(
            phase    = "phase1",
            n_epochs = cfg["phase1_epochs"],
            lr       = cfg["phase1_lr"],
            wd       = cfg["phase1_wd"],
        )

        # ── Phase 3: Optional DINO partial unfreeze ───────────────────
        if cfg["phase3_epochs"] > 0 and cfg["mode"] != MODE_M1:
            print(f"\n{'='*60}")
            print(f"  PHASE 3: Fine-tuning with partial DINO unfreeze")
            print(f"  Unfreeze top {cfg['dino_unfreeze_n']} DINO blocks")
            print(f"  Epochs: {cfg['phase3_epochs']}")
            print(f"{'='*60}")

            self.model.set_phase(3, dino_unfreeze_n=cfg["dino_unfreeze_n"])
            self.no_improve = 0   # Reset early stopping

            self._run_phase(
                phase    = "phase3",
                n_epochs = cfg["phase3_epochs"],
                lr       = cfg["phase3_lr"],
                wd       = cfg["phase3_wd"],
            )

        self.writer.close()
        print(f"\n[Trainer] Training complete. Best mAP@0.5: {self.best_map:.4f}")
        print(f"[Trainer] Results saved to: {self.save_dir}")

    # ─────────────────────────────────────────────────────────────────────
    # Phase runner
    # ─────────────────────────────────────────────────────────────────────

    def _run_phase(
        self,
        phase: str,
        n_epochs: int,
        lr: float,
        wd: float,
    ) -> None:
        cfg = self.config

        # Build optimizer for current trainable params
        optimizer = optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr, weight_decay=wd,
        )

        # LR Scheduler
        if cfg["lr_scheduler"] == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs, eta_min=lr * 0.01
            )
        else:
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=n_epochs // 3, gamma=0.5
            )

        warmup_iters = cfg["warmup_epochs"] * len(self.train_loader)
        self.global_step = 0   # Reset per phase so warmup triggers correctly

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()

            # ── Train epoch ───────────────────────────────────────────
            train_loss = self._train_epoch(
                optimizer, warmup_iters, epoch, phase, base_lr=lr
            )

            # ── Validation epoch ──────────────────────────────────────
            val_results = self._val_epoch(epoch)

            # ── LR step ───────────────────────────────────────────────
            current_lr = optimizer.param_groups[0]["lr"]
            if epoch > cfg["warmup_epochs"]:
                scheduler.step()

            # ── Logging ───────────────────────────────────────────────
            elapsed = time.time() - t0
            map50   = val_results["mAP50"]
            prec    = val_results["precision"]
            rec     = val_results["recall"]

            print(
                f"[{phase.upper()} E{epoch:03d}/{n_epochs}] "
                f"loss={train_loss:.4f}  "
                f"mAP50={map50:.4f}  P={prec:.4f}  R={rec:.4f}  "
                f"lr={current_lr:.2e}  t={elapsed:.1f}s"
            )

            self.writer.add_scalar(f"{phase}/train_loss", train_loss, epoch)
            self.writer.add_scalar(f"{phase}/mAP50",      map50,      epoch)
            self.writer.add_scalar(f"{phase}/precision",  prec,       epoch)
            self.writer.add_scalar(f"{phase}/recall",     rec,        epoch)
            self.writer.add_scalar(f"{phase}/lr",         current_lr, epoch)

            # ── Checkpoint ────────────────────────────────────────────
            is_best = map50 > self.best_map
            if is_best:
                self.best_map = map50
                self.no_improve = 0
                self._save_checkpoint("best.pt", epoch, val_results)
            else:
                self.no_improve += 1

            if epoch % cfg["save_every"] == 0:
                self._save_checkpoint(f"{phase}_epoch{epoch:03d}.pt", epoch, val_results)

            # ── Early stopping ────────────────────────────────────────
            if self.no_improve >= cfg["early_stop_patience"]:
                print(f"[Trainer] Early stopping after {self.no_improve} epochs without improvement.")
                break

    # ─────────────────────────────────────────────────────────────────────
    # Training epoch
    # ─────────────────────────────────────────────────────────────────────

    def _train_epoch(
        self,
        optimizer: optim.Optimizer,
        warmup_iters: int,
        epoch: int,
        phase: str,
        base_lr: float = 1e-3,
    ) -> float:
        cfg = self.config
        self.model.train()
        self.train_loss_tracker.reset()

        for batch_idx, (imgs, targets) in enumerate(self.train_loader):
            self.global_step += 1

            # Warmup LR disabled per user request
            # if self.global_step <= warmup_iters:
            #     alpha = self.global_step / warmup_iters
            #     for g in optimizer.param_groups:
            #         g["lr"] = base_lr * alpha

            imgs = imgs.to(self.device)
            targets = [t.to(self.device) for t in targets]

            optimizer.zero_grad()

            if self.use_amp:
                with autocast(device_type=self.device.type):
                    out = self.model(imgs)
                    loss, loss_dict = self.criterion(
                        out["predictions"], targets, len(imgs)
                    )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg["grad_clip"]
                )
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                out = self.model(imgs)
                loss, loss_dict = self.criterion(
                    out["predictions"], targets, len(imgs)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg["grad_clip"]
                )
                optimizer.step()

            self.train_loss_tracker.update({"total": loss.item(), **loss_dict})

            if batch_idx % cfg["log_interval"] == 0:
                avgs = self.train_loss_tracker.average()
                print(
                    f"  Batch {batch_idx:4d}/{len(self.train_loader)} | "
                    f"loss={avgs['total']:.4f} "
                    f"box={avgs.get('box', 0):.4f} "
                    f"cls={avgs.get('cls', 0):.4f}"
                )

        return self.train_loss_tracker.average().get("total", 0.0)

    # ─────────────────────────────────────────────────────────────────────
    # Validation epoch
    # ─────────────────────────────────────────────────────────────────────

    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        self.val_metrics.reset()

        with torch.no_grad():
            for imgs, targets in self.val_loader:
                imgs    = imgs.to(self.device)
                targets = [t.to(self.device) for t in targets]

                out  = self.model(imgs)
                preds_raw = out["predictions"]

                # Post-process raw predictions to (M, 6) [x1,y1,x2,y2,conf,cls]
                # Use low conf_thresh so detections survive NMS during early training
                # (model starts with conf ≈ 0.01 due to prior-prob bias init)
                preds_nms = self._postprocess(preds_raw, self.config["img_size"], conf_thresh=0.005)
                self.val_metrics.update(preds_nms, targets, self.config["img_size"])

        return self.val_metrics.compute()

    # ─────────────────────────────────────────────────────────────────────
    # Post-processing (raw logits → NMS boxes)
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _postprocess(
        preds: Any,
        img_size: int,
        conf_thresh: float = 0.25,
        nms_thresh:  float = 0.45,
    ) -> List[torch.Tensor]:
        """
        Convert raw YOLO head output to per-image list of [x1,y1,x2,y2,conf,cls].
        
        Custom implementation that avoids Ultralytics NMS timeout issues
        during early training when many anchors have similar low confidence.
        """
        import torchvision
        
        # Get the decoded tensor [B, 4+nc, 8400]
        if isinstance(preds, (list, tuple)):
            decoded = preds[0] if isinstance(preds[0], torch.Tensor) else preds
        else:
            decoded = preds
            
        if decoded.dim() == 2:
            decoded = decoded.unsqueeze(0)
            
        batch_size = decoded.shape[0]
        nc = decoded.shape[1] - 4  # number of classes
        results = []
        
        for bi in range(batch_size):
            pred = decoded[bi]  # [4+nc, 8400]
            boxes_cxcywh = pred[:4, :].T  # [8400, 4] - [cx, cy, w, h] from Detect head
            scores_all = pred[4:, :].T     # [8400, nc]
            
            # Convert xywh (center) → xyxy
            cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
            boxes_xyxy = torch.stack([
                cx - w / 2,  # x1
                cy - h / 2,  # y1
                cx + w / 2,  # x2
                cy + h / 2,  # y2
            ], dim=1)  # [8400, 4]
            
            # Get max class score per anchor
            max_scores, class_ids = scores_all.max(dim=1)  # [8400]
            
            # Filter by confidence
            mask = max_scores > conf_thresh
            if mask.sum() == 0:
                results.append(torch.zeros((0, 6), device=decoded.device))
                continue
            
            boxes = boxes_xyxy[mask]      # [N, 4] xyxy pixel coords
            confs = max_scores[mask]      # [N]
            cls = class_ids[mask].float() # [N]
            
            # Limit to top 1000 candidates before NMS
            if len(confs) > 1000:
                topk_idx = confs.topk(1000).indices
                boxes = boxes[topk_idx]
                confs = confs[topk_idx]
                cls = cls[topk_idx]
            
            # Clamp boxes to valid range
            boxes[:, 0::2].clamp_(0, img_size)
            boxes[:, 1::2].clamp_(0, img_size)
            
            # Apply torchvision NMS (no timeout)
            keep = torchvision.ops.nms(boxes, confs, nms_thresh)
            keep = keep[:100]  # max detections
            
            out = torch.cat([
                boxes[keep],
                confs[keep].unsqueeze(1),
                cls[keep].unsqueeze(1),
            ], dim=1)  # [M, 6]
            
            results.append(out)
        
        return results

    # ─────────────────────────────────────────────────────────────────────
    # Checkpointing
    # ─────────────────────────────────────────────────────────────────────

    def _save_checkpoint(
        self,
        filename: str,
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        ckpt = {
            "epoch":     epoch,
            "model":     self.model.state_dict(),
            "config":    self.config,
            "metrics":   metrics,
            "best_map":  self.best_map,
        }
        path = self.save_dir / filename
        torch.save(ckpt, path)
        print(f"  [Checkpoint] Saved: {path}  (mAP50={metrics.get('mAP50', 0):.4f})")

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_path: str,
        config_override: Optional[Dict] = None,
    ) -> "Trainer":
        """Load a trainer from checkpoint for resume or evaluation."""
        ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg  = {**ckpt["config"], **(config_override or {})}
        trainer = cls(cfg)
        trainer.model.load_state_dict(ckpt["model"])
        trainer.best_map = ckpt.get("best_map", 0.0)
        print(f"[Trainer] Loaded checkpoint from {ckpt_path} (epoch={ckpt['epoch']})")
        return trainer
