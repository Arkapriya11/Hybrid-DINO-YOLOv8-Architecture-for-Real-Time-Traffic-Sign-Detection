"""
src/utils/metrics.py
---------------------
Evaluation metrics: mAP@0.5, Precision, Recall.

Uses Ultralytics' built-in validation pipeline where possible,
and provides a custom streaming metrics tracker for training loops.
"""

import torch
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# IoU utility
# ─────────────────────────────────────────────────────────────────────────────

def box_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes (xyxy format).
    box1: (N, 4), box2: (M, 4)
    Returns: (N, M) IoU matrix.
    """
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    inter_x1 = torch.max(box1[:, None, 0], box2[None, :, 0])
    inter_y1 = torch.max(box1[:, None, 1], box2[None, :, 1])
    inter_x2 = torch.min(box1[:, None, 2], box2[None, :, 2])
    inter_y2 = torch.min(box1[:, None, 3], box2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h

    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [xc, yc, w, h] -> [x1, y1, x2, y2]."""
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Per-class metrics accumulator
# ─────────────────────────────────────────────────────────────────────────────

class DetectionMetrics:
    """
    Accumulates predictions and ground truths, then computes mAP@0.5.

    Usage:
        metrics = DetectionMetrics(num_classes=43)
        for batch in val_loader:
            preds = model(imgs)       # after NMS: list of (M, 6) [x1,y1,x2,y2,conf,cls]
            gts   = batch_labels      # list of (N, 5) [cls, xc, yc, w, h]
            metrics.update(preds, gts, img_size=640)
        results = metrics.compute()
        print(results)  # mAP, precision, recall per class
    """

    def __init__(self, num_classes: int = 43, iou_threshold: float = 0.5):
        self.nc  = num_classes
        self.iou = iou_threshold
        self.reset()

    def reset(self):
        """Clear accumulated statistics."""
        # Per class: list of (confidence, tp) tuples
        self._tp:  Dict[int, List[Tuple[float, int]]] = defaultdict(list)
        self._n_gt: Dict[int, int] = defaultdict(int)

    def update(
        self,
        preds: List[torch.Tensor],
        targets: List[torch.Tensor],
        img_size: int = 640,
    ) -> None:
        """
        Accumulate one batch of predictions and ground truths.

        Args:
            preds:    List of (M, 6) tensors [x1,y1,x2,y2,conf,cls_id] per image.
                      (After NMS, in pixel coords for img_size x img_size).
            targets:  List of (N, 5) tensors [cls, xc, yc, w, h] (normalized).
            img_size: Image size to scale normalized GT boxes.
        """
        for pred, target in zip(preds, targets):
            # Convert GT from normalized xywh to pixel xyxy
            gt_cls  = target[:, 0].long()
            gt_xywh = target[:, 1:] * img_size
            gt_xyxy = xywh_to_xyxy(gt_xywh)

            for cls_id in gt_cls.unique().tolist():
                self._n_gt[int(cls_id)] += (gt_cls == cls_id).sum().item()

            if len(pred) == 0:
                continue

            # Sort predictions by confidence (descending)
            pred = pred[pred[:, 4].argsort(descending=True)]
            matched_gt = torch.zeros(len(gt_xyxy), dtype=torch.bool)

            for p in pred:
                p_xyxy = p[:4].unsqueeze(0)
                p_conf = float(p[4])
                p_cls  = int(p[5])

                # Find GTs of the same class
                cls_mask = (gt_cls == p_cls)
                if cls_mask.sum() == 0:
                    self._tp[p_cls].append((p_conf, 0))  # FP
                    continue

                gt_for_cls = gt_xyxy[cls_mask]
                ious = box_iou(p_xyxy, gt_for_cls)[0]  # (M,)

                best_iou, best_idx = ious.max(0)

                # Map back to original GT indices
                orig_indices = cls_mask.nonzero(as_tuple=True)[0]
                orig_best    = orig_indices[best_idx]

                if best_iou >= self.iou and not matched_gt[orig_best]:
                    matched_gt[orig_best] = True
                    self._tp[p_cls].append((p_conf, 1))  # TP
                else:
                    self._tp[p_cls].append((p_conf, 0))  # FP

    def compute(self) -> Dict[str, float]:
        """
        Compute mAP@0.5, mean Precision, mean Recall across all classes.

        Returns:
            dict with keys: 'mAP50', 'precision', 'recall', and per-class APs.
        """
        aps  = []
        precs = []
        recs  = []

        for cls_id in range(self.nc):
            n_pos = self._n_gt.get(cls_id, 0)
            items = self._tp.get(cls_id, [])

            if n_pos == 0 or not items:
                continue

            # Sort by confidence
            items.sort(key=lambda x: -x[0])
            confs, tps = zip(*items)
            tps_cum  = np.cumsum(tps)
            fps_cum  = np.cumsum([1 - t for t in tps])
            rec_cur  = tps_cum / (n_pos + 1e-7)
            prec_cur = tps_cum / (tps_cum + fps_cum + 1e-7)

            ap = self._compute_ap(rec_cur, prec_cur)
            aps.append(ap)
            precs.append(prec_cur[-1] if len(prec_cur) else 0.0)
            recs.append(rec_cur[-1]   if len(rec_cur)  else 0.0)

        if not aps:
            return {"mAP50": 0.0, "precision": 0.0, "recall": 0.0}

        return {
            "mAP50":     float(np.mean(aps)),
            "precision": float(np.mean(precs)),
            "recall":    float(np.mean(recs)),
        }

    @staticmethod
    def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
        """Compute AP using 11-point interpolation."""
        ap = 0.0
        for thr in np.arange(0.0, 1.1, 0.1):
            prec_at_thr = precisions[recalls >= thr]
            ap += prec_at_thr.max() if len(prec_at_thr) else 0.0
        return ap / 11.0


# ─────────────────────────────────────────────────────────────────────────────
# Streaming loss tracker for training
# ─────────────────────────────────────────────────────────────────────────────

class LossTracker:
    """Maintains running average of loss values during training."""

    def __init__(self):
        self._sums  = defaultdict(float)
        self._counts = defaultdict(int)

    def update(self, loss_dict: Dict[str, float]) -> None:
        for key, val in loss_dict.items():
            self._sums[key]   += val
            self._counts[key] += 1

    def average(self) -> Dict[str, float]:
        return {
            key: self._sums[key] / max(self._counts[key], 1)
            for key in self._sums
        }

    def reset(self) -> None:
        self._sums.clear()
        self._counts.clear()
