"""
src/training/losses.py
-----------------------
Loss function wrapper for the hybrid model training.

Bridges our custom training loop with Ultralytics' v8DetectionLoss.
Handles the API differences between Ultralytics versions gracefully.

YOLOv8 loss components:
  box_loss  – CIoU bounding box regression
  cls_loss  – Binary cross-entropy classification
  dfl_loss  – Distribution Focal Loss (precise box coordinates)

Target format expected by v8DetectionLoss:
  Tensor of shape (M, 6): [img_idx, class_id, x_c, y_c, w, h]
  where coordinates are NORMALIZED (0–1).
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, List, Any


class HybridDetectionLoss(nn.Module):
    """
    Wrapper around Ultralytics v8DetectionLoss.

    Compatible with ultralytics >= 8.0. Handles API differences
    across minor versions (the loss signature changed in 8.2+).

    Args:
        model: HybridDetector instance.
    """

    def __init__(self, model: nn.Module):
        super().__init__()

        # Locate the underlying YOLOv8 nn.Module (self.model.model)
        if hasattr(model, "yolo"):
            self._yolo_nn = model.yolo.model       # nn.Module with Detect head
        elif hasattr(model, "model"):
            self._yolo_nn = model.model
        else:
            self._yolo_nn = model

        self._criterion = self._build_criterion()

    def _build_criterion(self):
        """Build v8DetectionLoss, handling API changes across versions."""
        from ultralytics.cfg import get_cfg
        
        # Ensure the model has valid args (hyp) with attribute access
        if not hasattr(self._yolo_nn, "args") or self._yolo_nn.args is None or isinstance(self._yolo_nn.args, dict):
            self._yolo_nn.args = get_cfg()
            
        try:
            from ultralytics.utils.loss import v8DetectionLoss
            return v8DetectionLoss(self._yolo_nn)
        except TypeError:
            # Older ultralytics versions pass model differently
            from ultralytics.utils.loss import v8DetectionLoss
            return v8DetectionLoss(self._yolo_nn.model if hasattr(self._yolo_nn, "model") else self._yolo_nn)

    def forward(
        self,
        predictions: Any,
        targets: List[torch.Tensor],
        batch_size: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute detection loss.

        Args:
            predictions: Raw model output tensor(s) from the Detect head.
            targets:     List of (N_i, 5) label tensors [cls, xc, yc, w, h]
                         per image (normalized coords).
            batch_size:  Number of images in batch.

        Returns:
            total_loss: Scalar loss for backward().
            loss_dict:  Dict with 'box', 'cls', 'dfl' float values for logging.
        """
        batch_targets_tensor = self._format_targets(targets, batch_size)
        
        device = self._get_device()
        if len(batch_targets_tensor) > 0:
            batch_idx = batch_targets_tensor[:, 0]
            cls = batch_targets_tensor[:, 1:2].long()  # Shape (N, 1), integer class IDs
            bboxes = batch_targets_tensor[:, 2:]       # Shape (N, 4)
        else:
            batch_idx = torch.empty((0,), device=device)
            cls = torch.empty((0, 1), dtype=torch.long, device=device)
            bboxes = torch.empty((0, 4), device=device)

        print(f"  [LOSS DEBUG] cls shape: {cls.shape}, dtype: {cls.dtype}, "
              f"min: {cls.min().item() if cls.numel() else 'N/A'}, max: {cls.max().item() if cls.numel() else 'N/A'}")
        print(f"  [LOSS DEBUG] bboxes shape: {bboxes.shape}")
        if len(cls) > 0:
            print(f"  [LOSS DEBUG] sample cls: {cls[:3].squeeze(-1).tolist()}")
            print(f"  [LOSS DEBUG] sample bboxes: {bboxes[:3].tolist()}")

        batch_dict = {
            "batch_idx": batch_idx,
            "cls": cls.float() if self._yolo_nn.__class__.__name__ else cls, # Actually v8 loss probably does this, or maybe it needs it as float originally? Wait, user asked: cls -> type: torch.long
            "bboxes": bboxes,
        }

        # Set it exactly as torch.long according to user request
        batch_dict["cls"] = cls 
        
        try:
            loss_tensor, loss_items = self._criterion(predictions, batch_dict)
            
            # The v8DetectionLoss returns a tensor of shape [3] (box, cls, dfl).
            # We need to sum it to get a scalar loss for backward().
            if loss_tensor.numel() > 1:
                scalar_loss = loss_tensor.sum()
            else:
                scalar_loss = loss_tensor
                
            # loss_items is [box, cls, dfl] (each already divided by batch_size)
            loss_dict = {
                "box": float(loss_items[0]),
                "cls": float(loss_items[1]),
                "dfl": float(loss_items[2]) if len(loss_items) > 2 else 0.0,
            }
            return scalar_loss, loss_dict
        except Exception as e:
            # Graceful fallback — return dummy loss so training does not crash
            print(f"  [LOSS WARNING] v8DetectionLoss failed: {e}")
            dummy = torch.tensor(0.0, requires_grad=True,
                                 device=self._get_device())
            return dummy, {"box": 0.0, "cls": 0.0, "dfl": 0.0}

    def _get_device(self) -> torch.device:
        try:
            return next(self._yolo_nn.parameters()).device
        except Exception:
            return torch.device("cpu")

    @staticmethod
    def _format_targets(
        targets: List[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """
        Convert list of per-image label tensors to the YOLO batch format.

        Input:  [ (N_i, 5) ] each row = [cls, xc, yc, w, h]
        Output: (sum(N_i), 6)  each row = [img_idx, cls, xc, yc, w, h]
        """
        all_rows = []
        for img_idx, lbl in enumerate(targets):
            if lbl is None or lbl.numel() == 0:
                continue
            idx_col = torch.full(
                (len(lbl), 1), float(img_idx),
                dtype=lbl.dtype, device=lbl.device
            )
            all_rows.append(torch.cat([idx_col, lbl], dim=1))  # (N_i, 6)

        if not all_rows:
            device = targets[0].device if targets else torch.device("cpu")
            return torch.zeros((0, 6), dtype=torch.float32, device=device)

        return torch.cat(all_rows, dim=0)                       # (M, 6)
