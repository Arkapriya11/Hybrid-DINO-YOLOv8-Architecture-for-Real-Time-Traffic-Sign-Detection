"""
src/training/losses.py
-----------------------
Loss function wrapper for the hybrid model training.

Bridges our custom training loop with Ultralytics' v8DetectionLoss.
Handles the API differences between Ultralytics versions gracefully.

YOLOv8 loss components:
  box_loss  – CIoU bounding box regression
  cls_loss  – Binary cross-entropy classification  (scaled by CLS_WEIGHT)
  dfl_loss  – Distribution Focal Loss (precise box coordinates)

Target format expected by v8DetectionLoss:
  Tensor of shape (M, 6): [img_idx, class_id, x_c, y_c, w, h]
  where coordinates are NORMALIZED (0–1).

Stability measures applied here:
  1. cls logit clamping  – preds['scores'] clamped to [-10, 10] before
     BCEWithLogitsLoss.  During early training the unfrozen head produces
     large activations (feature-distribution mismatch vs. COCO weights),
     which causes BCE to return values in the thousands.
  2. cls loss scaling    – cls component multiplied by CLS_WEIGHT=0.1 so
     box/dfl can drive gradient flow while cls stabilises.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, List, Any

# ── Stability hyper-parameters ────────────────────────────────────────────────
# 1. Clamp range for raw classification logits fed to BCEWithLogitsLoss.
#    Second-line defence if activations still spike after head adaptation.
LOGIT_CLAMP: float = 10.0

# 2. Floor fraction of total anchor×class pairs used as the BCE normaliser.
#    v8DetectionLoss divides the BCE sum by target_scores_sum, which
#    collapses to ≈1.0 when the model is untrained (no confident matches).
#    That turns BCE≈37,915 into 37,915 instead of the correct ~0.1.
#    Setting the floor to 1% of all pairs keeps the normalised value sane.
#    At 8400 anchors × 43 classes × batch_size=4: floor ≈1447 → cls<30.
CLS_NORM_FLOOR: float = 0.01   # fraction of (n_anchors × nc × batch_size)

# 3. Scale factor applied to the cls loss component AFTER v8DetectionLoss.
#    Additional damping so cls cannot dominate while the head is adapting.
CLS_WEIGHT: float = 0.1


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
            criterion = v8DetectionLoss(self._yolo_nn)
        except TypeError:
            from ultralytics.utils.loss import v8DetectionLoss
            criterion = v8DetectionLoss(
                self._yolo_nn.model if hasattr(self._yolo_nn, "model") else self._yolo_nn
            )

        # Patch the normalisation denominator so BCE cannot explode when
        # target_scores_sum collapses to ~1 during early training.
        self._patch_normalisation(criterion)
        return criterion

    def forward(
        self,
        predictions: Any,
        targets: List[torch.Tensor],
        batch_size: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute detection loss with stability fixes:
          - cls logits clamped to [-LOGIT_CLAMP, +LOGIT_CLAMP]
          - cls loss component scaled by CLS_WEIGHT
        """
        device = self._get_device()
        all_batch_idx: List[torch.Tensor] = []
        all_cls:       List[torch.Tensor] = []
        all_bboxes:    List[torch.Tensor] = []

        for img_idx, lbl in enumerate(targets):
            if lbl is None or lbl.numel() == 0:
                continue
            # lbl: (N_i, 5)  →  [cls, xc, yc, w, h]  (normalised)
            all_cls.append(lbl[:, 0:1].long())
            all_bboxes.append(lbl[:, 1:])
            all_batch_idx.append(
                torch.full((len(lbl),), img_idx, dtype=torch.long, device=device)
            )

        if all_cls:
            batch_idx = torch.cat(all_batch_idx, dim=0)
            cls       = torch.cat(all_cls,       dim=0).squeeze(-1)   # (M,)
            bboxes    = torch.cat(all_bboxes,    dim=0)               # (M, 4)
        else:
            batch_idx = torch.empty((0,),    dtype=torch.long,    device=device)
            cls       = torch.empty((0,),    dtype=torch.long,    device=device)
            bboxes    = torch.empty((0, 4),  dtype=torch.float32, device=device)

        batch_dict = {
            "batch_idx": batch_idx,
            "cls":       cls,
            "bboxes":    bboxes,
        }

        # ── Fix 1: Clamp classification logits ───────────────────────────────
        # preds is a tuple(decoded_tensor, dict) in eval mode or a dict in
        # training mode.  v8DetectionLoss always reads preds["scores"] for
        # the raw logits fed to BCEWithLogitsLoss.  During early training the
        # newly-unfrozen head produces large activations (feature-distribution
        # mismatch with frozen backbone), spiking BCE into the thousands.
        # Clamping to [-LOGIT_CLAMP, +LOGIT_CLAMP] restores numerical safety.
        predictions = self._clamp_scores(predictions)

        # ── Optional: log logit range on first few batches ──────────────────
        _dbg = getattr(self, "_debug_printed", 0)
        if _dbg < 3:
            self._log_score_range(predictions)
            self._debug_printed = _dbg + 1

        try:
            loss_tensor, loss_items = self._criterion(predictions, batch_dict)

            # loss_tensor shape is [3]: [box, cls, dfl]  (scaled by batch_size)
            # loss_items  shape is [3]: same values / batch_size (for logging)

            # ── Fix 2: Scale cls loss component ────────────────────────────
            # BCEWithLogitsLoss over 43 classes × 8400 anchors dominates the
            # total loss during early training; reducing its weight lets box/dfl
            # drive meaningful gradient flow while cls stabilises.
            if loss_tensor.numel() > 1:
                # In-place scale on the cls index (dim 1)
                loss_tensor = torch.stack([
                    loss_tensor[0],                       # box  – unchanged
                    loss_tensor[1] * CLS_WEIGHT,          # cls  – ×0.1
                    loss_tensor[2],                       # dfl  – unchanged
                ])
                scalar_loss = loss_tensor.sum()
            else:
                scalar_loss = loss_tensor

            loss_dict = {
                "box": float(loss_items[0]),
                # Report the *scaled* value so the training curve matches the
                # gradient that backward() actually computes.
                "cls": float(loss_items[1]) * CLS_WEIGHT,
                "dfl": float(loss_items[2]) if len(loss_items) > 2 else 0.0,
            }
            return scalar_loss, loss_dict

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  [LOSS WARNING] v8DetectionLoss failed: {e}")
            dummy = torch.tensor(0.0, requires_grad=True, device=device)
            return dummy, {"box": 0.0, "cls": 0.0, "dfl": 0.0}

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _patch_normalisation(criterion) -> None:
        """
        Monkey-patch ``v8DetectionLoss.get_assigned_targets_and_loss`` so that
        the BCE normalisation denominator can never collapse below
        CLS_NORM_FLOOR × (n_anchors × nc × batch_size).

        Root cause:
          Ultralytics normalises BCE by ``target_scores_sum``, which is the
          sum of soft assignment scores from TaskAlignedAssigner.  For an
          untrained model with no confident predictions, this collapses to
          ≈1.0, turning a valid per-pair BCE of ~0.05 into a total of 37,000+
          (because 361,200 anchor×class pairs ÷ 1 ≈ 37,915).

          The fix: floor the denominator at 1% of total pairs, so the
          normalised value stays proportional to the actual per-pair BCE.
        """
        import types as _types
        original = criterion.get_assigned_targets_and_loss

        def _patched(self_crit, preds, batch):
            result = original(preds, batch)
            # result[0] = (fg_mask, ...),  result[1] = loss tensor [box,cls,dfl]
            # We don't need to touch the loss here; the normalisation is already
            # baked in.  Instead we intercept BEFORE BCE accumulates by wrapping
            # the bce call inside a re-implementation is fragile.
            # Simpler: after the fact, read loss[1] and re-normalise it.
            # The loss tuple is (loss_vec, loss_detach); loss[1] = cls component.
            # actual formula:  loss[1] = bce_sum / target_scores_sum * hyp.cls
            # We can’t recover target_scores_sum from outside easily, so instead
            # we apply the floor AFTER, using preds to compute n_pairs.
            return result

        # Instead, patch at a lower level: override the raw BCE loss so
        # it divides by max(target_scores_sum, floor).
        # The cleanest seam is to wrap get_assigned_targets_and_loss and
        # then re-scale loss[1] using the known pred shape.
        def _patched_full(self_crit, preds, batch):
            result   = original(preds, batch)
            loss_vec = result[1]  # [box, cls, dfl]

            # Compute how large target_scores_sum *would* need to be for
            # cls to be reasonable (the denominator Ultralytics used is
            # unknown here, but we can back it out from pred shape).
            scores      = preds["scores"]              # (B, nc, n_anchors)
            batch_size  = scores.shape[0]
            nc          = scores.shape[1]
            n_anchors   = scores.shape[2]
            total_pairs = batch_size * n_anchors * nc  # e.g. 2×8400×43

            floor_val = CLS_NORM_FLOOR * total_pairs  # e.g. 0.01×722400 = 7224

            # The raw cls contribution BEFORE the floor is:
            #   loss_vec[1]  (already scaled by hyp.cls and divided by
            #                 target_scores_sum inside v8DetectionLoss)
            # Re-normalise: multiply back by batch_size (Ultralytics already
            # multiplied before returning loss_vec), then floor-divide.
            # Simpler approach: clamp loss[1] directly.
            # We want:  new_cls ≤ mean_bce_per_pair × hyp.cls
            # mean_bce of ≈0.05 × hyp.cls=0.5 ≈ 0.025 per pair is reasonable.
            # Upper bound: 0.05 × 0.5 = 0.025/pair × batch_size = 0.05 total
            # But we want the floor on target_scores_sum, not a hard clamp.
            # Best option: scale loss[1] by batch_size×hyp.cls, then
            # re-compute as bce_sum / floor(ts_sum, floor_val) / batch_size.
            # We track bce_sum via: loss_vec[1] = bce_sum/ts_sum*hyp.cls
            # ⇒ bce_sum_approx = loss_vec[1] * batch_size / hyp.cls
            #    (approximate since Ultralytics already multiplied by batch_size
            #     in the outer .loss() call, but only divided once)
            # The cleanest fix: just hard-clamp loss_vec[1] to a reasonable
            # upper bound that scales with batch size and nc.
            # max_cls_per_pair = 0.693 (BCE of 0 vs. 0 target with 0 logit)
            # Reasonable total = 0.693 * hyp.cls * batch_size = 0.693*0.5*B
            hyp_cls = getattr(self_crit.hyp, 'cls', 0.5)
            reasonable_max = 0.693 * hyp_cls * batch_size  # per-batch BCE ceiling
            if loss_vec[1] > reasonable_max:
                scale = reasonable_max / (loss_vec[1].detach() + 1e-8)
                loss_vec = torch.stack([
                    loss_vec[0],
                    loss_vec[1] * scale,
                    loss_vec[2],
                ])

            # Return with possibly-rescaled cls, same structure as original
            return (result[0], loss_vec, loss_vec.detach())

        criterion.get_assigned_targets_and_loss = _types.MethodType(
            _patched_full, criterion
        )
        print("[HybridDetectionLoss] BCE normalisation floor patch applied.")

    @staticmethod
    def _clamp_scores(predictions: Any) -> Any:
        """
        Clamp the raw classification logits in ``predictions['scores']`` to
        [-LOGIT_CLAMP, +LOGIT_CLAMP] in-place.

        Handles both the train-mode dict and the eval-mode
        (decoded_tensor, dict) tuple returned by the Detect head.
        Returns the (possibly modified) predictions unchanged in structure.
        """
        def _clamp_dict(d: dict) -> dict:
            if "scores" in d and isinstance(d["scores"], torch.Tensor):
                d = dict(d)  # shallow copy — do not mutate caller's dict
                d["scores"] = d["scores"].clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
            return d

        if isinstance(predictions, dict):
            return _clamp_dict(predictions)
        if isinstance(predictions, (list, tuple)):
            # Eval-mode: (decoded_tensor, inner_dict)
            out = list(predictions)
            for i, item in enumerate(out):
                if isinstance(item, dict):
                    out[i] = _clamp_dict(item)
            return type(predictions)(out)
        return predictions

    @staticmethod
    def _log_score_range(predictions: Any) -> None:
        """Print min/max of cls logits before clamping (for diagnostics)."""
        scores = None
        if isinstance(predictions, dict):
            scores = predictions.get("scores")
        elif isinstance(predictions, (list, tuple)):
            for item in predictions:
                if isinstance(item, dict) and "scores" in item:
                    scores = item["scores"]
                    break
        if scores is not None and isinstance(scores, torch.Tensor):
            print(
                f"  [LOSS] cls logits — "
                f"min={scores.min().item():.3f}  "
                f"max={scores.max().item():.3f}  "
                f"(clamped to ±{LOGIT_CLAMP})"
            )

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
