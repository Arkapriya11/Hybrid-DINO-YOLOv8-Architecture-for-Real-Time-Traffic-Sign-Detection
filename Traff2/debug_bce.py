"""
debug_bce.py — Diagnose why raw BCE is ~20000.
Patches the Ultralytics loss internals to print intermediate values.
"""
import torch
from src.model.hybrid_detector import HybridDetector
from src.training.losses import HybridDetectionLoss

model = HybridDetector(mode="m3", num_classes=43, img_size=640)
model.train()
criterion = HybridDetectionLoss(model)

x = torch.randn(2, 3, 640, 640)
targets = [
    torch.tensor([[11., 0.58, 0.53, 0.03, 0.04]]),
    torch.tensor([[4.,  0.55, 0.57, 0.02, 0.03],
                  [9.,  0.55, 0.60, 0.02, 0.03]]),
]
out   = model(x)
preds = out["predictions"]

# --- Patch the internal loss function to print diagnostics ---
import types
from ultralytics.utils.loss import v8DetectionLoss
orig_fn = v8DetectionLoss.get_assigned_targets_and_loss

def patched(self, p, batch):
    import torch
    result = orig_fn(self, p, batch)
    fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor = result[0]
    loss     = result[1]
    
    # Re-run just the cls half to inspect
    pred_scores = p["scores"].permute(0, 2, 1).contiguous()  # (B, 8400, 43)
    print(f"\n  [BCE DIAG] pred_scores shape: {pred_scores.shape}")
    print(f"  [BCE DIAG] pred_scores min/max: {pred_scores.min():.4f} / {pred_scores.max():.4f}")
    print(f"  [BCE DIAG] fg_mask sum (positive anchors): {fg_mask.sum().item()}")
    
    from ultralytics.utils.tal import make_anchors
    anchor_points2, stride_tensor2 = make_anchors(p["feats"], self.stride, 0.5)
    from ultralytics.utils.ops import xywh2xyxy
    from ultralytics.cfg import get_cfg
    batch_size = pred_scores.shape[0]
    dtype = pred_scores.dtype
    imgsz = torch.tensor(p["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
    
    targets_t = torch.cat((batch["batch_idx"].view(-1,1), batch["cls"].view(-1,1), batch["bboxes"]), 1)
    targets_t = self.preprocess(targets_t.to(self.device), batch_size, scale_tensor=imgsz[[1,0,1,0]])
    gt_labels, gt_bboxes = targets_t.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    
    pred_bboxes = self.bbox_decode(anchor_points2, p["boxes"].permute(0,2,1).contiguous())
    _, target_bboxes2, target_scores, fg_mask2, _ = self.assigner(
        pred_scores.detach().sigmoid(),
        (pred_bboxes.detach() * stride_tensor2).type(gt_bboxes.dtype),
        anchor_points2 * stride_tensor2,
        gt_labels, gt_bboxes, mask_gt,
    )
    target_scores_sum = max(target_scores.sum(), 1)
    print(f"  [BCE DIAG] target_scores_sum: {target_scores_sum:.4f}")
    print(f"  [BCE DIAG] target_scores max: {target_scores.max():.4f}")
    
    # What is BCE summed (unnormalised)?
    bce_raw = self.bce(pred_scores, target_scores.to(dtype))
    bce_sum = bce_raw.sum().item()
    bce_norm = bce_sum / target_scores_sum
    print(f"  [BCE DIAG] BCE sum (unnorm): {bce_sum:.2f}")
    print(f"  [BCE DIAG] BCE normalised:   {bce_norm:.2f}  (× hyp.cls={self.hyp.cls})")
    print(f"  [BCE DIAG] Expected loss[1]:  {bce_norm * self.hyp.cls:.2f}")
    print(f"  [BCE DIAG] 8400×43 = {8400*43} total anchor-class pairs")
    print(f"  [BCE DIAG] Mean BCE per pair: {bce_sum / (8400*43*batch_size):.6f}")
    
    return result

v8DetectionLoss.get_assigned_targets_and_loss = patched

loss, loss_dict = criterion(preds, targets, batch_size=2)
print(f"\n  Reported cls_loss (×0.1): {loss_dict['cls']:.2f}")
print(f"  Explanation: normalised by target_scores_sum (not total anchors)")
print(f"  If target_scores_sum is small (~3 GT boxes -> ~3), BCE/3 is large")
