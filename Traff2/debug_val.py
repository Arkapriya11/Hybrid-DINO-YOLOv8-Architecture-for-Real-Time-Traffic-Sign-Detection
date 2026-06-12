"""
debug_val.py  (v2 — handles eval-mode tuple output, ultralytics 8.4.x)
─────────────────────────────────────────────────────────────────────────────
Diagnoses the complete validation pipeline step by step.
"""

import torch
from src.model.hybrid_detector import HybridDetector
from src.training.trainer import Trainer
from src.data.dataset import build_dataloader
from src.utils.metrics import xywh_to_xyxy, box_iou
from ultralytics.utils.nms import non_max_suppression

DEVICE    = torch.device("cpu")
IMG_SIZE  = 640
N_CLASSES = 43

print("=" * 60)
print("  DEBUG: Validation Pipeline")
print("=" * 60)

# ── 1. Model ──────────────────────────────────────────────────────────────────
print("\n[1] Loading model (m3, eval mode)...")
model = HybridDetector(mode="m3", num_classes=N_CLASSES, img_size=IMG_SIZE)
model.eval().to(DEVICE)

# ── 2. One val batch ──────────────────────────────────────────────────────────
print("[2] Loading one val batch...")
val_loader = build_dataloader(
    root="./data/gtsdb_yolo", split="val",
    img_size=IMG_SIZE, batch_size=2, num_workers=0, augment=False
)
imgs, targets = next(iter(val_loader))
imgs    = imgs.to(DEVICE)
targets = [t.to(DEVICE) for t in targets]

print(f"    imgs shape:   {imgs.shape}")
for i, t in enumerate(targets):
    print(f"    targets[{i}]: {t}   (format: [cls xc yc w h], normalised)")

# ── 3. Raw predictions (BEFORE NMS) ──────────────────────────────────────────
print("\n[3] Raw predictions BEFORE NMS...")
with torch.no_grad():
    out       = model(imgs)
    preds_raw = out["predictions"]

print(f"    Type: {type(preds_raw)}")
if isinstance(preds_raw, (list, tuple)):
    for i, p in enumerate(preds_raw):
        if isinstance(p, torch.Tensor):
            print(f"    [{i}] shape={p.shape}  min={p.min():.4f}  max={p.max():.4f}")
        elif isinstance(p, dict):
            print(f"    [{i}] dict keys={list(p.keys())}")
            for k, v in p.items():
                if isinstance(v, torch.Tensor):
                    print(f"         '{k}' shape={v.shape}")

# Identify the decoded tensor (first element if tuple)
if isinstance(preds_raw, (list, tuple)) and isinstance(preds_raw[0], torch.Tensor):
    pred_tensor = preds_raw[0]   # (B, 4+nc, 8400)
elif isinstance(preds_raw, torch.Tensor):
    pred_tensor = preds_raw
else:
    pred_tensor = None

if pred_tensor is not None:
    print(f"\n    Decoded pred tensor per image (first): {pred_tensor[0].shape}")
    # Coords are dimensions 0-3, class scores are 4 onwards
    coords = pred_tensor[0, :4, :]     # (4, 8400)
    scores = pred_tensor[0, 4:, :]     # (nc, 8400)
    conf_per_anchor, cls_per_anchor = scores.max(0)
    print(f"    Coord range (img0):  x range [{coords[0].min():.1f}, {coords[0].max():.1f}]  "
          f"y range [{coords[1].min():.1f}, {coords[1].max():.1f}]")
    print(f"    Conf stats (img0):   max={conf_per_anchor.max():.4f}  "
          f"mean={conf_per_anchor.mean():.6f}  "
          f"#>0.01={(conf_per_anchor>0.01).sum().item()}  "
          f"#>0.25={(conf_per_anchor>0.25).sum().item()}")
    print(f"    Top-5 confs:  {conf_per_anchor.topk(5).values.tolist()}")
    print(f"    Top-5 cls IDs:{cls_per_anchor[conf_per_anchor.topk(5).indices].tolist()}")
    # Check coord format: are they in pixel-scale xywh or xyxy?
    print(f"\n    Coord sample (first 3 anchors, img0):")
    for j in range(3):
        c = coords[:, j].tolist()
        print(f"      anchor {j}: {[f'{v:.2f}' for v in c]}  "
              f"(if xywh: cx={c[0]:.1f} cy={c[1]:.1f} w={c[2]:.1f} h={c[3]:.1f})")

# ── 4. NMS at multiple thresholds ─────────────────────────────────────────────
print("\n[4] NMS at various confidence thresholds...")
if pred_tensor is not None:
    for conf_thr in [0.25, 0.10, 0.01, 0.001]:
        nms_results = non_max_suppression(
            pred_tensor, conf_thres=conf_thr, iou_thres=0.45, max_det=300
        )
        counts = [len(r) for r in nms_results]
        print(f"    conf={conf_thr:.3f}:  dets per image = {counts}  (total={sum(counts)})")
        if sum(counts) > 0 and conf_thr <= 0.01:
            # Show a sample detection
            for i, r in enumerate(nms_results):
                if len(r) > 0:
                    print(f"      img{i} sample det [x1,y1,x2,y2,conf,cls]: {r[0].tolist()}")
                    break

# ── 5. Trainer._postprocess (current conf=0.25) ───────────────────────────────
print("\n[5] Trainer._postprocess output (default conf=0.25)...")
nms_default = Trainer._postprocess(preds_raw, img_size=IMG_SIZE)
print(f"    dets per image: {[len(r) for r in nms_default]}")

print("    [5b] With conf=0.001 (minimum threshold)...")
nms_low = Trainer._postprocess(preds_raw, img_size=IMG_SIZE, conf_thresh=0.001)
print(f"    dets per image: {[len(r) for r in nms_low]}")

# ── 6. GT boxes (pixel xyxy) vs prediction coords ─────────────────────────────
print("\n[6] GT boxes vs prediction coordinate check (image 0)...")
t0 = targets[0]
gt_cls   = t0[:, 0].long()
gt_xywh  = t0[:, 1:] * IMG_SIZE     # pixel xywh
gt_xyxy  = xywh_to_xyxy(gt_xywh)   # pixel xyxy
print(f"    GT cls:  {gt_cls.tolist()}")
print(f"    GT xyxy (pixel): {gt_xyxy.round().tolist()}")
print(f"    GT xywh sizes: w={gt_xywh[:, 2].tolist()}  h={gt_xywh[:, 3].tolist()}")

# Are GT coords reasonable?
for i, box in enumerate(gt_xyxy):
    w = (box[2] - box[0]).item()
    h = (box[3] - box[1]).item()
    print(f"    GT[{i}]  x1={box[0]:.1f} y1={box[1]:.1f} x2={box[2]:.1f} y2={box[3]:.1f}  "
          f"size={w:.1f}×{h:.1f}px")

# ── 7. IoU between low-conf predictions and GT ────────────────────────────────
print("\n[7] IoU between low-conf NMS predictions and GT (image 0)...")
if len(nms_low[0]) > 0:
    p_xyxy = nms_low[0][:, :4]
    print(f"    Pred xyxy (first 5):")
    for j, p in enumerate(p_xyxy[:5]):
        print(f"      pred[{j}]: x1={p[0]:.1f} y1={p[1]:.1f} x2={p[2]:.1f} y2={p[3]:.1f}  "
              f"conf={nms_low[0][j,4]:.4f}  cls={int(nms_low[0][j,5])}")
    iou_mat = box_iou(p_xyxy[:5], gt_xyxy)
    print(f"    IoU matrix (preds[:5] vs all GT):\n{iou_mat}")
    print(f"    Max IoU per pred: {iou_mat.max(1).values.tolist()}")
else:
    print("    *** NO predictions survived even at conf=0.001 ***")
    print("    Root cause: model not outputting any confident predictions yet.")
    print("    This is expected at start of training — model needs more epochs.")

# ── 8. Summary ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
if pred_tensor is not None:
    conf_per_anchor, _ = pred_tensor[0, 4:, :].max(0)
    max_conf = conf_per_anchor.max().item()
    n_over_25 = (conf_per_anchor > 0.25).sum().item()
    n_over_01 = (conf_per_anchor > 0.01).sum().item()
    print(f"  Best conf signal: {max_conf:.6f}")
    print(f"  Anchors > 0.25:   {n_over_25}  (need > 0 for mAP > 0 at default threshold)")
    print(f"  Anchors > 0.01:   {n_over_01}")
    if max_conf < 0.01:
        print("\n  DIAGNOSIS: Model output confidence is near zero.")
        print("  This is a symptom of BIG bias initialisation or untrained cls head.")
        print("  The model needs to train longer OR the cls head init bias needs revisiting.")
    elif n_over_25 == 0 and n_over_01 > 0:
        print("\n  DIAGNOSIS: Model has signal but below default NMS threshold (0.25).")
        print("  FIX: Lower --val_conf_thresh to 0.01 or reduce NMS conf in _postprocess.")
    elif n_over_25 > 0:
        print("\n  DIAGNOSIS: Confident predictions exist. Check coord format / class IDs.")
print("=" * 60)
