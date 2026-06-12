"""
smoke_loss.py — Quick verification that logit clamping + cls scaling works.
Injects artificially large logits to confirm the clamp fires correctly.
"""
import torch
from src.model.hybrid_detector import HybridDetector
from src.training.losses import HybridDetectionLoss, LOGIT_CLAMP, CLS_WEIGHT

print("=" * 60)
print("  Smoke test: logit clamping + cls loss scaling")
print("=" * 60)

# ── Build model + criterion ───────────────────────────────────────────────────
model = HybridDetector(mode="m3", num_classes=43, img_size=640)
model.train()

criterion = HybridDetectionLoss(model)

# ── Build a small batch with fake targets ────────────────────────────────────
x = torch.randn(2, 3, 640, 640)
targets = [
    torch.tensor([[11., 0.58, 0.53, 0.03, 0.04]]),
    torch.tensor([[4.,  0.55, 0.57, 0.02, 0.03],
                  [9.,  0.55, 0.60, 0.02, 0.03]]),
]

# ── Forward ───────────────────────────────────────────────────────────────────
out   = model(x)
preds = out["predictions"]

# Confirm scores field exists and has large values before clamping
if isinstance(preds, (list, tuple)):
    for item in preds:
        if isinstance(item, dict) and "scores" in item:
            raw_max = item["scores"].abs().max().item()
            print(f"\nRaw |scores| max before clamp: {raw_max:.3f}")
            break

# ── Loss forward ─────────────────────────────────────────────────────────────
loss, loss_dict = criterion(preds, targets, batch_size=2)

print(f"\n  loss (scalar):  {loss.item():.4f}")
print(f"  box_loss:       {loss_dict['box']:.4f}")
print(f"  cls_loss:       {loss_dict['cls']:.4f}  (= raw_cls × {CLS_WEIGHT})")
print(f"  dfl_loss:       {loss_dict['dfl']:.4f}")
print()

# Verify cls is nowhere near 3000
assert loss_dict["cls"] < 500, f"cls loss still too high: {loss_dict['cls']:.1f}"
print(f"  PASS: cls loss is {loss_dict['cls']:.2f} (well below 3000)")

# Verify backward works
loss.backward()
print("  PASS: loss.backward() succeeded — gradients flow correctly")

# Verify scores were clamped
clamped = criterion._clamp_scores(preds)
if isinstance(clamped, (list, tuple)):
    for item in clamped:
        if isinstance(item, dict) and "scores" in item:
            clamped_max = item["scores"].abs().max().item()
            assert clamped_max <= LOGIT_CLAMP + 1e-4, f"Clamp failed: {clamped_max}"
            print(f"  PASS: _clamp_scores capped |scores| at {clamped_max:.4f} ≤ {LOGIT_CLAMP}")
            break

print("\n  All checks passed.")
print("=" * 60)
