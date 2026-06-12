# Hybrid DINO-YOLOv8 Traffic Sign Detector — Complete Walkthrough

## 1. What Is This Project?

A **research-grade hybrid object detection system** for traffic sign recognition, fusing two powerful vision models:

| Component | Role |
|-----------|------|
| **YOLOv8n** | Fast, accurate object detection backbone + neck + Detect head |
| **DINO ViT-S/8** | Self-supervised Vision Transformer providing rich semantic features |
| **Cross-Attention Fusion** | Novel mid-level fusion at the P3 feature scale (80×80) |
| **Context-Aware Attention** | Scene-level self-attention for global context |

Trained on **GTSDB** (German Traffic Sign Detection Benchmark) — **43 classes** of traffic signs.

---

## 2. Architecture Deep Dive

```
Input (640×640 RGB)
    ├──→ YOLOv8n Backbone → P3 Feature Map (B, 128, 80, 80)
    └──→ DINO ViT-S/8 (320×320 input) → Patch Tokens (B, 1600, 384)
                                ↓
                    FeatureAlignment (→ shared 256-dim)
                                ↓
                   CrossAttentionFusion [Q=YOLO, K=V=DINO]
                   + Residual: F_final = F_yolo + 0.1 * F_fused
                                ↓
                   ContextAwareAttention (self-attn on P3)
                                ↓
                   YOLOv8 Neck (P4, P5) + Detect Head
                                ↓
                 Predictions + Grad-CAM + Attention Maps
```

### Three Ablation Models

| Model | What It Includes | Purpose |
|-------|-----------------|---------|
| **M1** | YOLOv8n only | Baseline — no fusion at all |
| **M2** | YOLOv8n + DINO + CrossAttention | Tests if DINO features help |
| **M3** | M2 + ContextAwareAttention | Full model — tests scene context |

### Two-Pass Forward (M2/M3)

This is the key architectural trick:

1. **Pass 1 (Capture):** Run standard YOLO forward → hook captures the P3 feature map at layer index ~15
2. **Fusion:** DINO processes the image → produces patch tokens → CrossAttentionFusion merges DINO semantics into YOLO's P3 via Q=YOLO, K=V=DINO cross-attention
3. **Pass 2 (Inject):** Re-run YOLO forward, but a hook **replaces** P3 with the fused version → the neck (P4/P5) and Detect head now see DINO-enriched features

This avoids manually re-implementing YOLO's internal layer routing.

---

## 3. Complete File Inventory

### Root Files

| File | Purpose |
|------|---------|
| [train.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/train.py) | **Main training entry point** — parses args, builds config, calls `Trainer.train()` |
| [evaluate.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/evaluate.py) | Loads a checkpoint, runs inference on test set, computes mAP/P/R, optionally generates explainability visualizations |
| [ablation.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/ablation.py) | Automated M1→M2→M3 ablation study — trains all three and saves a CSV comparison |
| [smoke_test.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/smoke_test.py) | 12-test architecture sanity check (shapes, gradient flow, parameter counts) |
| [download_gtsdb.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/download_gtsdb.py) | Downloads GTSDB from ERDA archive + runs preprocessing |
| [install_deps.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/install_deps.py) | Robust dependency installer with retries |
| [check_zip.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/check_zip.py) | One-off zip integrity checker (used during data download debugging) |
| [requirements.txt](file:///c:/Users/dasar/OneDrive/Desktop/Traff/requirements.txt) | All pip dependencies |
| `yolov8n.pt` | Pre-trained YOLOv8n weights (COCO) |

---

### `src/model/` — Model Architecture

| File | What It Does |
|------|-------------|
| [hybrid_detector.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/model/hybrid_detector.py) | **Master `HybridDetector` nn.Module** — orchestrates YOLO branch, DINO branch, FusionBlock. Handles M1/M2/M3 modes, two-pass forward, phase management (freeze/unfreeze DINO) |
| [yolo_branch.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/model/yolo_branch.py) | **YOLOv8 wrapper** — loads from Ultralytics, auto-probes P3 layer index, adapts Detect head for 43 classes (COCO→GTSDB), provides `capture_p3()` and `forward_from_fused()` hooks |
| [dino_branch.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/model/dino_branch.py) | **DINO ViT-S/8 wrapper** — loads from TorchHub, downsamples input to 320×320, returns patch tokens (B, 1600, 384), supports partial unfreezing for Phase 3 |
| [attention_modules.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/model/attention_modules.py) | **Core novelty modules**: `FeatureAlignment` (projects YOLO 128→256, DINO 384→256), `CrossAttentionFusion` (Q=YOLO, K=V=DINO + learnable residual scale 0.1), `ContextAwareAttention` (self-attention with positional embeddings + FFN), `FusionBlock` (combines all three) |

---

### `src/training/` — Training Pipeline

| File | What It Does |
|------|-------------|
| [trainer.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/training/trainer.py) | **Full training loop** — phased training (Phase 1: DINO frozen → Phase 3: partial DINO unfreeze), AdamW optimizer, cosine LR scheduler, warmup, AMP, gradient clipping (10.0), TensorBoard logging, checkpoint saving (best.pt based on mAP), early stopping |
| [losses.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/training/losses.py) | **Loss wrapper** — bridges custom training loop with Ultralytics `v8DetectionLoss`. Formats per-image targets `[cls, xc, yc, w, h]` → batch format `[batch_idx, cls, xc, yc, w, h]`. Returns box + cls + dfl loss components |

---

### `src/data/` — Data Pipeline

| File | What It Does |
|------|-------------|
| [gtsdb_preprocessing.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/data/gtsdb_preprocessing.py) | Converts raw GTSDB (`.ppm` + `gt.txt` CSV) → YOLO format (resized 640×640 `.jpg` + `.txt` labels). Splits 70/20/10 train/val/test. Generates `dataset.yaml` |
| [dataset.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/data/dataset.py) | `GTSDBDataset` (PyTorch Dataset) — loads images + labels, applies augmentations (hflip, brightness/contrast jitter, random scale), ImageNet normalization for DINO compatibility. `build_dataloader()` factory function |

---

### `src/utils/` and `src/explainability/`

| File | What It Does |
|------|-------------|
| [metrics.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/utils/metrics.py) | `DetectionMetrics` — accumulates predictions/GTs and computes mAP@0.5, Precision, Recall using 11-point AP interpolation. `LossTracker` — running average of loss values during training |
| [visualize.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/explainability/visualize.py) | `GradCAMVisualizer` — Grad-CAM on the fused P3 layer. `AttentionVisualizer` — DINO self-attention, cross-attention, context attention map rendering. `visualize_prediction()` — saves a 4-panel grid (detections + 3 attention maps) |

---

## 4. Dataset Status

> [!TIP]
> **Dataset is READY.** No further preparation needed.

| Split | Images | Labels |
|-------|--------|--------|
| Train | **518** | ✅ matching `.txt` files |
| Val | **148** | ✅ matching `.txt` files |
| Test | **75** | ✅ matching `.txt` files |

- Source: GTSDB (German Traffic Sign Detection Benchmark) — 43 classes
- Format: YOLO (normalized `[cls xc yc w h]`)
- Resolution: 640×640 JPG
- Config: [dataset.yaml](file:///c:/Users/dasar/OneDrive/Desktop/Traff/data/gtsdb_yolo/dataset.yaml) ✅

---

## 5. What Happened — Debugging History (Chronological)

You went through **10+ debugging sessions** over the past ~2 days. Here's what each one addressed:

### Session 1-2: Initial Architecture Build
- Built the full hybrid model (M1/M2/M3)
- Created data pipeline, preprocessing, training loop
- First training attempts revealed problems

### Session 3: Fixing Detection Loss & Detect Head Re-init
**Problem:** Classification loss was exploding at startup.  
**Root cause:** The YOLOv8 Detect head was pre-trained for 80 COCO classes but GTSDB has 43. The `cv3` classification branches in the Detect head still outputted 80-class logits.  
**Fix:** Re-initialized the final `Conv2d` in each `cv3` branch to output 43 channels with proper Kaiming init + zero bias (see `_adapt_head()` in [yolo_branch.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/model/yolo_branch.py#L207-L249)).

### Session 4: Fixing Target Format for v8DetectionLoss
**Problem:** The loss function received targets in the wrong format.  
**Root cause:** Input targets were `[cls, xc, yc, w, h]` but `v8DetectionLoss` expected `batch_dict` format with separate `batch_idx`, `cls`, `bboxes` keys.  
**Fix:** Added `_format_targets()` in [losses.py](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/training/losses.py#L126-L151) that prepends `img_idx` and splits into the dict format. Ensured `cls` is typed as `torch.long`.

### Session 5-6: Debugging Zero Metrics / Stagnant Loss
**Problem:** Loss was non-zero but metrics (mAP, P, R) were stuck at 0.  
**Root cause:** The predictions passed to `v8DetectionLoss` were being decoded/NMS'd before reaching the loss function (the loss expects raw, undecoded feature maps).  
**Fix:** Verified that `self.model(x)` returns raw Detect head output (list of feature map tensors per scale), NOT post-NMS boxes. Added diagnostic print statements to confirm prediction shapes and positive anchor match counts.

### Session 7: Fixing Optimizer / Learning Rate Collapse
**Problem:** Loss was completely flat — the model wasn't learning at all.  
**Root cause:** The learning rate was collapsing to near-zero during warmup. The warmup logic `g["lr"] = g["lr"] * alpha` was multiplicatively applying alpha every batch, causing the LR to shrink to ~1e-15.  
**Fix:** Hard-coded LR to 1e-5 in the training loop, disabled all schedulers/warmup temporarily to confirm the optimizer was functional.

### Session 8: Fixing Warmup LR Logic
**Problem:** Warmup was cumulatively multiplying the LR instead of linearly interpolating.  
**Root cause:** `g["lr"] = g["lr"] * alpha` compounds each batch. Should be `g["lr"] = base_lr * alpha`.  
**Fix:** The warmup logic in the current code at [trainer.py:L321-L324](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/training/trainer.py#L321-L324) still has this bug pattern — see **Critical Issue** below.

### Session 9: Logit Clamping & BCE Normalisation
**Problem:** Classification loss exploding to huge values (>100) even after head re-init.  
**Root cause:** With 43 randomly-initialized class heads and BCEWithLogitsLoss, the initial logits are uncontrolled. Plus, early in training when the model is untrained, the Task-Aligned Assigner assigns very few positive anchors, causing the BCE denominator to be tiny → loss explodes.  
**Fixes applied:**
1. **Logit clamping** on classification scores to `[-20, +20]` range
2. **BCE normalisation floor** — monkey-patching the Ultralytics loss to prevent division by near-zero
3. **Residual scaling factor (0.1)** on the classification loss to let box/DFL loss drive early gradients

### Session 10: Final Consolidation
- Summarized all fixes and confirmed architecture stability
- Verified the smoke test passes
- Ready for real training

---

## 6. Current State

> [!IMPORTANT]
> **The codebase is architecturally complete and stable.** However, there is one remaining issue in the warmup logic, and **no successful training run has completed yet** — every TB log is 88 bytes (empty, just headers).

### ⚠️ Critical Warmup Bug Still Present

In [trainer.py line 324](file:///c:/Users/dasar/OneDrive/Desktop/Traff/src/training/trainer.py#L321-L324):
```python
if self.global_step <= warmup_iters:
    alpha = self.global_step / warmup_iters
    for g in optimizer.param_groups:
        g["lr"] = g["lr"] * alpha    # ← BUG: compounds each step!
```

This should be:
```python
if self.global_step <= warmup_iters:
    alpha = self.global_step / warmup_iters
    base_lr = cfg["phase1_lr"]  # or phase3_lr depending on phase
    for g in optimizer.param_groups:
        g["lr"] = base_lr * alpha    # ← FIX: linear ramp from 0 to base_lr
```

### What's Working ✅
- Dataset fully prepared (518/148/75 train/val/test)
- Model architecture (M1/M2/M3) — builds and runs forward pass
- Detect head properly re-initialized for 43 classes
- Loss wrapper correctly formats targets for v8DetectionLoss
- Smoke test (architectural sanity check) passes
- Gradient flow verified through fusion modules
- Checkpoint saving, TensorBoard, evaluation pipeline all wired up
- Explainability (Grad-CAM, attention maps) ready

### What Hasn't Happened Yet ❌
- **No successful training run** — all previous runs crashed or stalled
- No `best.pt` checkpoint exists
- No mAP/P/R results have been computed

---

## 7. How to Start Training

### Step 0: Fix the Warmup Bug

Before training, the warmup LR bug **must** be fixed. I can fix this for you right now if you approve.

### Step 1: Run a Quick Smoke Test

```powershell
py -3.11 smoke_test.py
```

This validates all 12 architecture checks (shapes, gradient flow, parameter counts). Takes ~2 min.

### Step 2: Start Training (M3 Full Model)

**For your laptop (conservative batch size):**
```powershell
py -3.11 train.py --mode m3 --batch_size 2 --phase1_epochs 50 --phase3_epochs 20 --run_name hybrid_m3 --no_amp
```

**If you have a GPU with ≥6GB VRAM:**
```powershell
py -3.11 train.py --mode m3 --batch_size 4 --phase1_epochs 50 --phase3_epochs 20 --run_name hybrid_m3
```

> [!NOTE]
> - `--no_amp` is recommended if you're on CPU or have had AMP instability issues
> - `batch_size=2` is safe for ~8GB RAM/VRAM
> - Training will run **Phase 1** (50 epochs, DINO frozen, LR=1e-3) then **Phase 3** (20 epochs, top 2 DINO blocks unfrozen, LR=1e-5)
> - Best model saved to `./runs/hybrid_m3/best.pt`
> - TensorBoard logs at `./runs/hybrid_m3/tb_logs/`

### Step 3: Monitor Training

```powershell
# In a separate terminal:
py -3.11 -m tensorboard.main --logdir ./runs/hybrid_m3/tb_logs
```

### Step 4: Evaluate

```powershell
py -3.11 evaluate.py --checkpoint ./runs/hybrid_m3/best.pt --split test --visualize --n_vis 10
```

### Step 5: Full Ablation Study (Optional)

```powershell
py -3.11 ablation.py --dataset_root ./data/gtsdb_yolo --epochs 50
```

---

## 8. Expected Training Behavior

| Metric | Early Training (E1-5) | Mid Training (E15-30) | Late Training (E40-50) |
|--------|----------------------|----------------------|----------------------|
| **Total Loss** | ~15-30 | ~3-8 | ~1-3 |
| **Box Loss** | ~2-5 | ~1-2 | ~0.5-1 |
| **Cls Loss** | ~8-20 | ~1-4 | ~0.5-1.5 |
| **mAP@0.5** | ~0.0-0.05 | ~0.1-0.3 | ~0.3-0.5+ |

> [!WARNING]
> If classification loss exceeds 50+ in the first epoch and doesn't drop, the logit clamping / BCE normalisation fixes from Session 9 may need to be re-applied. Let me know and I'll check.

---

## 9. Summary

You have a **complete, well-structured hybrid detection system** that has been debugged through 10+ sessions. The architecture is sound, the data is ready, and the training pipeline is wired up. The one remaining code fix (warmup LR bug) is trivial. Once that's patched, you can start training immediately.

**Want me to fix the warmup bug and kick off training?**
