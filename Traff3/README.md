# Hybrid Self-Supervised Context-Aware Traffic Sign Detection System

> **Mid-Level Fusion of pretrained DINO (ViT-S/8) and YOLOv8** via cross-attention at the P3 scale, with context-aware attention refinement. Trained on the **GTSDB (German Traffic Sign Detection Benchmark)** — 43 classes.

---

## 📐 Architecture

```
Input (640×640)
    ├─→ YOLOv8n Backbone → P3 Feature Map (B, 128, 80, 80)
    └─→ DINO ViT-S/8     → Patch Tokens   (B, 1600, 384)
                                ↓
                    FeatureAlignment (→ shared 256-dim)
                                ↓
               CrossAttentionFusion  [Q=YOLO, K=V=DINO]
               + Residual: F_final = F_yolo + F_fused
                                ↓
               ContextAwareAttention (self-attn on P3)
                                ↓
               YOLOv8 Neck (P4, P5) + Detect Head
                                ↓
          Predictions + Grad-CAM + Attention Maps
```

### Ablation Models
| Model | Architecture | Description |
|-------|-------------|-------------|
| **M1** | YOLOv8n baseline | No fusion |
| **M2** | + DINO Cross-Attention | P3-level semantic injection |
| **M3** | + Context Module | Full model (scene-level context) |

---

## 📦 Project Structure

```
Traff/
 ├── src/
 │   ├── data/
 │   │   ├── gtsdb_preprocessing.py   # GTSDB CSV → YOLO format converter
 │   │   └── dataset.py               # PyTorch Dataset + DataLoader
 │   ├── model/
 │   │   ├── dino_branch.py           # Pretrained DINO ViT-S/8 wrapper
 │   │   ├── yolo_branch.py           # Splittable YOLOv8 backbone/neck/head
 │   │   ├── attention_modules.py     # FusionBlock, CrossAttn, ContextAttn
 │   │   └── hybrid_detector.py       # Master HybridDetector (M1/M2/M3)
 │   ├── training/
 │   │   ├── losses.py                # v8DetectionLoss wrapper
 │   │   └── trainer.py               # Custom PyTorch training loop
 │   ├── utils/
 │   │   └── metrics.py               # mAP@0.5, Precision, Recall
 │   └── explainability/
 │       └── visualize.py             # Grad-CAM + attention visualization
 ├── train.py                         # Training entry point
 ├── evaluate.py                      # Evaluation + visualization
 ├── ablation.py                      # Automated M1/M2/M3 ablation study
 └── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install Dependencies (Python 3.11 required)

```powershell
py -3.11 -m pip install -r requirements.txt
```

### 2. Prepare GTSDB Dataset

Download GTSDB from: https://benchmark.ini.rub.de/?section=gtsdb&subsection=dataset

Place in `./data/gtsdb_raw/` (should contain `.ppm` images + `gt.txt`), then run:

```powershell
py -3.11 src/data/gtsdb_preprocessing.py `
  --raw_dir ./data/gtsdb_raw `
  --output_dir ./data/gtsdb_yolo
```

### 3. Train

```powershell
# Full M3 model (recommended):
py -3.11 train.py --mode m3 --run_name hybrid_m3 --batch_size 4

# Baseline (M1):
py -3.11 train.py --mode m1 --run_name yolov8_baseline --batch_size 4

# Low-memory laptop (batch=2, faster):
py -3.11 train.py --mode m3 --batch_size 2 --phase1_epochs 50
```

### 4. Run Ablation Study

```powershell
py -3.11 ablation.py --dataset_root ./data/gtsdb_yolo --epochs 50
# Results → ./runs/ablation/ablation_results.csv
```

### 5. Evaluate + Visualize

```powershell
py -3.11 evaluate.py `
  --checkpoint ./runs/hybrid_m3/best.pt `
  --split test `
  --visualize `
  --n_vis 10
```

---

## ⚙️ Configuration

Key `train.py` arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `m3` | Model variant: m1/m2/m3 |
| `--batch_size` | `4` | Keep 2–8 for laptop |
| `--phase1_epochs` | `50` | Epochs with frozen DINO |
| `--phase3_epochs` | `20` | Epochs with partial DINO unfreeze |
| `--fusion_dim` | `256` | Cross-attention projection dim |
| `--num_cross_heads` | `8` | Cross-attention heads |
| `--num_ctx_heads` | `8` | Context attention heads |
| `--dino_unfreeze_n` | `2` | DINO top blocks to unfreeze (Phase 3) |

---

## 🔬 Metrics

- **mAP@0.5** (primary metric)
- **Precision** and **Recall** (per class, then averaged)

---

## 📦 Dependencies

- `torch >= 2.1` (Python 3.11)
- `ultralytics >= 8.0` (YOLOv8 components)
- DINO via `torch.hub.load('facebookresearch/dino:main', 'dino_vits8')`
- `grad-cam >= 1.4.8` (explainability)

---

## 📝 Citation

If you use this code, please cite the relevant work:
- DINO: Caron et al., 2021 — Self-Supervised Vision Transformers
- YOLOv8: Ultralytics, 2023  
- GTSDB: Houben et al., 2013
