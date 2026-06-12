# Hybrid DINO-YOLOv8 for Real-Time Traffic Sign Detection

## Overview

This repository contains the implementation, experiments, and research artifacts for the paper:

**Hybrid DINO-YOLOv8 Architecture for Real-Time Traffic Sign Detection: Integrating Self-Supervised Vision Transformers with Convolutional Object Detection**

The project proposes a novel hybrid object detection framework that combines:

* **YOLOv8n** for efficient real-time object localization
* **DINO ViT-S/8** for self-supervised semantic representation learning
* **Cross-Attention Fusion** for integrating transformer semantics into YOLO feature maps

The objective is to improve traffic sign detection accuracy while maintaining practical real-time performance for autonomous driving and intelligent transportation systems.

---

## Motivation

Traffic sign detection remains challenging because:

* Many sign categories share nearly identical shapes
* Small distant signs contain limited visual information
* Illumination, weather, motion blur, and occlusions affect recognition
* Conventional CNN detectors primarily focus on local spatial features

While YOLOv8 provides excellent localization performance, it lacks strong global semantic reasoning.

DINO Vision Transformers learn rich semantic representations through self-supervised learning and capture long-range contextual information.

This work combines both paradigms through a cross-attention mechanism.

---

## Proposed Architecture

The model consists of three major components:

### 1. YOLOv8n Detection Branch

Input Resolution:

640 × 640 × 3

Produces multi-scale feature maps:

* P3 → 256 × 80 × 80
* P4 → 512 × 40 × 40
* P5 → 512 × 20 × 20

---

### 2. Frozen DINO ViT-S/8 Branch

Input Resolution:

224 × 224 × 3

Outputs:

* 784 patch tokens
* 1 CLS token

Total tokens:

785 × 384 dimensions

The DINO encoder remains frozen throughout training.

---

### 3. Cross-Attention Fusion Module

The fusion module injects semantic information from DINO into YOLO features.

Queries:

* P3 feature tokens

Keys and Values:

* Projected DINO embeddings

Attention:

Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V

The resulting semantic features are added to P3 using a residual connection and normalization layer.

---

### Detection Pipeline

Input Image
↓
YOLOv8 Backbone
↓
P3, P4, P5 Feature Maps
↓
Cross-Attention Fusion (P3 + DINO Tokens)
↓
Enhanced P3
↓
PANet Aggregation
↓
YOLOv8 Detection Head
↓
NMS
↓
Traffic Sign Predictions

---

## Dataset

### German Traffic Sign Detection Benchmark (GTSDB)

Dataset Statistics:

| Attribute           | Value      |
| ------------------- | ---------- |
| Images              | 741        |
| Classes             | 43         |
| Train Split         | 518        |
| Validation Split    | 148        |
| Test Split          | 75         |
| Original Resolution | 1360 × 800 |
| Model Input         | 640 × 640  |

Category Groups:

* Speed Limit Signs
* Prohibitory Signs
* Mandatory Signs
* Warning Signs
* Information Signs

---

## Data Augmentation

The final model uses light augmentation:

* Horizontal Flip
* HSV Color Jitter
* Gaussian Blur
* Mosaic Augmentation
* Scale and Translation Jitter

Heavy augmentation was evaluated but discarded due to reduced validation performance.

---

## Experimental Configurations

### Setup 1

Classical Machine Learning

* Decision Tree
* KNN
* SVM
* Naive Bayes
* ANN

Features:

* HOG
* Color Histograms

---

### Setup 2

Training From Scratch

* 2D CNN
* ResNet-50
* YOLOv5n
* YOLOv8n
* Hybrid DINO-YOLOv8

---

### Setup 3

Transfer Learning

* COCO-pretrained YOLOv8
* ImageNet-pretrained DINO

---

### Setup 4

Full Pretraining

* COCO weights
* Kinetics-400 transfer learning

---

## Results

### Full Pretraining Performance

| Model              | mAP@0.5 | Precision | Recall | F1   |
| ------------------ | ------- | --------- | ------ | ---- |
| Hybrid DINO-YOLOv8 | 85.2    | 85.8      | 85.0   | 85.4 |
| YOLOv8n            | 81.5    | 82.9      | 82.2   | 82.5 |
| YOLOv5n            | 79.3    | 80.6      | 79.9   | 80.3 |
| ResNet-50          | 80.2    | 78.7      | 78.1   | 78.4 |
| RT-DETR            | 82.8    | 83.9      | 83.2   | 83.6 |

### Key Improvement

Hybrid DINO-YOLOv8 achieved:

+3.7 mAP@0.5 improvement over YOLOv8n baseline.

Statistical significance was confirmed using ANOVA testing.

---

## Hardware Configuration

Training Environment:

* GPU: NVIDIA RTX 3050 (6GB VRAM)
* Framework: PyTorch 2.x
* Detector: Ultralytics YOLOv8
* Optimizer: AdamW
* Learning Rate: 1e-4
* Epochs: 100
* Batch Size: 2

---

## Repository Structure

```text
.
├── dataset/
├── models/
│   ├── dino/
│   ├── yolov8/
│   └── fusion/
├── training/
├── evaluation/
├── figures/
├── notebooks/
├── results/
├── paper/
├── requirements.txt
├── train.py
├── evaluate.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/your-username/hybrid-dino-yolov8.git

cd hybrid-dino-yolov8

pip install -r requirements.txt
```

---

## Training

```bash
python train.py
```

---

## Evaluation

```bash
python evaluate.py
```

---

## Research Contributions

* Novel DINO–YOLOv8 Cross-Attention Fusion
* Semantic Enhancement of YOLO Feature Maps
* Extensive Ablation Study
* Transfer Learning Evaluation
* Statistical Significance Analysis
* Real-Time Traffic Sign Detection

---

## Future Work

Potential extensions include:

* DINOv2 integration
* Lightweight deployment on edge devices
* Quantization and pruning
* Real-time video inference
* Multi-modal traffic scene understanding

---

## Authors

Arkapriya Das
IIIT Naya Raipur

Adarsh Anchal
IIIT Naya Raipur

Muskan Baghel
IIIT Naya Raipur

Supervisor:

Dr. Vijaya J
IIIT Naya Raipur

---

## Citation

If you use this work in your research, please cite:

```bibtex
@article{hybriddinoyolov8,
  title={Hybrid DINO-YOLOv8 Architecture for Real-Time Traffic Sign Detection},
  author={Das, Arkapriya and Anchal, Adarsh and Baghel, Muskan and Vijaya, J},
  year={2026}
}
```

---

## License

This project is released for academic and research purposes.
