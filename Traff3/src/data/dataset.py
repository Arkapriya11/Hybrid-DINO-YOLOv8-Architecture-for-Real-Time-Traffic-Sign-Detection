"""
src/data/dataset.py
-------------------
PyTorch Dataset and DataLoader for the GTSDB YOLO-formatted dataset.

Provides:
  - GTSDBDataset:    Loads images + YOLO-format labels with augmentation.
  - build_dataloader: Returns train/val/test DataLoaders.

Augmentations (training only):
  - Horizontal flip
  - Brightness / contrast jitter
  - Random scaling with padding
"""

import os
import random
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────
# Collate function (handles variable annotation counts)
# ─────────────────────────────────────────────

def collate_fn(batch):
    """
    Custom collate that packs variable-length label tensors.
    Each label tensor: (N, 5) where row = [class_id, x_c, y_c, w, h].
    Returns: images (B,3,H,W), list of label tensors.
    """
    imgs, targets = zip(*batch)
    return torch.stack(imgs, 0), list(targets)


# ─────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────

class GTSDBDataset(Dataset):
    """
    YOLO-format GTSDB dataset loader.

    Directory structure expected:
        root/
          images/{split}/*.jpg
          labels/{split}/*.txt
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 640,
        augment: bool = False,
        max_det: int = 100,
    ):
        self.root     = Path(root)
        self.split    = split
        self.img_size = img_size
        self.augment  = augment
        self.max_det  = max_det

        img_dir = self.root / "images" / split
        lbl_dir = self.root / "labels" / split

        if not img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        # Collect all image paths that have a matching label file
        self.samples: List[Tuple[Path, Path]] = []
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if lbl_path.exists():
                self.samples.append((img_path, lbl_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid image-label pairs found in {img_dir}")

        print(f"[GTSDBDataset] split={split}, samples={len(self.samples)}, augment={augment}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, lbl_path = self.samples[idx]

        # ── Load image ──────────────────────────────────────────────
        img = cv2.imread(str(img_path))
        if img is None:
            # Fallback: blank image
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ── Resize to img_size x img_size ───────────────────────────
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # ── Load labels ─────────────────────────────────────────────
        labels = self._load_labels(lbl_path)  # (N, 5) float32

        # ── Augmentation (training only) ─────────────────────────────
        if self.augment:
            img, labels = self._augment(img, labels)

        # ── To tensor & normalize ────────────────────────────────────
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img_tensor = self._normalize(img_tensor)

        label_tensor = torch.tensor(labels, dtype=torch.float32) if len(labels) > 0 \
            else torch.zeros((0, 5), dtype=torch.float32)

        return img_tensor, label_tensor

    # ─────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────

    def _load_labels(self, lbl_path: Path) -> np.ndarray:
        """Read YOLO txt labels. Returns (N, 5) array: [cls, xc, yc, w, h]."""
        lines = lbl_path.read_text().strip().split("\n")
        rows = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                rows.append([float(p) for p in parts])
        return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)

    def _normalize(self, img: torch.Tensor) -> torch.Tensor:
        """ImageNet normalization for DINO branch compatibility."""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (img - mean) / std

    def _augment(self, img: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply training augmentations, keeping bbox validity."""

        # 1. Random horizontal flip (p=0.5)
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            if len(labels):
                labels[:, 1] = 1.0 - labels[:, 1]  # flip x_center

        # 2. Brightness / Contrast jitter
        if random.random() < 0.5:
            alpha = random.uniform(0.7, 1.3)   # contrast
            beta  = random.randint(-30, 30)     # brightness
            img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

        # 3. Random scale + letterbox (p=0.5)
        if random.random() < 0.5:
            scale = random.uniform(0.8, 1.2)
            img, labels = self._random_scale(img, labels, scale)

        return img, labels

    def _random_scale(
        self, img: np.ndarray, labels: np.ndarray, scale: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize image by scale factor, pad back to img_size."""
        H, W = img.shape[:2]
        new_H, new_W = int(H * scale), int(W * scale)
        img_resized = cv2.resize(img, (new_W, new_H))

        # Letterbox back to original size
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        pad_y = max((H - new_H) // 2, 0)
        pad_x = max((W - new_W) // 2, 0)
        crop_H = min(new_H, H)
        crop_W = min(new_W, W)
        canvas[pad_y:pad_y + crop_H, pad_x:pad_x + crop_W] = img_resized[:crop_H, :crop_W]

        # Adjust labels
        if len(labels):
            labels[:, 1] = (labels[:, 1] * crop_W + pad_x) / W
            labels[:, 2] = (labels[:, 2] * crop_H + pad_y) / H
            labels[:, 3] = labels[:, 3] * crop_W / W
            labels[:, 4] = labels[:, 4] * crop_H / H
            # Clamp
            labels[:, 1:] = np.clip(labels[:, 1:], 0.001, 0.999)

        return canvas, labels


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────

def build_dataloader(
    root: str,
    split: str,
    img_size: int = 640,
    batch_size: int = 4,
    num_workers: int = 2,
    augment: Optional[bool] = None,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    """
    Build a DataLoader for the specified split.

    Args:
        root:        YOLO-format dataset root directory.
        split:       'train', 'val', or 'test'.
        img_size:    Square input resolution.
        batch_size:  Mini-batch size (keep low for laptop, e.g. 4).
        num_workers: Parallel loading workers.
        augment:     True forces augmentation; None => auto (True for train).
        shuffle:     True forces shuffle; None => auto (True for train).

    Returns:
        DataLoader instance.
    """
    _augment = augment if augment is not None else (split == "train")
    _shuffle  = shuffle if shuffle is not None else (split == "train")

    dataset = GTSDBDataset(
        root=root,
        split=split,
        img_size=img_size,
        augment=_augment,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=_shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
    )
    return loader
