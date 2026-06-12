"""
src/explainability/visualize.py
--------------------------------
Explainability and visualization utilities:

  1. GradCAMVisualizer  – Grad-CAM heatmaps on the fused P3 layer.
  2. AttentionVisualizer – Visualize:
       a. DINO last-layer self-attention maps.
       b. Cross-attention weights (YOLO→DINO).
       c. Context attention maps.
  3. save_visualization  – Save all maps to a grid PNG.

Dependencies:
  pip install grad-cam matplotlib
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import torch
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
from pathlib import Path

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ─────────────────────────────────────────────────────────────────────────────
# 1. Grad-CAM Visualizer
# ─────────────────────────────────────────────────────────────────────────────

class GradCAMVisualizer:
    """
    Computes Grad-CAM heatmaps for the hybrid detector.

    Target layer: The CrossAttentionFusion output projection (last conv-like
    layer before the detection head), which is the final spatial map seen
    by the detector.
    """

    def __init__(self, model: torch.nn.Module):
        """
        Args:
            model: HybridDetector in eval mode on the target device.
        """
        self.model = model

        # Target the context attention output or fallback to YOLO neck C2f
        target_layer = self._find_target_layer()
        self.cam = GradCAM(
            model=model,
            target_layers=[target_layer],
            use_cuda=next(model.parameters()).is_cuda,
        )

    def _find_target_layer(self) -> torch.nn.Module:
        """Locate the best target layer for Grad-CAM."""
        # Try context attention's output FFN layer (last linear in FFN)
        try:
            ctx = self.model.fusion.context_attn.ffn[-2]
            return ctx
        except (AttributeError, TypeError, IndexError):
            pass

        # Fallback: YOLO's last backbone C2f block
        try:
            return self.model.yolo.model.model[9]
        except (AttributeError, IndexError):
            return list(self.model.modules())[-5]

    def generate(
        self,
        img_tensor: torch.Tensor,
        img_np: np.ndarray,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap overlaid on the image.

        Args:
            img_tensor: (1, 3, H, W) normalized input tensor.
            img_np:     (H, W, 3) float32 [0,1] original image for overlay.

        Returns:
            cam_image: (H, W, 3) uint8 visualization.
        """
        grayscale_cam = self.cam(input_tensor=img_tensor)
        grayscale_cam = grayscale_cam[0]     # (H, W)

        # Resize to match img_np
        H, W = img_np.shape[:2]
        cam_resized = cv2_resize_if_needed(grayscale_cam, H, W)

        visualization = show_cam_on_image(img_np, cam_resized, use_rgb=True)
        return visualization


def cv2_resize_if_needed(arr: np.ndarray, H: int, W: int) -> np.ndarray:
    if arr.shape[0] != H or arr.shape[1] != W:
        import cv2
        return cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# 2. Attention Map Visualizer
# ─────────────────────────────────────────────────────────────────────────────

class AttentionVisualizer:
    """
    Visualize attention maps from DINO and the context module.
    """

    @staticmethod
    def dino_attention_map(
        attn: torch.Tensor,
        grid_size: int = 40,
        head_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Convert DINO's last self-attention (B, num_heads, N+1, N+1) to
        a spatial attention map focused on the CLS token.

        Args:
            attn:      (B, H, N+1, N+1) attention weights.
            grid_size: Spatial grid size (40 for 320/8).
            head_idx:  If None, average across heads.

        Returns:
            attn_map: (grid_size, grid_size) float32 heatmap.
        """
        # Focus on CLS token attending to patches: row 0, cols 1:
        cls_attn = attn[0, :, 0, 1:]    # (num_heads, N)

        if head_idx is not None:
            cls_attn = cls_attn[head_idx:head_idx+1]

        # Average over heads
        cls_attn = cls_attn.mean(dim=0).cpu().float().numpy()  # (N,)
        attn_map = cls_attn.reshape(grid_size, grid_size)

        # Normalize to [0, 1]
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        return attn_map

    @staticmethod
    def cross_attention_map(
        weights: torch.Tensor,
        spatial_h: int,
        spatial_w: int,
    ) -> np.ndarray:
        """
        Visualize cross-attention weights (B, H*W, N_dino) as a
        spatial map showing how much each YOLO location attends to DINO.

        Args:
            weights:   (B, H*W, N) cross-attention weights.
            spatial_h: YOLO P3 height.
            spatial_w: YOLO P3 width.

        Returns:
            attn_map: (H, W) float32.
        """
        # Mean attention weight per YOLO spatial position
        attn = weights[0].mean(dim=-1).cpu().float().numpy()  # (H*W,)
        attn_map = attn.reshape(spatial_h, spatial_w)
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        return attn_map

    @staticmethod
    def context_attention_map(
        weights: torch.Tensor,
        spatial_h: int,
        spatial_w: int,
    ) -> np.ndarray:
        """
        Visualize context self-attention weights (B, H*W, H*W).
        Shows the mean outgoing attention per spatial position.
        """
        attn = weights[0].mean(dim=-1).cpu().float().numpy()  # (H*W,)
        attn_map = attn.reshape(spatial_h, spatial_w)
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        return attn_map


# ─────────────────────────────────────────────────────────────────────────────
# 3. Full visualization save
# ─────────────────────────────────────────────────────────────────────────────

def visualize_prediction(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    img_np: np.ndarray,
    save_path: str,
    img_size: int = 640,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Full explainability visualization for a single image.

    Generates and saves a grid of:
      [Original + Detections] [DINO Attention] [Cross-Attention] [Context Attention]

    Args:
        model:       HybridDetector in eval mode.
        img_tensor:  (1, 3, 640, 640) normalized tensor.
        img_np:      (640, 640, 3) float32 [0,1] for visualization.
        save_path:   Path to save the output PNG.
        img_size:    Image resolution.
        conf_thresh: Detection confidence threshold.
        nms_thresh:  NMS IoU threshold.
        class_names: List of class name strings.
    """
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        out = model(img_tensor.to(device), return_aux=True)

    preds_raw = out["predictions"]
    aux       = out["aux"]

    # ── Build figure ─────────────────────────────────────────────────
    n_cols = 4
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    fig.suptitle("Hybrid DINO-YOLOv8 Explainability", fontsize=14, fontweight="bold")

    # 1. Original image with detections
    ax = axes[0]
    _draw_detections(ax, img_np, preds_raw, img_size, conf_thresh, nms_thresh, class_names)
    ax.set_title("Detections")
    ax.axis("off")

    # 2. DINO attention map
    ax = axes[1]
    if model.dino is not None:
        dino_attn = model.dino.get_last_self_attention(img_tensor.to(device))
        dino_map  = AttentionVisualizer.dino_attention_map(
            dino_attn, grid_size=model.dino.grid_size
        )
        _show_heatmap(ax, img_np, dino_map, title="DINO Self-Attention")
    else:
        ax.imshow(img_np)
        ax.set_title("DINO (N/A)")
    ax.axis("off")

    # 3. Cross-attention map (YOLO → DINO)
    ax = axes[2]
    if aux.get("cross_attn_weights") is not None:
        cross_w = aux["cross_attn_weights"]
        cross_map = AttentionVisualizer.cross_attention_map(cross_w, 80, 80)
        _show_heatmap(ax, img_np, cross_map, title="Cross-Attention (YOLO→DINO)")
    else:
        ax.imshow(img_np)
        ax.set_title("Cross-Attention (N/A)")
    ax.axis("off")

    # 4. Context-aware attention map
    ax = axes[3]
    if aux.get("ctx_attn_weights") is not None:
        ctx_w   = aux["ctx_attn_weights"]
        ctx_map = AttentionVisualizer.context_attention_map(ctx_w, 80, 80)
        _show_heatmap(ax, img_np, ctx_map, title="Context Attention")
    else:
        ax.imshow(img_np)
        ax.set_title("Context (N/A for M2)")
    ax.axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Explainability] Saved visualization: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _show_heatmap(
    ax: plt.Axes,
    img_np: np.ndarray,
    attn_map: np.ndarray,
    title: str,
) -> None:
    H, W = img_np.shape[:2]
    # Upsample attention to image size
    heatmap = F.interpolate(
        torch.tensor(attn_map).unsqueeze(0).unsqueeze(0),
        size=(H, W), mode="bilinear", align_corners=False
    ).squeeze().numpy()

    heatmap_colored = cm.jet(heatmap)[:, :, :3]  # (H, W, 3)
    overlay = 0.5 * img_np + 0.5 * heatmap_colored
    overlay = np.clip(overlay, 0, 1)
    ax.imshow(overlay)
    ax.set_title(title)


def _draw_detections(
    ax: plt.Axes,
    img_np: np.ndarray,
    preds_raw: torch.Tensor,
    img_size: int,
    conf_thresh: float,
    nms_thresh: float,
    class_names: Optional[List[str]],
) -> None:
    import matplotlib.patches as patches
    from ultralytics.utils.ops import non_max_suppression

    ax.imshow(img_np)

    try:
        results = non_max_suppression(
            preds_raw if isinstance(preds_raw, torch.Tensor) else preds_raw[0],
            conf_thres=conf_thresh, iou_thres=nms_thresh, max_det=100
        )
        for det in results:
            for *xyxy, conf, cls in det.cpu().tolist():
                x1, y1, x2, y2 = [v / img_size for v in xyxy]
                W, H = img_np.shape[1], img_np.shape[0]
                rect = patches.Rectangle(
                    (x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                    linewidth=2, edgecolor="red", facecolor="none"
                )
                ax.add_patch(rect)
                label = class_names[int(cls)] if class_names else str(int(cls))
                ax.text(x1 * W, y1 * H - 5, f"{label} {conf:.2f}",
                        color="red", fontsize=7, fontweight="bold")
    except Exception as e:
        print(f"  [WARN] Detection visualization failed: {e}")
