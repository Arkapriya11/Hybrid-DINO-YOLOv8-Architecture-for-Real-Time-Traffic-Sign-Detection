"""
src/model/hybrid_detector.py
------------------------------
Master nn.Module: Hybrid DINO-YOLOv8 Traffic Sign Detector.

Supports 3 operational modes (for ablation study):
  M1 – YOLOv8 baseline   (no DINO, no fusion)
  M2 – YOLOv8 + DINO     (cross-attention fusion, no context module)
  M3 – Full model         (fusion + context-aware attention)

Forward pass (M2/M3):
  Pass 1: Standard YOLO forward with hook to CAPTURE P3 feature map.
  -- Fusion: DINO tokens + P3 → fused_P3 via FusionBlock --
  Pass 2: YOLO forward again with hook to INJECT fused_P3 in place of P3.
          The downstream neck (P4/P5 paths) and Detect head see fused_P3.

This hook-based design ensures the Detect head always receives all three
feature scales (P3/P4/P5) as expected, without manually re-routing layers.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from src.model.yolo_branch       import YOLOv8Branch
from src.model.dino_branch       import DINOBranch
from src.model.attention_modules import FusionBlock


# Ablation model modes
MODE_M1 = "m1"   # YOLOv8 baseline
MODE_M2 = "m2"   # YOLOv8 + DINO fusion (no context)
MODE_M3 = "m3"   # Full model (fusion + context)


class HybridDetector(nn.Module):
    """
    Dual-branch traffic sign detector.

    Args:
        mode:             'M1', 'M2', or 'M3'.
        yolo_weights:     Path to YOLOv8 .pt checkpoint (default: 'yolov8n.pt').
        num_classes:      Number of detection classes (43 for GTSDB).
        img_size:         Input resolution (640).
        fusion_dim:       Shared cross-attention projection dimension (256).
        num_cross_heads:  Number of cross-attention heads.
        num_ctx_heads:    Number of context attention heads.
        dropout:          Dropout in attention modules.
        dino_frozen:      If True, DINO weights are frozen (Phase 1/2 training).
        dino_unfreeze_n:  Number of DINO top blocks to unfreeze (Phase 3).
    """

    def __init__(
        self,
        mode: str = MODE_M3,
        yolo_weights: str = "yolov8n.pt",
        num_classes: int = 43,
        img_size: int = 640,
        fusion_dim: int = 256,
        num_cross_heads: int = 8,
        num_ctx_heads: int = 8,
        dropout: float = 0.1,
        dino_frozen: bool = True,
        dino_unfreeze_n: int = 0,
    ):
        super().__init__()

        self.mode        = mode.lower()
        self.num_classes = num_classes
        self.img_size    = img_size

        # ── YOLOv8 branch (always present) ───────────────────────────
        self.yolo = YOLOv8Branch(
            model_path  = yolo_weights,
            num_classes = num_classes,
            img_size    = img_size,
        )

        # ── DINO branch (M2, M3 only) ─────────────────────────────────
        if self.mode in (MODE_M2, MODE_M3):
            self.dino = DINOBranch(
                pretrained             = True,
                frozen                 = dino_frozen,
                num_blocks_to_unfreeze = dino_unfreeze_n,
            )
        else:
            self.dino = None

        # ── Fusion block (M2, M3) ──────────────────────────────────────
        if self.mode in (MODE_M2, MODE_M3):
            self.fusion = FusionBlock(
                yolo_channels   = self.yolo.p3_channels,
                dino_dim        = 384,            # ViT-S/8 embed dim
                fusion_dim      = fusion_dim,
                num_cross_heads = num_cross_heads,
                num_ctx_heads   = num_ctx_heads,
                ffn_ratio       = 4,
                dropout         = dropout,
                use_context     = (self.mode == MODE_M3),
            )
        else:
            self.fusion = None

        self._print_summary()

    # ─────────────────────────────────────────────────────────────────────
    # Forward pass
    # ─────────────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            x:          Input image batch (B, 3, H, W).
            return_aux: If True, include attention maps in output dict.

        Returns:
            dict with keys:
              'predictions': raw YOLO detection output (for loss fn).
              'aux'        : dict of attention maps (only if return_aux=True).
        """
        aux = {}

        # ── Mode M1: Standard YOLOv8 forward ─────────────────────────
        if self.mode == MODE_M1:
            preds = self.yolo.full_forward(x)
            return {"predictions": preds, "aux": aux}

        # ── Modes M2 / M3: Two-pass dual-branch forward ───────────────

        # Pass 1: Capture P3 from the standard YOLO forward.
        #         (Grad flows through pass 2 only; train-mode uses both.)
        p3_captured, save_mirror = self.yolo.capture_p3(x)
        # Note: capture_p3 uses torch.no_grad() internally for efficiency
        # during validation. During training we need grads through pass 2.

        # DINO → patch tokens (B, N, 384)
        dino_tokens = self.dino(x)

        # Fusion: CrossAttention + optional Context
        fused_p3, fusion_aux = self.fusion(p3_captured, dino_tokens)

        if return_aux:
            aux["cross_attn_weights"] = fusion_aux.get("cross_attn_weights")
            aux["ctx_attn_weights"]   = fusion_aux.get("ctx_attn_weights")
            aux["yolo_p3_orig"]       = p3_captured.detach()
            aux["fused_p3"]           = fused_p3.detach()
            aux["dino_tokens"]        = dino_tokens.detach()

        # Pass 2: Re-run YOLO, injecting fused_p3 at the P3 hook point.
        #         This pass carries gradients for training.
        preds = self.yolo.forward_from_fused(x, fused_p3, save_mirror)

        return {"predictions": preds, "aux": aux}

    # ─────────────────────────────────────────────────────────────────────
    # Phase management
    # ─────────────────────────────────────────────────────────────────────

    def set_phase(self, phase: int, dino_unfreeze_n: int = 2) -> None:
        """
        Configure training phase.

        Phase 1/2: DINO frozen, all other parameters trainable.
        Phase 3:   Unfreeze top N DINO blocks; lower LR needed externally.
        """
        if phase in (1, 2):
            if self.dino is not None:
                self.dino.set_frozen(frozen=True)
            print(f"[HybridDetector] Phase {phase}: DINO fully frozen.")
        elif phase == 3:
            if self.dino is not None:
                self.dino.set_frozen(frozen=True, num_blocks_to_unfreeze=dino_unfreeze_n)
            print(f"[HybridDetector] Phase 3: DINO top {dino_unfreeze_n} blocks unfrozen.")
        else:
            raise ValueError(f"Unknown phase: {phase}")

    def count_parameters(self) -> Dict[str, Dict[str, int]]:
        """Return parameter counts by component."""
        def _count(module):
            return {
                "total":     sum(p.numel() for p in module.parameters()),
                "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
            }

        counts = {"yolo": _count(self.yolo)}
        if self.dino   is not None: counts["dino"]   = _count(self.dino)
        if self.fusion is not None: counts["fusion"] = _count(self.fusion)
        counts["all"] = {
            "total":     sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        return counts

    def _print_summary(self) -> None:
        counts = self.count_parameters()
        print(f"\n{'='*56}")
        print(f"  HybridDetector  [mode = {self.mode.upper()}]")
        print(f"{'='*56}")
        for name, cnt in counts.items():
            if name != "all":
                print(f"  {name:8s}: {cnt['total']:>12,} params | "
                      f"{cnt['trainable']:>12,} trainable")
        print(f"  {'─'*52}")
        a = counts["all"]
        print(f"  {'TOTAL':8s}: {a['total']:>12,} params | "
              f"{a['trainable']:>12,} trainable")
        print(f"{'='*56}\n")
