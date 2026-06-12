"""
src/model/attention_modules.py
--------------------------------
Core novelty modules implementing the PRD architecture:

  1. FeatureAlignment      – Projects YOLO P3 and DINO tokens to a shared dim.
  2. CrossAttentionFusion  – Q=YOLO, K=V=DINO cross-attention + residual.
  3. ContextAwareAttention – Multi-head self-attention for scene context.

All modules are fully modular, debuggable, and follow standard PyTorch patterns.

Mathematical definitions (from PRD):
  Q = F_yolo_proj  (H*W, D)
  K = F_dino_proj  (N, D)
  V = F_dino_proj  (N, D)
  F_fused  = softmax(QK^T / sqrt(d)) · V  -> (H*W, D)
  F_final  = F_yolo_P3 + F_fused           (residual connection)
  F_context = MultiHeadAttention(F_final)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# 1. Feature Alignment Module
# ─────────────────────────────────────────────────────────────────────────────

class FeatureAlignment(nn.Module):
    """
    Projects YOLO P3 features and DINO patch tokens to a common dimension D.

    YOLO P3:  (B, C_yolo, H, W)  -> flatten spatial -> (B, H*W, D)
    DINO:     (B, N, D_dino)     -> linear            -> (B, N, D)

    Where:
      C_yolo = YOLOv8n P3 channels (128)
      D_dino = DINO ViT-S embed dim (384)
      D      = shared attention dim (configurable, default 256)
      N      = DINO patch count (1600 for 320x320 / 8 patch)
    """

    def __init__(
        self,
        yolo_channels: int,
        dino_dim: int,
        fusion_dim: int,
        dropout: float = 0.1,
    ):
        """
        Args:
            yolo_channels: Channel count of the P3 feature map.
            dino_dim:      DINO embedding dimension (384 for ViT-S/8).
            fusion_dim:    Shared projection dimension D.
            dropout:       Dropout on projections.
        """
        super().__init__()
        self.fusion_dim    = fusion_dim
        self.yolo_channels = yolo_channels
        self.dino_dim      = dino_dim

        # Project YOLO P3 channels → fusion_dim
        self.yolo_proj = nn.Sequential(
            nn.Linear(yolo_channels, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Project DINO tokens → fusion_dim (may be identity if dino_dim == fusion_dim)
        self.dino_proj = nn.Sequential(
            nn.Linear(dino_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self, yolo_p3: torch.Tensor, dino_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            yolo_p3:     (B, C_yolo, H, W) - YOLO P3 feature map.
            dino_tokens: (B, N, D_dino)    - DINO patch embeddings.

        Returns:
            yolo_proj:   (B, H*W, D) - projected & flattened YOLO features.
            dino_proj:   (B, N, D)   - projected DINO tokens.
        """
        B, C, H, W = yolo_p3.shape

        # Flatten spatial dims and project: (B, H*W, C) -> (B, H*W, D)
        yolo_flat = yolo_p3.permute(0, 2, 3, 1).reshape(B, H * W, C)
        yolo_out  = self.yolo_proj(yolo_flat)       # (B, H*W, D)

        # Project DINO tokens: (B, N, D_dino) -> (B, N, D)
        dino_out = self.dino_proj(dino_tokens)       # (B, N, D)

        return yolo_out, dino_out

    def extra_repr(self) -> str:
        return (f"yolo_channels={self.yolo_channels}, dino_dim={self.dino_dim}, "
                f"fusion_dim={self.fusion_dim}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cross-Attention Fusion Module  (CORE NOVELTY)
# ─────────────────────────────────────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """
    Mid-level P3 fusion via cross-attention.

    Q = F_yolo_proj   (B, H*W, D)    <- query: where to look
    K = F_dino_proj   (B, N,   D)    <- key:   what to match
    V = F_dino_proj   (B, N,   D)    <- value: what to inject

    F_fused  = softmax(QK^T / sqrt(d)) · V   -> (B, H*W, D)
    F_mapped = linear(F_fused)               -> (B, H*W, C_yolo)
    F_fused  = reshape(F_mapped, B, C, H, W) -> (B, C_yolo, H, W)

    Residual connection (MANDATORY per PRD):
    F_final  = F_yolo_P3 + F_fused          -> (B, C_yolo, H, W)

    Uses PyTorch's nn.MultiheadAttention for efficiency (scaled dot-product).
    """

    def __init__(
        self,
        fusion_dim: int,
        yolo_channels: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """
        Args:
            fusion_dim:    Shared projection dim D.
            yolo_channels: P3 channel count (to map back after fusion).
            num_heads:     Number of attention heads.
            dropout:       Attention dropout.
        """
        super().__init__()
        self.fusion_dim    = fusion_dim
        self.yolo_channels = yolo_channels
        self.num_heads     = num_heads

        assert fusion_dim % num_heads == 0, \
            f"fusion_dim ({fusion_dim}) must be divisible by num_heads ({num_heads})"

        # Cross-attention: Q from YOLO, K/V from DINO
        self.cross_attn = nn.MultiheadAttention(
            embed_dim   = fusion_dim,
            num_heads   = num_heads,
            dropout     = dropout,
            batch_first = True,   # (B, seq, dim)
        )

        # Layer norms for pre-norm attention (more stable training)
        self.norm_q = nn.LayerNorm(fusion_dim)
        self.norm_kv = nn.LayerNorm(fusion_dim)

        # Project fused features back to YOLO P3 channel count
        self.output_proj = nn.Sequential(
            nn.Linear(fusion_dim, yolo_channels),
            nn.LayerNorm(yolo_channels),
        )

        # Learnable scale for residual (initialized to ~0.1 for stable start)
        self.residual_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(
        self,
        yolo_proj: torch.Tensor,
        dino_proj: torch.Tensor,
        yolo_p3:   torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            yolo_proj: (B, H*W, D) - projected YOLO P3 tokens (queries).
            dino_proj: (B, N,   D) - projected DINO tokens (keys & values).
            yolo_p3:   (B, C, H, W) - raw YOLO P3 (for residual & reshaping).

        Returns:
            F_final:   (B, C, H, W) - fused feature map with residual.
            attn_weights: (B, H*W, N) - attention weights (for visualization).
        """
        B, C, H, W = yolo_p3.shape

        # Pre-norm
        q  = self.norm_q(yolo_proj)    # (B, H*W, D)
        kv = self.norm_kv(dino_proj)   # (B, N, D)

        # Cross-attention: Q=YOLO, K=V=DINO
        # attn_out: (B, H*W, D), weights: (B, H*W, N)
        attn_out, attn_weights = self.cross_attn(
            query=q, key=kv, value=kv,
            need_weights=True, average_attn_weights=True
        )

        # Map fused features back to P3 channel space: (B, H*W, D) -> (B, H*W, C)
        fused = self.output_proj(attn_out)     # (B, H*W, C)

        # Reshape to spatial: (B, H*W, C) -> (B, C, H, W)
        fused_spatial = fused.reshape(B, H, W, C).permute(0, 3, 1, 2)

        # Residual addition: F_final = F_yolo_P3 + scale * F_fused
        # (MANDATORY per PRD Section 4.4)
        f_final = yolo_p3 + self.residual_scale * fused_spatial

        return f_final, attn_weights

    def extra_repr(self) -> str:
        return (f"fusion_dim={self.fusion_dim}, yolo_channels={self.yolo_channels}, "
                f"num_heads={self.num_heads}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Context-Aware Attention Module  (SECOND NOVELTY)
# ─────────────────────────────────────────────────────────────────────────────

class ContextAwareAttention(nn.Module):
    """
    Scene-level context refinement via multi-head self-attention.

    Applied AFTER cross-attention fusion (per PRD Section 4.5).

    Input:  F_final (B, C, H, W)
    Output: F_context (B, C, H, W) - contextually refined features.

    The spatial positions of the P3 map attend to each other, allowing
    the model to capture global scene structure (e.g. sign co-occurrences,
    lighting context, spatial layout).

    Architecture:
      1. Flatten spatial: (B, C, H, W) -> (B, H*W, C)
      2. Multi-head self-attention with positional encoding
      3. Feed-forward network (FFN) with GELU
      4. Reshape back: (B, H*W, C) -> (B, C, H, W)
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
    ):
        """
        Args:
            channels:  P3 channel count (input/output).
            num_heads: Number of self-attention heads.
            ffn_ratio: FFN hidden dim multiplier (hidden_dim = channels * ffn_ratio).
            dropout:   Attention and FFN dropout.
        """
        super().__init__()
        self.channels  = channels
        self.num_heads = num_heads

        # Self-attention (pre-norm)
        self.norm1    = nn.LayerNorm(channels)
        self.self_attn = nn.MultiheadAttention(
            embed_dim   = channels,
            num_heads   = num_heads,
            dropout     = dropout,
            batch_first = True,
        )

        # Feed-forward network
        ffn_dim = channels * ffn_ratio
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, channels),
            nn.Dropout(dropout),
        )

        # Learnable positional embedding, registered as a proper parameter.
        # Pre-allocated for the expected P3 grid of 80x80 = 6400 tokens.
        # Sliced to actual size at forward time.
        self.max_seq = 8192  # generous upper bound
        self.pos_embedding = nn.Embedding(self.max_seq, channels)
        nn.init.trunc_normal_(self.pos_embedding.weight, std=0.02)

    def _get_pos_encoding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Return positional embeddings for seq_len tokens. Shape: (1, seq_len, C)."""
        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, seq_len)
        return self.pos_embedding(positions)                            # (1, seq_len, C)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B, C, H, W) - fused feature map (F_final from cross-attention).

        Returns:
            F_context:    (B, C, H, W) - context-enhanced feature map.
            attn_weights: (B, H*W, H*W) - self-attention weights (for visualization).
        """
        B, C, H, W = x.shape

        # Flatten spatial: (B, C, H, W) -> (B, H*W, C)
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)

        # Add positional encoding (shape: (1, H*W, C), broadcast over batch)
        pos = self._get_pos_encoding(H * W, x.device)
        tokens = tokens + pos

        # ── Self-attention sublayer (pre-norm + residual) ──────────
        normed = self.norm1(tokens)
        attn_out, attn_weights = self.self_attn(
            normed, normed, normed,
            need_weights=True, average_attn_weights=True
        )
        tokens = tokens + attn_out   # Residual

        # ── FFN sublayer (pre-norm + residual) ─────────────────────
        tokens = tokens + self.ffn(self.norm2(tokens))

        # Reshape back: (B, H*W, C) -> (B, C, H, W)
        f_context = tokens.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return f_context, attn_weights

    def extra_repr(self) -> str:
        return f"channels={self.channels}, num_heads={self.num_heads}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Combined Fusion Block (convenience wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class FusionBlock(nn.Module):
    """
    Combines FeatureAlignment + CrossAttentionFusion + ContextAwareAttention
    into a single, clean interface.

    Used in:
      - M2 mode: alignment + cross-attention only (no context).
      - M3 mode: alignment + cross-attention + context (full model).
    """

    def __init__(
        self,
        yolo_channels: int,
        dino_dim: int = 384,
        fusion_dim: int = 256,
        num_cross_heads: int = 8,
        num_ctx_heads: int = 8,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        use_context: bool = True,
    ):
        """
        Args:
            yolo_channels:   P3 channel depth (auto-detected from YOLOv8n: 128).
            dino_dim:        DINO ViT-S/8 embedding dim (384).
            fusion_dim:      Shared projection dimension (256 recommended).
            num_cross_heads: Heads for cross-attention.
            num_ctx_heads:   Heads for context self-attention.
            ffn_ratio:       FFN size multiplier in context module.
            dropout:         Dropout throughout.
            use_context:     If False, skip the context module (M2 mode).
        """
        super().__init__()
        self.use_context = use_context

        self.alignment = FeatureAlignment(
            yolo_channels=yolo_channels,
            dino_dim=dino_dim,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

        self.cross_attn = CrossAttentionFusion(
            fusion_dim=fusion_dim,
            yolo_channels=yolo_channels,
            num_heads=num_cross_heads,
            dropout=dropout,
        )

        if use_context:
            self.context_attn = ContextAwareAttention(
                channels=yolo_channels,
                num_heads=num_ctx_heads,
                ffn_ratio=ffn_ratio,
                dropout=dropout,
            )
        else:
            self.context_attn = None

    def forward(
        self,
        yolo_p3: torch.Tensor,
        dino_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            yolo_p3:     (B, C, H, W) - YOLO P3 feature map.
            dino_tokens: (B, N, D)    - DINO patch embeddings.

        Returns:
            output:    (B, C, H, W) - final enhanced feature map.
            aux_info:  dict with:
                         'cross_attn_weights': (B, H*W, N) attention weights
                         'ctx_attn_weights':   (B, H*W, H*W) or None
        """
        # 1. Project to shared dim
        yolo_proj, dino_proj = self.alignment(yolo_p3, dino_tokens)

        # 2. Cross-attention fusion + mandatory residual
        f_final, cross_weights = self.cross_attn(yolo_proj, dino_proj, yolo_p3)

        # 3. Context-aware refinement (M3 mode only)
        ctx_weights = None
        if self.use_context and self.context_attn is not None:
            f_final, ctx_weights = self.context_attn(f_final)

        aux_info = {
            "cross_attn_weights": cross_weights,
            "ctx_attn_weights":   ctx_weights,
        }

        return f_final, aux_info
