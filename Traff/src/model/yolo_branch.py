"""
src/model/yolo_branch.py
-------------------------
YOLOv8 backbone + neck extraction module.

Strategy:
  We use forward hooks to intercept the P3 neck output.
  The fusion module then *replaces* P3 in-place before the Detect head
  processes it — achieved by another hook that injects the fused map.

  This avoids manually re-implementing the entire YOLO layer-routing
  logic (which is fragile across model sizes), and instead lets the
  standard YOLO forward() proceed while we intercept at P3.

Flow:
  1. Register a capture hook on the P3 neck layer.
  2. Run standard YOLO forward() — which populates self._p3_captured.
  3. Run DINO + FusionBlock on the captured P3.
  4. Run YOLO forward() AGAIN with an injection hook that replaces P3
     with the fused map and feeds it through the rest of the network.
     (Two-pass design; computationally viable since DINO dominates cost.)

  For M1 (baseline), only step 2 runs — single standard forward pass.

YOLOv8n P3 neck output channel count: 128  (at stride-8, spatial 80×80)
"""

import math
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, List, Any


_YOLOV8N_NC = 43  # GTSDB classes


class YOLOv8Branch(nn.Module):
    """
    Manages the YOLOv8 model for the hybrid detector.

    For M1: call full_forward(x) directly.
    For M2/M3:
      1. p3, save_dict = capture_p3(x)   → captures P3 + full save state
      2. fused_p3 = fusion(p3, dino)
      3. preds    = forward_from_fused(x, fused_p3, save_dict)
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        num_classes: int = _YOLOV8N_NC,
        img_size: int = 640,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size    = img_size

        print(f"[YOLOv8Branch] Loading: {model_path}")
        from ultralytics import YOLO as UltralyticsYOLO
        _wrapper = UltralyticsYOLO(model_path)
        self.model: nn.Module = _wrapper.model

        # CRITICAL: Ultralytics loads pretrained weights with requires_grad=False.
        # We must unfreeze the neck + detect head so box regression and classification
        # can learn. Keep backbone frozen to fit in 6GB VRAM.
        backbone_layers = set(range(0, 10))  # Layers 0-9 = backbone (frozen)
        for i, layer in enumerate(self.model.model):
            freeze = (i in backbone_layers)
            for p in layer.parameters():
                p.requires_grad_(not freeze)
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        print(f"[YOLOv8Branch] Params: {n_total:,} total, {n_trainable:,} trainable (neck+head unfrozen)")

        # Discover P3 layer index and channel count BEFORE head adaptation
        # (probe must run with original weight shapes to avoid shape errors)
        self._p3_idx, self._p3_channels = self._probe_p3()
        print(f"[YOLOv8Branch] P3 layer idx={self._p3_idx}, channels={self._p3_channels}")

        # Adapt head if class count differs (COCO→GTSDB), done AFTER probing
        self._adapt_head(num_classes)

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def full_forward(self, x: torch.Tensor) -> Any:
        """Standard YOLOv8 forward (M1 baseline). Returns raw detect output."""
        return self.model(x)

    def capture_p3(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Run the full YOLO forward and capture:
          - The P3 neck output (B, C, 80, 80)
          - The model's internal 'save' dict at the time P3 is produced

        We do this via a forward hook.
        Returns: (p3_tensor, layer_save_dict)
        """
        captured = {}
        save_mirror: Dict[int, torch.Tensor] = {}

        def _capture_hook(module, inp, output):
            captured["p3"] = output.clone()

        handle = self.model.model[self._p3_idx].register_forward_hook(_capture_hook)

        # Also mirror the save list via a global hook chain
        hooks = []
        for i, layer in enumerate(self.model.model):
            def _save_hook(module, inp, out, idx=i):
                save_mirror[idx] = out
            hooks.append(layer.register_forward_hook(_save_hook))

        with torch.no_grad():
            _ = self.model(x)

        handle.remove()
        for h in hooks:
            h.remove()

        return captured["p3"], save_mirror

    def forward_from_fused(
        self,
        x: torch.Tensor,
        fused_p3: torch.Tensor,
        save_mirror: Dict[int, torch.Tensor],
    ) -> Any:
        """
        Re-run YOLO forward, injecting fused_p3 in place of the original P3.
        All layers BEFORE p3_idx re-use cached values from save_mirror.
        Layers AFTER p3_idx (P4, P5 neck paths + Detect head) run normally
        but now receive the fused P3 as their upstream input.

        Implementation: inject via hook that overrides the P3 layer output.
        """
        inject_done = [False]

        def _inject_hook(module, inp, output):
            if not inject_done[0]:
                inject_done[0] = True
                return fused_p3   # replace P3 output with fused version
            return output

        # Register inject hook on the P3 layer
        handle = self.model.model[self._p3_idx].register_forward_hook(_inject_hook)

        # We need to replay all layers AFTER p3_idx.
        # The approach: run full forward again (backbone recomputes cheaply
        # since DINO dominates cost), the hook swaps in fused P3.
        preds = self.model(x)

        handle.remove()
        return preds

    # ─────────────────────────────────────────────────────────────────────
    # Properties
    # ─────────────────────────────────────────────────────────────────────

    @property
    def p3_channels(self) -> int:
        return self._p3_channels

    @property
    def detection_head(self) -> nn.Module:
        return self.model.model[-1]

    # ─────────────────────────────────────────────────────────────────────
    # Probing helpers
    # ─────────────────────────────────────────────────────────────────────

    def _probe_p3(self) -> Tuple[int, int]:
        """
        Discover which layer index produces the P3 neck output and its
        channel count. P3 has stride 8, so spatial = img_size // 8.

        We register hooks on every layer, run a dummy forward, and find
        the LAST layer that outputs a (B, C, img_size//8, img_size//8) tensor.
        That is the P3 neck output (after SPPF + upsample + concat + C2f).
        """
        target_h = self.img_size // 8
        results: Dict[int, Tuple[int, int]] = {}  # idx → (H, channels)

        probe = torch.zeros(1, 3, self.img_size, self.img_size,
                            device=next(self.model.parameters()).device)
        hooks = []
        for i, layer in enumerate(self.model.model):
            def _h(mod, inp, out, idx=i):
                if isinstance(out, torch.Tensor) and out.dim() == 4:
                    results[idx] = (out.shape[2], out.shape[1])
            hooks.append(layer.register_forward_hook(_h))

        with torch.no_grad():
            self.model(probe)

        for h in hooks:
            h.remove()

        # Find the LAST layer with spatial == target_h (= P3 neck output)
        # We skip the very last layer (Detect head) which has dim≠4
        p3_candidates = {
            idx: ch for idx, (h, ch) in results.items()
            if h == target_h and idx < len(list(self.model.model)) - 1
        }

        if not p3_candidates:
            # Fallback to known yolov8n index
            print("[YOLOv8Branch] WARNING: Could not auto-detect P3 layer, using default idx=15")
            p3_idx = 15
            p3_ch  = 128
        else:
            # The P3 neck output is typically the last time we see stride-8 before Detect
            p3_idx = max(p3_candidates.keys())
            p3_ch  = p3_candidates[p3_idx]

        return p3_idx, p3_ch

    def _adapt_head(self, num_classes: int) -> None:
        """
        Reinitialize Detect head so it produces `num_classes` outputs.

        YOLOv8 Detect head has:
          cv3: list of Sequential([Conv, Conv, Conv2d(in, nc, 1)])
        We rebuild the final Conv2d in each branch to match `num_classes`,
        then reset head.nc, head.no, and the model-level nc attribute.
        """
        head = self.model.model[-1]
        head_nc = getattr(head, "nc", None)

        if head_nc is None or head_nc == num_classes:
            return

        print(f"[YOLOv8Branch] Re-initializing Detect head: {head_nc} → {num_classes} classes")
        head.nc = num_classes

        # Recompute 'no' = total outputs per anchor (reg_max * 4 + nc)
        reg_max = getattr(head, "reg_max", 16)
        head.no = reg_max * 4 + num_classes
        print(f"[YOLOv8Branch] Updated head.no = {head.no} (reg_max={reg_max}, nc={num_classes})")

        # Prior-probability bias for stable initial classification loss
        prior_prob = 0.01
        bias_value = -math.log((1.0 - prior_prob) / prior_prob)  # ≈ -4.595

        # Rebuild the last Conv2d in every cv3 branch to produce num_classes channels
        if hasattr(head, "cv3"):
            import torch.nn as _nn
            for branch_idx, branch in enumerate(head.cv3):
                # Find the last Conv2d — it may be a direct child or inside
                # an Ultralytics Conv wrapper module
                last_module = branch[-1]

                # If it's a raw Conv2d, replace directly
                if isinstance(last_module, _nn.Conv2d):
                    target_conv = last_module
                elif hasattr(last_module, "conv") and isinstance(last_module.conv, _nn.Conv2d):
                    # Ultralytics Conv wrapper: has .conv attribute
                    target_conv = last_module.conv
                else:
                    print(f"  [WARN] cv3[{branch_idx}] last child is {type(last_module).__name__}, skipping")
                    continue

                new_conv = _nn.Conv2d(
                    target_conv.in_channels,
                    num_classes,
                    kernel_size=target_conv.kernel_size,
                    stride=target_conv.stride,
                    padding=target_conv.padding,
                    bias=True,   # Always use bias for prior-prob init
                )
                # Near-zero init for weights, prior-probability init for bias
                _nn.init.normal_(new_conv.weight, mean=0.0, std=0.001)
                _nn.init.constant_(new_conv.bias, bias_value)

                # Place back into the branch
                if isinstance(last_module, _nn.Conv2d):
                    branch[-1] = new_conv
                else:
                    last_module.conv = new_conv

        # Keep model-level nc in sync
        if hasattr(self.model, "nc"):
            self.model.nc = num_classes
