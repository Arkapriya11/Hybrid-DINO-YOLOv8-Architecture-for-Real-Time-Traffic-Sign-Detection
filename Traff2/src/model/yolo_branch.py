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
        Reinitialize Detect head so it produces `num_classes` outputs,
        and unfreeze the ENTIRE Detect head (cv2 + cv3) for training.

        Two actions:
          1. Replace the final Conv2d in each cv3 branch with a new one
             sized for `num_classes`.
          2. Unfreeze ALL parameters in the Detect head (cv2 box-regression
             path + all cv3 cls-feature layers), since they were frozen when
             loaded from the pretrained checkpoint.

        Bias strategy (NEW — less aggressive than Ultralytics default):
          We use bias = log(prior / (1 - prior)) where prior = 0.05.
          → bias ≈ -2.944, sigmoid ≈ 5%.
          The extreme prior from the Ultralytics formula (-8 to -11) keeps
          confidence < 0.001 for many epochs, causing mAP=0 throughout.
          A 5% prior is still reasonable suppression but allows the model
          to push above NMS thresholds within the first few dozen epochs.
        """
        import torch.nn as _nn
        import math as _math

        head = self.model.model[-1]
        head_nc = getattr(head, "nc", None)

        # ── Step 1: Unfreeze the entire Detect head ──────────────────────
        # The YOLOv8 model loads with all weights from the pretrained .pt
        # checkpoint. By default, requires_grad follows the checkpoint state
        # (usually all True), but if anything froze the model externally
        # (e.g. model.eval() + no_grad context) we force them trainable here.
        print(f"[YOLOv8Branch] Unfreezing entire Detect head (cv2 + cv3 + dfl)...")
        for param in head.parameters():
            param.requires_grad_(True)

        if head_nc is None or head_nc == num_classes:
            # Even if nc matches, we still want the head unfrozen (done above).
            return

        print(f"[YOLOv8Branch] Re-initializing Detect head: {head_nc} → {num_classes} classes")
        head.nc = num_classes

        # Strides are populated after _probe_p3() ran a forward pass
        strides = getattr(head, "stride", None)
        if strides is None:
            strides = [8.0, 16.0, 32.0]  # yolov8n defaults
            print("[YOLOv8Branch] WARNING: head.stride not available, using default [8, 16, 32]")

        # ── Step 2: Replace final conv in each cv3 branch ────────────────
        if hasattr(head, "cv3"):
            # Bias: sigmoid(bias) = 5% prior  →  bias = log(0.05/0.95) ≈ -2.944
            # This is much less suppressive than the Ultralytics formula
            # (which gives sigmoid < 0.03% and causes near-zero output for
            # many epochs).  5% prior still suppresses random background
            # anchors but lets genuine detections rise above 0.25 conf fast.
            cls_bias_val = _math.log(0.05 / 0.95)  # ≈ -2.944

            for i, branch in enumerate(head.cv3):
                children = list(branch.children())
                last_conv = children[-1]
                if isinstance(last_conv, _nn.Conv2d):
                    new_conv = _nn.Conv2d(
                        last_conv.in_channels,
                        num_classes,
                        kernel_size=last_conv.kernel_size,
                        stride=last_conv.stride,
                        padding=last_conv.padding,
                        bias=True,
                    )
                    # Small normal init on weights (better gradient flow
                    # than zeros, which collapses all anchors identically)
                    _nn.init.normal_(new_conv.weight, mean=0.0, std=0.01)
                    _nn.init.constant_(new_conv.bias, cls_bias_val)
                    print(f"  [YOLOv8Branch] cls_head[{i}] bias={cls_bias_val:.3f} "
                          f"(sigmoid={1/(1+_math.exp(-cls_bias_val)):.3f})")

                    branch[-1] = new_conv
                    # New conv is already requires_grad=True by default

        # Keep model-level nc in sync
        if hasattr(self.model, "nc"):
            self.model.nc = num_classes

