"""
smoke_test.py
--------------
Full architecture sanity check using synthetic random tensors.
No real data or internet connection required after packages are installed.

Tests:
  1. FeatureAlignment          – shape in/out
  2. CrossAttentionFusion      – shape in/out + residual
  3. ContextAwareAttention     – shape in/out
  4. FusionBlock (M2 mode)     – end-to-end fusion without context
  5. FusionBlock (M3 mode)     – end-to-end fusion with context
  6. DINOBranch                – (requires internet first run for weights)
  7. YOLOv8Branch              – P3 probe + full forward
  8. HybridDetector M1         – full forward
  9. HybridDetector M2         – dual-branch forward
  10. HybridDetector M3        – dual-branch + context forward
  11. Parameter count checks
  12. Gradient flow check

Usage:
  py -3.11 smoke_test.py           # full (tests 1-12; tests 6-10 download DINO/YOLO once)
  py -3.11 smoke_test.py --fast    # only tests 1-5  (no network required)
"""

import sys
import os
import argparse
import traceback

import torch

sys.path.insert(0, os.path.dirname(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

PASS = "✅ PASS"
FAIL = "❌ FAIL"
SKIP = "⚠  SKIP"

results = []

# Device selection: use CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_test(name: str, fn, skip: bool = False):
    if skip:
        print(f"  {SKIP}  [{name}]  (skipped)")
        results.append((name, "SKIP", ""))
        return None
    try:
        ret = fn()
        print(f"  {PASS}  [{name}]")
        results.append((name, "PASS", ""))
        return ret
    except Exception as e:
        msg = str(e)
        print(f"  {FAIL}  [{name}]")
        traceback.print_exc()
        results.append((name, "FAIL", msg))
        return None

def check(cond: bool, msg: str = ""):
    if not cond:
        raise AssertionError(msg or "Assertion failed")

# ─────────────────────────────────────────────────────────────────────────────
# Test definitions
# ─────────────────────────────────────────────────────────────────────────────

def test_feature_alignment():
    from src.model.attention_modules import FeatureAlignment
    B, C_yolo, C_dino, D, H, W, N = 2, 128, 384, 256, 80, 80, 1600
    m = FeatureAlignment(yolo_channels=C_yolo, dino_dim=C_dino, fusion_dim=D).to(device)
    yolo_p3  = torch.randn(B, C_yolo, H, W, device=device)
    dino_tok = torch.randn(B, N, C_dino, device=device)
    yp, dp = m(yolo_p3, dino_tok)
    check(yp.shape == (B, H*W, D), f"YOLO proj shape: {yp.shape}")
    check(dp.shape == (B, N,   D), f"DINO proj shape: {dp.shape}")


def test_cross_attention_fusion():
    from src.model.attention_modules import CrossAttentionFusion
    B, D, C_yolo, H, W, N = 2, 256, 128, 80, 80, 1600
    m = CrossAttentionFusion(fusion_dim=D, yolo_channels=C_yolo, num_heads=8).to(device)
    yolo_proj = torch.randn(B, H*W, D, device=device)
    dino_proj = torch.randn(B, N,   D, device=device)
    yolo_p3   = torch.randn(B, C_yolo, H, W, device=device)
    f_final, weights = m(yolo_proj, dino_proj, yolo_p3)
    check(f_final.shape == (B, C_yolo, H, W), f"F_final shape: {f_final.shape}")
    check(weights.shape == (B, H*W, N),        f"Attn weights: {weights.shape}")
    # Residual: output should differ from both pure YOLO and pure fused
    check(not torch.allclose(f_final, yolo_p3), "Residual should change the output")


def test_context_aware_attention():
    from src.model.attention_modules import ContextAwareAttention
    B, C, H, W = 2, 128, 80, 80
    m = ContextAwareAttention(channels=C, num_heads=8).to(device)
    x = torch.randn(B, C, H, W, device=device)
    out, weights = m(x)
    check(out.shape     == (B, C, H, W),   f"Context out shape: {out.shape}")
    check(weights.shape == (B, H*W, H*W),  f"Ctx weights shape: {weights.shape}")
    # Positional embedding should be tracked as a parameter
    n_params = sum(p.numel() for p in m.parameters())
    check(n_params > 0, "ContextAwareAttention must have parameters")


def test_fusion_block_m2():
    """M2 mode: alignment + cross-attention, no context."""
    from src.model.attention_modules import FusionBlock
    B, C_yolo, C_dino, H, W, N = 2, 128, 384, 80, 80, 1600
    m = FusionBlock(yolo_channels=C_yolo, dino_dim=C_dino,
                    fusion_dim=256, use_context=False).to(device)
    yolo_p3  = torch.randn(B, C_yolo, H, W, device=device)
    dino_tok = torch.randn(B, N, C_dino, device=device)
    out, aux = m(yolo_p3, dino_tok)
    check(out.shape == (B, C_yolo, H, W),    f"M2 FusionBlock out: {out.shape}")
    check(aux["cross_attn_weights"] is not None, "M2 should have cross_attn_weights")
    check(aux["ctx_attn_weights"]   is None,     "M2 should NOT have ctx_attn_weights")


def test_fusion_block_m3():
    """M3 mode: alignment + cross-attention + context."""
    from src.model.attention_modules import FusionBlock
    B, C_yolo, C_dino, H, W, N = 2, 128, 384, 80, 80, 1600
    m = FusionBlock(yolo_channels=C_yolo, dino_dim=C_dino,
                    fusion_dim=256, use_context=True).to(device)
    yolo_p3  = torch.randn(B, C_yolo, H, W, device=device)
    dino_tok = torch.randn(B, N, C_dino, device=device)
    out, aux = m(yolo_p3, dino_tok)
    check(out.shape == (B, C_yolo, H, W),    f"M3 FusionBlock out: {out.shape}")
    check(aux["cross_attn_weights"] is not None, "M3 should have cross_attn_weights")
    check(aux["ctx_attn_weights"]   is not None, "M3 should have ctx_attn_weights")


def test_dino_branch():
    """Requires internet on first run to download DINO weights."""
    from src.model.dino_branch import DINOBranch
    branch = DINOBranch(pretrained=True, frozen=True).to(device)
    B = 1
    x = torch.randn(B, 3, 640, 640, device=device)
    tokens = branch(x)
    N_expected = (branch.input_size // branch.patch_size) ** 2   # 40*40 = 1600
    check(tokens.shape == (B, N_expected, branch.embed_dim),
          f"DINO tokens shape: {tokens.shape}, expected ({B}, {N_expected}, {branch.embed_dim})")
    # Attention map
    attn = branch.get_last_self_attention(x)
    check(attn.dim() == 4, f"Attention should be 4D, got {attn.dim()}D")


def test_yolo_branch():
    """Requires ultralytics + yolov8n.pt (auto-downloaded)."""
    from src.model.yolo_branch import YOLOv8Branch
    branch = YOLOv8Branch(model_path="yolov8n.pt", num_classes=43, img_size=640).to(device)
    x = torch.randn(1, 3, 640, 640, device=device)

    # Test P3 capture
    p3, save_mirror = branch.capture_p3(x)
    check(p3.dim() == 4,             f"P3 should be 4D, got {p3.dim()}D")
    check(p3.shape[1] == branch.p3_channels,
          f"P3 channels: {p3.shape[1]} vs expected {branch.p3_channels}")
    check(p3.shape[2] == 640 // 8,   f"P3 height: {p3.shape[2]}, expected {640//8}=80")
    print(f"      P3 shape = {tuple(p3.shape)}")

    # Test full forward
    full_out = branch.full_forward(x)
    check(full_out is not None, "full_forward returned None")

    # Test inject forward
    fused_p3 = p3.clone() + 0.01  # Slightly modified
    inject_out = branch.forward_from_fused(x, fused_p3, save_mirror)
    check(inject_out is not None, "forward_from_fused returned None")


def test_hybrid_m1():
    from src.model.hybrid_detector import HybridDetector
    model = HybridDetector(mode="m1", num_classes=43).to(device)
    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.no_grad():
        out = model(x)
    check("predictions" in out, "M1 output must have 'predictions' key")
    check(out["predictions"] is not None, "M1 predictions must not be None")
    print(f"      M1 pred type = {type(out['predictions']).__name__}")


def test_hybrid_m2():
    from src.model.hybrid_detector import HybridDetector
    model = HybridDetector(mode="m2", num_classes=43, dino_frozen=True).to(device)
    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.no_grad():
        out = model(x, return_aux=True)
    check("predictions" in out, "M2 output must have 'predictions' key")
    check(out["aux"].get("cross_attn_weights") is not None,
          "M2 must expose cross_attn_weights in aux")
    check(out["aux"].get("ctx_attn_weights") is None,
          "M2 must NOT have ctx_attn_weights (no context module)")
    print(f"      M2 cross-attn shape = {out['aux']['cross_attn_weights'].shape}")


def test_hybrid_m3():
    from src.model.hybrid_detector import HybridDetector
    model = HybridDetector(mode="m3", num_classes=43, dino_frozen=True).to(device)
    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.no_grad():
        out = model(x, return_aux=True)
    check("predictions" in out, "M3 output must have 'predictions' key")
    check(out["aux"].get("cross_attn_weights") is not None, "M3 must have cross-attn")
    check(out["aux"].get("ctx_attn_weights")   is not None, "M3 must have ctx-attn")
    print(f"      M3 ctx-attn shape = {out['aux']['ctx_attn_weights'].shape}")


def test_parameter_counts():
    """Ensure M3 has more trainable params than M1 (fusion adds parameters)."""
    from src.model.hybrid_detector import HybridDetector
    m1 = HybridDetector(mode="m1", num_classes=43).to(device)
    m3 = HybridDetector(mode="m3", num_classes=43, dino_frozen=True).to(device)
    p1 = sum(p.numel() for p in m1.parameters() if p.requires_grad)
    p3 = sum(p.numel() for p in m3.parameters() if p.requires_grad)
    print(f"      M1 trainable: {p1:,}   M3 trainable: {p3:,}")
    check(p3 > p1, f"M3 should have more trainable params than M1: {p3} vs {p1}")


def test_gradient_flow():
    """Verify gradients flow back through fusion into YOLO detection parameters."""
    from src.model.hybrid_detector import HybridDetector
    model = HybridDetector(mode="m3", num_classes=43, dino_frozen=True).to(device)
    model.train()
    x = torch.randn(1, 3, 640, 640, device=device)

    out = model(x)
    preds = out["predictions"]

    # Recursively extract all tensors from whatever structure YOLO returns
    # (train mode may return a loss dict; eval mode returns list/tensor)
    def _collect_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, dict):
            return [t for v in obj.values() for t in _collect_tensors(v)]
        if isinstance(obj, (list, tuple)):
            return [t for v in obj for t in _collect_tensors(v)]
        return []

    tensors = _collect_tensors(preds)
    if not tensors:
        raise AssertionError("No tensors found in model predictions for gradient check")
    loss = sum(t.float().sum() * 1e-8 for t in tensors)

    loss.backward()

    # Check that fusion parameters received gradients
    fusion_params_with_grad = [
        n for n, p in model.fusion.named_parameters()
        if p.grad is not None and p.grad.abs().sum() > 0
    ]
    print(f"      Fusion params with grad: {len(fusion_params_with_grad)}")
    check(len(fusion_params_with_grad) > 0,
          "Fusion parameters must receive gradients during backward pass")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="Only run module-level tests (no DINO/YOLO download)")
    args = parser.parse_args()

    network_required = not args.fast

    print("\n" + "═"*62)
    print("  Hybrid DINO-YOLOv8 — Architecture Smoke Test")
    if args.fast:
        print("  Mode: FAST  (module-level only, no network required)")
    else:
        print("  Mode: FULL  (includes DINO + YOLO download if needed)")
    print("═"*62)

    print(f"\n  PyTorch: {torch.__version__}")
    print(f"  CUDA:    {'available — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available (CPU mode)'}")
    print(f"  Device:  {device}")
    print()

    print("─── Module-level tests (no network) ───────────────────")
    run_test("1. FeatureAlignment",          test_feature_alignment)
    run_test("2. CrossAttentionFusion",      test_cross_attention_fusion)
    run_test("3. ContextAwareAttention",     test_context_aware_attention)
    run_test("4. FusionBlock (M2 mode)",     test_fusion_block_m2)
    run_test("5. FusionBlock (M3 mode)",     test_fusion_block_m3)

    print("\n─── Full model tests (download DINO + YOLO on first run) ─")
    run_test("6. DINOBranch",               test_dino_branch,       skip=not network_required)
    run_test("7. YOLOv8Branch",             test_yolo_branch,       skip=not network_required)
    run_test("8. HybridDetector M1",        test_hybrid_m1,         skip=not network_required)
    run_test("9. HybridDetector M2",        test_hybrid_m2,         skip=not network_required)
    run_test("10. HybridDetector M3",       test_hybrid_m3,         skip=not network_required)
    run_test("11. Parameter counts",        test_parameter_counts,  skip=not network_required)
    run_test("12. Gradient flow (M3)",      test_gradient_flow,     skip=not network_required)

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "═"*62)
    print("  RESULTS SUMMARY")
    print("═"*62)
    passed = sum(1 for _, s, _ in results if s == "PASS")
    failed = sum(1 for _, s, _ in results if s == "FAIL")
    skipped= sum(1 for _, s, _ in results if s == "SKIP")
    for name, status, msg in results:
        icon = {"PASS": "✅", "FAIL": "❌", "SKIP": "⚠ "}.get(status, "?")
        print(f"  {icon}  {name}")
        if msg:
            print(f"       → {msg[:80]}")
    print(f"\n  Passed: {passed}  Failed: {failed}  Skipped: {skipped}")
    print("═"*62 + "\n")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
