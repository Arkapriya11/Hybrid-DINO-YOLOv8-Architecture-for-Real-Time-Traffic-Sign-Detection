"""
Deep diagnostic: trace every step of the validation pipeline.
Checks model output format, _postprocess output, and metrics matching.
"""
import torch
from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build model in M3 mode (same as training)
    model = HybridDetector(mode="m3", num_classes=43).to(device)
    
    # Build val loader
    val_loader = build_dataloader(root="./data/gtsdb_yolo", split="val", batch_size=2, augment=False, shuffle=False)
    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)
    targets = [t.to(device) for t in targets]
    
    # ═══════════════════════════════════════════════════════════════
    # TEST 1: What does model return in TRAIN mode?
    # ═══════════════════════════════════════════════════════════════
    model.train()
    with torch.no_grad():
        out_train = model(imgs)
    
    preds_train = out_train["predictions"]
    print("=" * 60)
    print("TEST 1: Model output in TRAIN mode")
    print("=" * 60)
    print(f"  out_train['predictions'] type: {type(preds_train)}")
    
    if isinstance(preds_train, dict):
        print(f"  Dict keys: {list(preds_train.keys())}")
        for k, v in preds_train.items():
            if isinstance(v, torch.Tensor):
                print(f"    '{k}': shape={v.shape}, dtype={v.dtype}")
            elif isinstance(v, (list, tuple)):
                print(f"    '{k}': {type(v).__name__}, len={len(v)}")
                for i, item in enumerate(v):
                    if isinstance(item, torch.Tensor):
                        print(f"      [{i}]: shape={item.shape}")
            else:
                print(f"    '{k}': {type(v).__name__}")
    elif isinstance(preds_train, (list, tuple)):
        print(f"  Length: {len(preds_train)}")
        for i, item in enumerate(preds_train):
            if isinstance(item, torch.Tensor):
                print(f"    [{i}]: shape={item.shape}, dtype={item.dtype}")
            elif isinstance(item, (list, tuple)):
                print(f"    [{i}]: {type(item).__name__}, len={len(item)}")
                for j, sub in enumerate(item):
                    if isinstance(sub, torch.Tensor):
                        print(f"      [{i}][{j}]: shape={sub.shape}")
            else:
                print(f"    [{i}]: {type(item).__name__}")
    elif isinstance(preds_train, torch.Tensor):
        print(f"  Tensor: shape={preds_train.shape}, dtype={preds_train.dtype}")
    
    # ═══════════════════════════════════════════════════════════════
    # TEST 2: What does model return in EVAL mode?
    # ═══════════════════════════════════════════════════════════════
    model.eval()
    with torch.no_grad():
        out_eval = model(imgs)
    
    preds_eval = out_eval["predictions"]
    print("\n" + "=" * 60)
    print("TEST 2: Model output in EVAL mode")
    print("=" * 60)
    print(f"  out_eval['predictions'] type: {type(preds_eval)}")
    
    if isinstance(preds_eval, dict):
        print(f"  Dict keys: {list(preds_eval.keys())}")
        for k, v in preds_eval.items():
            if isinstance(v, torch.Tensor):
                print(f"    '{k}': shape={v.shape}, dtype={v.dtype}")
                print(f"    '{k}' min={v.min().item():.4f} max={v.max().item():.4f}")
            elif isinstance(v, (list, tuple)):
                print(f"    '{k}': {type(v).__name__}, len={len(v)}")
                for i, item in enumerate(v):
                    if isinstance(item, torch.Tensor):
                        print(f"      [{i}]: shape={item.shape}")
            else:
                print(f"    '{k}': {type(v).__name__}")
    elif isinstance(preds_eval, (list, tuple)):
        print(f"  Length: {len(preds_eval)}")
        for i, item in enumerate(preds_eval):
            if isinstance(item, torch.Tensor):
                print(f"    [{i}]: shape={item.shape}, dtype={item.dtype}")
                if item.dim() == 3:
                    print(f"    [{i}] first 5 vals: {item[0, :5, :5]}")
            elif isinstance(item, (list, tuple)):
                print(f"    [{i}]: {type(item).__name__}, len={len(item)}")
                for j, sub in enumerate(item):
                    if isinstance(sub, torch.Tensor):
                        print(f"      [{i}][{j}]: shape={sub.shape}")
            else:
                print(f"    [{i}]: {type(item).__name__}")
    elif isinstance(preds_eval, torch.Tensor):
        print(f"  Tensor: shape={preds_eval.shape}, dtype={preds_eval.dtype}")
        print(f"  min={preds_eval.min().item():.4f} max={preds_eval.max().item():.4f}")
    
    # ═══════════════════════════════════════════════════════════════
    # TEST 3: Run _postprocess on eval predictions
    # ═══════════════════════════════════════════════════════════════
    from src.training.trainer import Trainer
    
    print("\n" + "=" * 60)
    print("TEST 3: _postprocess output")
    print("=" * 60)
    
    try:
        preds_nms = Trainer._postprocess(preds_eval, img_size=640, conf_thresh=0.25)
        print(f"  NMS results: list of length {len(preds_nms)}")
        for i, det in enumerate(preds_nms):
            print(f"    Image {i}: {det.shape} detections")
            if len(det) > 0:
                print(f"      First det: {det[0]}")
                print(f"      Conf range: [{det[:, 4].min():.4f}, {det[:, 4].max():.4f}]")
                print(f"      Class range: [{det[:, 5].min():.0f}, {det[:, 5].max():.0f}]")
                print(f"      Box range: x=[{det[:, 0].min():.1f}, {det[:, 2].max():.1f}], y=[{det[:, 1].min():.1f}, {det[:, 3].max():.1f}]")
            else:
                print(f"      NO DETECTIONS (conf_thresh=0.25)")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # Try with very low conf threshold
    print("\n  --- Retry with conf_thresh=0.001 ---")
    try:
        preds_nms_low = Trainer._postprocess(preds_eval, img_size=640, conf_thresh=0.001)
        for i, det in enumerate(preds_nms_low):
            print(f"    Image {i}: {det.shape} detections")
            if len(det) > 0:
                print(f"      Conf range: [{det[:, 4].min():.6f}, {det[:, 4].max():.6f}]")
                print(f"      Box range: x=[{det[:, 0].min():.1f}, {det[:, 2].max():.1f}], y=[{det[:, 1].min():.1f}, {det[:, 3].max():.1f}]")
    except Exception as e:
        print(f"  FAILED: {e}")
    
    # ═══════════════════════════════════════════════════════════════
    # TEST 4: Check GT format
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 4: Ground truth format")
    print("=" * 60)
    for i, t in enumerate(targets):
        print(f"  Image {i}: target shape={t.shape}")
        if t.numel() > 0:
            print(f"    First target: {t[0]}")
            print(f"    cls range: [{t[:, 0].min():.0f}, {t[:, 0].max():.0f}]")
            print(f"    xywh (normalized): x=[{t[:, 1].min():.4f}, {t[:, 1].max():.4f}], y=[{t[:, 2].min():.4f}, {t[:, 2].max():.4f}]")
            print(f"    wh (normalized): w=[{t[:, 3].min():.4f}, {t[:, 3].max():.4f}], h=[{t[:, 4].min():.4f}, {t[:, 4].max():.4f}]")
            # Convert to pixel xyxy for comparison
            from src.utils.metrics import xywh_to_xyxy
            gt_xywh = t[:, 1:] * 640
            gt_xyxy = xywh_to_xyxy(gt_xywh)
            print(f"    GT pixel xyxy: {gt_xyxy[0].tolist()}")

if __name__ == "__main__":
    main()
