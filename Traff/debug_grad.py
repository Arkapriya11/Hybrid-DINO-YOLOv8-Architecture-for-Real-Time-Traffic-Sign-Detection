"""Check trained model's actual confidence outputs + YOLO requires_grad state."""
import torch
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridDetector(mode="m3", num_classes=43).to(device)
    
    # Check which params are trainable BEFORE loading checkpoint
    print("=== YOLO requires_grad state (fresh model) ===")
    yolo_total = 0
    yolo_trainable = 0
    yolo_frozen_names = []
    for name, p in model.yolo.named_parameters():
        yolo_total += p.numel()
        if p.requires_grad:
            yolo_trainable += p.numel()
        else:
            yolo_frozen_names.append(name)
    
    print(f"  YOLO total: {yolo_total:,}  trainable: {yolo_trainable:,}  frozen: {yolo_total - yolo_trainable:,}")
    print(f"  Number of frozen param groups: {len(yolo_frozen_names)}")
    if yolo_frozen_names:
        print(f"  First 10 frozen params:")
        for n in yolo_frozen_names[:10]:
            print(f"    {n}")
        print(f"  Last 5 frozen params:")
        for n in yolo_frozen_names[-5:]:
            print(f"    {n}")
    
    # List trainable params  
    print(f"\n  Trainable YOLO params:")
    for name, p in model.yolo.named_parameters():
        if p.requires_grad:
            print(f"    {name}: {p.shape}")

    # Try loading checkpoint
    ckpt_path = "runs/fix_test3/best.pt"
    if not os.path.exists(ckpt_path):
        # Try other paths
        for alt in ["runs/fix_test3/phase1_epoch003.pt", "runs/fix_test2/best.pt"]:
            if os.path.exists(alt):
                ckpt_path = alt
                break
    
    if os.path.exists(ckpt_path):
        print(f"\n=== Loading checkpoint: {ckpt_path} ===")
        ckpt = torch.load(ckpt_path, map_location=device)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        elif "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"], strict=False)
        print("  Loaded.")
    else:
        print(f"\n  No checkpoint found, using fresh model")
    
    # Check confidence with eval mode
    val_loader = build_dataloader(root="./data/gtsdb_yolo", split="val", batch_size=2, augment=False, shuffle=False)
    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)
    
    model.eval()
    with torch.no_grad():
        out = model(imgs)
    preds = out["predictions"]
    
    if isinstance(preds, tuple):
        decoded = preds[0]  # [B, 47, 8400]
        scores = decoded[0, 4:, :]  # [43, 8400]
        max_scores, _ = scores.max(dim=0)
        
        print(f"\n=== Confidence distribution (eval mode) ===")
        print(f"  Min: {max_scores.min():.6f}")
        print(f"  Max: {max_scores.max():.6f}")
        print(f"  Mean: {max_scores.mean():.6f}")
        for t in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]:
            print(f"  > {t}: {(max_scores > t).sum().item()} anchors")

if __name__ == "__main__":
    main()
