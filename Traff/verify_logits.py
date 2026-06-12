import torch
from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader

def main():
    print("Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridDetector(mode="m1", num_classes=43).to(device)
    model.train() # We want raw logits, eval() applies sigmoid

    val_loader = build_dataloader(root="./data/gtsdb_yolo", split="val", batch_size=1, augment=False, shuffle=False)
    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)
    
    with torch.no_grad():
        out = model.yolo.model(imgs)
        
    print(f"out type: {type(out)}")
    
    if isinstance(out, (list, tuple)):
        preds = out
    elif isinstance(out, dict) and "predictions" in out:
        preds = out["predictions"]
    elif hasattr(out, "shape"):
        preds = [out]
    else:
        print(f"out: {out}")
        return
        
    if isinstance(preds, tuple):
        preds = preds[0]
        
    for i, feat in enumerate(preds):
        print(f"\n--- Feature Map {i} ---")
        if isinstance(feat, torch.Tensor):
            print(f"feat shape: {feat.shape}")
            
            reg_max = 16
            split_idx = reg_max * 4
            
            if feat.shape[1] > split_idx:
                cls_logits = feat[:, split_idx:, ...]
                
                min_logit = cls_logits.min().item()
                max_logit = cls_logits.max().item()
                mean_logit = cls_logits.mean().item()
                
                print(f"Raw Logits: min={min_logit:.4f}, max={max_logit:.4f}, mean={mean_logit:.4f}")
                
                cls_scores = torch.sigmoid(cls_logits)
                min_score = cls_scores.min().item()
                max_score = cls_scores.max().item()
                mean_score = cls_scores.mean().item()
                
                print(f"Sigmoid Scores: min={min_score:.4f}, max={max_score:.4f}, mean={mean_score:.4f}")
        reg_max = 16
        nc = 43
        split_idx = reg_max * 4
        
        box_preds = feat[:, :split_idx, ...]
        cls_logits = feat[:, split_idx:, ...]
        
        print(f"Cls Logits shape: {cls_logits.shape}")
        
        # Print min/max logits
        min_logit = cls_logits.min().item()
        max_logit = cls_logits.max().item()
        mean_logit = cls_logits.mean().item()
        
        print(f"Raw Logits: min={min_logit:.4f}, max={max_logit:.4f}, mean={mean_logit:.4f}")
        
        # Apply sigmoid and print
        cls_scores = torch.sigmoid(cls_logits)
        min_score = cls_scores.min().item()
        max_score = cls_scores.max().item()
        mean_score = cls_scores.mean().item()
        
        print(f"Sigmoid Scores: min={min_score:.4f}, max={max_score:.4f}, mean={mean_score:.4f}")
        
    print("\nVerification Complete.")

if __name__ == "__main__":
    main()
