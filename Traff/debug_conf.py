"""Quick check: what conf values does the model actually output after training?"""
import torch
from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridDetector(mode="m1", num_classes=43).to(device)
    
    # Simulate 1 quick epoch to see what confidences look like
    val_loader = build_dataloader(root="./data/gtsdb_yolo", split="val", batch_size=1, augment=False, shuffle=False)
    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)

    # EVAL mode
    model.eval()
    with torch.no_grad():
        out = model(imgs)
    preds = out["predictions"]
    
    print(f"preds type: {type(preds)}")
    if isinstance(preds, tuple):
        decoded = preds[0]  # [B, 47, 8400]
        print(f"decoded shape: {decoded.shape}")
        
        # First 4 channels = xyxy boxes, rest = class scores (already sigmoid'd in eval)
        boxes = decoded[0, :4, :]  # [4, 8400]
        scores = decoded[0, 4:, :]  # [43, 8400]
        
        # Max conf per anchor
        max_per_anchor, cls_ids = scores.max(dim=0)  # [8400]
        
        print(f"\n=== Score distribution ===")
        print(f"Min score: {max_per_anchor.min().item():.6f}")
        print(f"Max score: {max_per_anchor.max().item():.6f}")
        print(f"Mean score: {max_per_anchor.mean().item():.6f}")
        print(f"Median score: {max_per_anchor.median().item():.6f}")
        
        # How many pass various thresholds?
        for thresh in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]:
            n = (max_per_anchor > thresh).sum().item()
            print(f"  > {thresh}: {n} anchors")
        
        # Top 10 
        topk_vals, topk_idx = max_per_anchor.topk(10)
        print(f"\nTop 10 confidences: {topk_vals.tolist()}")
        print(f"Top 10 class IDs:   {cls_ids[topk_idx].tolist()}")
        
        # Corresponding boxes
        top_boxes = boxes[:, topk_idx]  # [4, 10]
        print(f"Top 10 boxes (xyxy):")
        for i in range(min(5, len(topk_idx))):
            print(f"  [{top_boxes[0,i]:.1f}, {top_boxes[1,i]:.1f}, {top_boxes[2,i]:.1f}, {top_boxes[3,i]:.1f}]  conf={topk_vals[i]:.4f}  cls={cls_ids[topk_idx[i]]}")
        
        # GT
        t = targets[0]
        print(f"\nGT: {t}")
        if t.numel() > 0:
            from src.utils.metrics import xywh_to_xyxy
            gt_xyxy = xywh_to_xyxy(t[:, 1:] * 640)
            print(f"GT pixel xyxy: {gt_xyxy[0].tolist()}")

    # Now try NMS manually with very low threshold
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression
    
    print(f"\n=== NMS Test ===")
    for thresh in [0.001, 0.005, 0.01, 0.02]:
        results = non_max_suppression(
            decoded, conf_thres=thresh, iou_thres=0.45, max_det=100, agnostic=True
        )
        n_det = results[0].shape[0] if len(results) > 0 else 0
        print(f"  conf_thresh={thresh}: {n_det} detections")
        if n_det > 0 and n_det < 20:
            print(f"    Conf range: [{results[0][:,4].min():.4f}, {results[0][:,4].max():.4f}]")

if __name__ == "__main__":
    main()
