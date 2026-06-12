import torch
import torch.nn.functional as F
from ultralytics.utils.tal import TaskAlignedAssigner
from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader
import numpy as np

def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y

def box_iou(box1, box2):
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    inter_x1 = torch.max(box1[:, None, 0], box2[None, :, 0])
    inter_y1 = torch.max(box1[:, None, 1], box2[None, :, 1])
    inter_x2 = torch.min(box1[:, None, 2], box2[None, :, 2])
    inter_y2 = torch.min(box1[:, None, 3], box2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)

def main():
    print("Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridDetector(mode="m1", num_classes=43).to(device)
    model.eval()

    val_loader = build_dataloader(root="./data/gtsdb_yolo", split="val", batch_size=1, augment=False, shuffle=False)
    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)
    gt = targets[0].to(device) # [N, 5] normalized cls,xc,yc,w,h
    
    with torch.no_grad():
        out = model(imgs)
        preds = out["predictions"][0] if isinstance(out["predictions"], tuple) else out["predictions"]
        
    preds = preds.transpose(1, 2) # [B, 8400, 4+nc]
    preds = preds[0] # [8400, 47]
    
    pred_boxes = preds[:, :4] # pixel xywh
    pred_scores = preds[:, 4:] # sigmoid scores
    
    print(f"Pred Scores shape: {pred_scores.shape}") # Should be [8400, 43]
    
    gt_pixel_xywh = gt[:, 1:] * 640
    gt_pixel_xyxy = xywh2xyxy(gt_pixel_xywh)
    pred_pixel_xyxy = xywh2xyxy(pred_boxes)
    
    ious = box_iou(gt_pixel_xyxy, pred_pixel_xyxy) # [N, 8400]
    max_iou_per_gt, _ = ious.max(dim=1)
    
    print(f"\nGT boxes (pixel xywh):\n{gt_pixel_xywh}")
    print(f"Max IoU with ANY predicted box: {max_iou_per_gt.tolist()}")
    
    print("\nLet's check the size of predicted boxes around the GT center:")
    # Find anchor closest to GT center
    gt_cx, gt_cy = gt_pixel_xywh[0, 0], gt_pixel_xywh[0, 1]
    dist = (pred_boxes[:, 0] - gt_cx)**2 + (pred_boxes[:, 1] - gt_cy)**2
    closest_idx = dist.argmin()
    
    print(f"Closest anchor pred box (xywh): {pred_boxes[closest_idx]}")
    print(f"GT box (xywh): {gt_pixel_xywh[0]}")
    print(f"IoU between closest anchor and GT: {ious[0, closest_idx].item()}")
    
    print("\n--- Testing Random Init of CV2 (Regression Branch) ---")
    head = model.yolo.model.model[-1]
    import torch.nn as _nn
    for branch in head.cv2:
        last_conv = branch[-1] if isinstance(branch[-1], _nn.Conv2d) else branch[-1].conv
        _nn.init.xavier_uniform_(last_conv.weight)
        _nn.init.zeros_(last_conv.bias)
        
    with torch.no_grad():
        out2 = model(imgs)
        preds2 = out2["predictions"][0].transpose(0, 1)
        pred_boxes2 = preds2[:, :4]
        
    ious2 = box_iou(gt_pixel_xyxy, xywh2xyxy(pred_boxes2))
    max_iou2, _ = ious2.max(dim=1)
    
    print(f"\nMax IoU after re-init cv2: {max_iou2.tolist()}")
    dist2 = (pred_boxes2[:, 0] - gt_cx)**2 + (pred_boxes2[:, 1] - gt_cy)**2
    closest_idx2 = dist2.argmin()
    print(f"Closest anchor pred box after re-init (xywh): {pred_boxes2[closest_idx2]}")

if __name__ == "__main__":
    main()
