import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.model.hybrid_detector import HybridDetector
from src.data.dataset import build_dataloader

def xywh2xyxy(x):
    """Convert [x_c, y_c, w, h] to [x1, y1, x2, y2]"""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y

def denormalize_image(img_tensor):
    """Convert ImageNet normalized tensor back to numpy uint8 image"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img_tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img_tensor.device)
    img = img_tensor * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return np.ascontiguousarray((img * 255).astype(np.uint8))

def main():
    print("Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model (M1 is fine just to test coordinate alignment of the head)
    model = HybridDetector(mode="m1", num_classes=43).to(device)
    model.eval()

    print("Loading dataloader...")
    val_loader = build_dataloader(
        root="./data/gtsdb_yolo",
        split="val",
        batch_size=3,
        augment=False,
        shuffle=True
    )

    imgs, targets = next(iter(val_loader))
    imgs = imgs.to(device)
    
    with torch.no_grad():
        # Eval mode returns dict with "predictions", which for Ultralytics is usually
        # [B, 4+nc, anchors] containing [x_c, y_c, w, h, cls1, cls2, ...] in PIXELS
        out = model(imgs)
        
    # YOLOv8 returns shape [B, 4+nc, 8400]
    preds = out["predictions"][0] if isinstance(out["predictions"], tuple) else out["predictions"]
    if isinstance(preds, list):
        print("Model returned list of features instead of decoded boxes. Are we in eval mode?")
        return
        
    print(f"\nRaw Predictions Shape: {preds.shape}")
    
    # YOLOv8 format: [B, 4+nc, anchors]
    # Let's transpose to [B, anchors, 4+nc]
    preds = preds.transpose(1, 2)
    print(f"Transposed Predictions Shape: {preds.shape}")

    os.makedirs("debug_vis", exist_ok=True)

    for i in range(min(3, len(imgs))):
        img_np = denormalize_image(imgs[i])
        img_h, img_w = img_np.shape[:2]
        
        # 1. Process GT Boxes (Normalized xywh -> Pixel xyxy)
        gt = targets[i].cpu()
        print(f"\n--- Image {i} ---")
        print(f"GT normalized [cls, xc, yc, w, h]:\n{gt[:2]}") # Print first 2
        
        gt_boxes_pixel_xywh = gt[:, 1:] * torch.tensor([img_w, img_h, img_w, img_h])
        gt_boxes_pixel_xyxy = xywh2xyxy(gt_boxes_pixel_xywh).numpy()
        
        print(f"GT pixel xyxy:\n{gt_boxes_pixel_xyxy[:2]}")

        # 2. Process Pred Boxes (Pixel xywh -> Pixel xyxy)
        pred_i = preds[i] # [8400, 47]
        
        # Get max class score for each anchor to filter
        cls_scores = pred_i[:, 4:]
        max_scores, max_classes = torch.max(cls_scores, dim=1)
        
        # Get top 50 boxes by confidence
        topk = min(50, len(max_scores))
        top_scores, top_idx = torch.topk(max_scores, topk)
        
        top_preds = pred_i[top_idx]
        pred_boxes_pixel_xywh = top_preds[:, :4].cpu()
        pred_boxes_pixel_xyxy = xywh2xyxy(pred_boxes_pixel_xywh).numpy()
        
        print(f"Top 2 Pred pixel xywh (BEFORE NMS):\n{pred_boxes_pixel_xywh[:2]}")
        print(f"Top 2 Pred pixel xyxy (BEFORE NMS):\n{pred_boxes_pixel_xyxy[:2]}")
        print(f"Top 2 Pred confidences: {top_scores[:2].tolist()}")
        
        # 3. Draw
        # Draw Preds in RED
        for box in pred_boxes_pixel_xyxy:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img_np, (x1, y1), (x2, y2), (255, 0, 0), 1)
            
        # Draw GTs in GREEN (thicker)
        for box in gt_boxes_pixel_xyxy:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
        # Save
        cv2.imwrite(f"debug_vis/verify_img_{i}.png", cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        print(f"Saved debug_vis/verify_img_{i}.png")

if __name__ == "__main__":
    main()
