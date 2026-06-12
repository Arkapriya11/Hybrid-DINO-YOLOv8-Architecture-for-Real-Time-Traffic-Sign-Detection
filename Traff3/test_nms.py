import torch
from src.model.hybrid_detector import HybridDetector
from src.training.trainer import Trainer

def test_nms_with_yolov8():
    # 1. Initialize model
    model = HybridDetector(
        mode="m1",
        num_classes=43,
        yolo_weights="yolov8n.pt",
        img_size=640
    )
    model.eval()
    
    # 2. Create dummy input
    dummy_img = torch.randn(2, 3, 640, 640)
    
    # 3. Forward pass
    with torch.no_grad():
        out = model(dummy_img)
        preds_raw = out["predictions"]
        
    print(f"Raw predictions shape / type: {type(preds_raw)}")
    if isinstance(preds_raw, list):
        print(f"List length: {len(preds_raw)}, first elem shape: {preds_raw[0].shape}")
    elif isinstance(preds_raw, tuple):
        print(f"Tuple length: {len(preds_raw)}, first elem shape: {preds_raw[0].shape}")
    else:
        print(f"Tensor shape: {preds_raw.shape}")
        
    # 4. Test postprocessing (NMS)
    print("Running Trainer._postprocess NMS...")
    results = Trainer._postprocess(preds_raw, img_size=640)
    
    print(f"NMS Results type: {type(results)}")
    print(f"Number of processed images (should match batch size 2): {len(results)}")
    
    for i, res in enumerate(results):
        print(f"Image {i} NMS output shape: {res.shape}")
        # res should be [N, 6] -> [x1, y1, x2, y2, conf, cls]
        assert res.dim() == 2 and res.size(1) == 6, f"Expected [N, 6], got {res.shape}"
        
    print("SUCCESS: NMS postprocessing works correctly with YOLOv8 outputs!")

if __name__ == "__main__":
    test_nms_with_yolov8()
