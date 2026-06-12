"""sanity_check_metrics.py — End-to-end validation pipeline sanity check."""
import torch
from src.model.hybrid_detector import HybridDetector
from src.training.trainer import Trainer
from src.data.dataset import build_dataloader
from src.utils.metrics import DetectionMetrics

model = HybridDetector(mode="m3", num_classes=43, img_size=640)
model.eval()

val_loader = build_dataloader(
    root="./data/gtsdb_yolo", split="val",
    img_size=640, batch_size=4, num_workers=0
)
metrics = DetectionMetrics(num_classes=43)

for i, (imgs, targets) in enumerate(val_loader):
    if i >= 2:
        break
    with torch.no_grad():
        out = model(imgs)
    preds_raw = out["predictions"]
    preds_nms = Trainer._postprocess(preds_raw, img_size=640, conf_thresh=0.01)
    dets = [len(r) for r in preds_nms]
    print(f"Batch {i}: NMS dets per image: {dets}")
    metrics.update(preds_nms, targets, img_size=640)

res = metrics.compute()
print()
print("Metrics (untrained model, conf_thresh=0.01):")
print(f"  mAP50:     {res['mAP50']:.4f}")
print(f"  precision: {res['precision']:.4f}")
print(f"  recall:    {res['recall']:.4f}")
print()
print("NOTE: mAP=0 is EXPECTED for an untrained model.")
print("What matters: no crash = pipeline is healthy.")
