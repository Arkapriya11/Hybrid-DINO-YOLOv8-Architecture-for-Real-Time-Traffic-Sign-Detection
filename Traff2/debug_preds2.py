import torch
from src.model.hybrid_detector import HybridDetector
import pprint

model = HybridDetector(mode="m3", num_classes=43, img_size=640)
model.train()

x = torch.randn(2, 3, 640, 640)
out = model(x)
preds = out["predictions"]

print(f"Preds type: {type(preds)}")
if isinstance(preds, dict):
    print("Keys:", preds.keys())
    for k, v in preds.items():
         if isinstance(v, torch.Tensor):
             print(f"  {k}: {v.shape}")
         else:
             print(f"  {k}: type {type(v)}")
             if isinstance(v, list):
                 for j, item in enumerate(v):
                     if isinstance(item, torch.Tensor):
                         print(f"    {k}[{j}]: {item.shape}")
                     else:
                         print(f"    {k}[{j}]: {type(item)}")
