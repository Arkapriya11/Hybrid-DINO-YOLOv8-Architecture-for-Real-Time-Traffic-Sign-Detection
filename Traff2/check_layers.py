import torch
from src.model.yolo_branch import YOLOv8Branch
print("Loading model...")
branch = YOLOv8Branch()
for i, m in enumerate(branch.model.model):
    print(f"Layer {i}: {type(m).__name__}, f={getattr(m, 'f', None)}")
