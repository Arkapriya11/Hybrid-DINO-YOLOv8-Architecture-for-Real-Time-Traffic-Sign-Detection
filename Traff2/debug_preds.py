import torch
from src.model.hybrid_detector import HybridDetector

print("Loading model...")
model = HybridDetector(mode="m3", num_classes=43, img_size=640)
model.train()  # Set to training mode!

device = torch.device('cpu')
model = model.to(device)

print("Forward pass...")
x = torch.randn(2, 3, 640, 640, device=device)
out = model(x)
preds = out["predictions"]

print("\n=== DEBUG PREDICTIONS ===")
if isinstance(preds, (list, tuple)):
    print(f"Predictions type: {type(preds)}, len: {len(preds)}")
    for i, p in enumerate(preds):
        if isinstance(p, torch.Tensor):
            print(f"  Item {i} shape: {p.shape}, dtype: {p.dtype}")
        elif isinstance(p, (list, tuple)):
             print(f"  Item {i} is nested {type(p)} of len {len(p)}")
             for j, sub_p in enumerate(p):
                 if isinstance(sub_p, torch.Tensor):
                     print(f"    Sub-item {j} shape: {sub_p.shape}, min: {sub_p.min().item():.3f}")
        else:
            print(f"  Item {i} type: {type(p)}")
elif isinstance(preds, torch.Tensor):
    print(f"Predictions is Tensor, shape: {preds.shape}")
else:
    print(f"Type: {type(preds)}")

# Try to mock the v8DetectionLoss behavior
print("\nInvoking HybridDetectionLoss...")
from src.training.losses import HybridDetectionLoss
criterion = HybridDetectionLoss(model)
# fake label for batch 2
targets = [
    torch.tensor([[ 1., 0.5, 0.5, 0.1, 0.1 ]]),
    torch.tensor([[ 2., 0.6, 0.6, 0.2, 0.2 ], [3., 0.4, 0.4, 0.1, 0.1]])
]
try:
    loss, loss_dict = criterion(preds, targets, batch_size=2)
    print(f"Loss returned: {loss.item()}")
except Exception as e:
    import traceback
    traceback.print_exc()

