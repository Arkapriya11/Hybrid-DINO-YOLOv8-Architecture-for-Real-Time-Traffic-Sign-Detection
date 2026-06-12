import torch
from src.training.trainer import Trainer

def test_nms():
    print("Creating dummy prediction tensor...")
    # Create a dummy prediction tensor
    # Format typically expected: [batch_size, num_classes + 4, num_anchors]
    # For 43 classes, it's 47. We'll use batch=1, anchors=100.
    dummy_pred = torch.rand(1, 47, 100)
    
    print("\nRunning dummy tensor through _postprocess...")
    try:
        # call the static method
        results = Trainer._postprocess(dummy_pred, img_size=640)
        print(f"Success! Output is a list of length: {len(results)}")
        if len(results) > 0:
            print(f"First result shape: {results[0].shape}")
            print(f"First result device: {results[0].device}")
    except Exception as e:
        print(f"FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_nms()
