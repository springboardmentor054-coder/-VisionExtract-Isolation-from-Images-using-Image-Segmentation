import os
import sys

# Ensure current directory is in the path
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from PIL import Image
from inference import VisionExtractPipeline


def verify() -> bool:
    print("--- Starting VisionExtract Pipeline Verification ---")
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checkpoint_path = os.path.join(root_dir, "checkpoints", "best_model.pth")
    sample_image = os.path.join(root_dir, "outputs", "Input1.jpg")
    verify_out_dir = os.path.join(root_dir, "outputs", "verification")
    os.makedirs(verify_out_dir, exist_ok=True)
    out_path = os.path.join(verify_out_dir, "verified_input1_rgba.png")

    pipeline = VisionExtractPipeline(model_path=checkpoint_path, image_size=256)
    rgba, mask = pipeline.full_pipeline(
        sample_image, output_path=out_path, save=True, display=False, transparent=True
    )

    saved_img = Image.open(out_path)
    print(f"Checkpoint loaded: {pipeline.checkpoint_loaded}")
    print(f"Recorded Validation IoU: {pipeline.checkpoint_metadata['validation_iou']:.4f}")
    print(f"Output image mode: {saved_img.mode}, shape: {rgba.shape}, mask range: [{mask.min():.3f}, {mask.max():.3f}]")
    print("--- Verification Finished Successfully ---")
    return saved_img.mode == "RGBA" and rgba.shape[2] == 4


if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
