import logging
import os
import sys
import time
from typing import Dict, Optional, Tuple, Union

# Configure portable local cache directory (replacing hardcoded nonexistent E:\torch_cache)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL_CACHE_ROOT = os.path.join(PROJECT_ROOT, ".cache")
LOCAL_TORCH_CACHE = os.path.join(LOCAL_CACHE_ROOT, "torch")


def _configure_cache_dirs() -> None:
    os.makedirs(LOCAL_TORCH_CACHE, exist_ok=True)
    os.makedirs(os.path.join(LOCAL_CACHE_ROOT, "matplotlib"), exist_ok=True)
    os.makedirs(os.path.join(LOCAL_CACHE_ROOT, "ultralytics"), exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(LOCAL_CACHE_ROOT, "matplotlib"))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(LOCAL_CACHE_ROOT, "ultralytics"))
    existing_torch_home = os.environ.get("TORCH_HOME")
    if existing_torch_home:
        drive, _ = os.path.splitdrive(existing_torch_home)
        if not drive or os.path.exists(drive + os.sep):
            return
    os.environ["TORCH_HOME"] = LOCAL_TORCH_CACHE
    os.environ["XDG_CACHE_HOME"] = LOCAL_CACHE_ROOT


_configure_cache_dirs()

# Ensure src directory is in path for local imports
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dataset import get_val_transforms
from model import UNet

# Configure logging
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "inference.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class VisionExtractPipeline:
    """
    Subject segmentation & RGBA extraction pipeline using ResNet34-UNet.
    Recorded validation IoU on checkpoints/best_model.pth (Epoch 107): 0.6299.
    """

    RECORDED_VALIDATION_IOU = 0.6299

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        image_size: int = 256,
        auto_discover_checkpoint: bool = True,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available. Falling back to CPU.")
                self.device = torch.device("cpu")
            else:
                self.device = torch.device(device)
        else:
            self.device = device

        if image_size <= 0 or image_size % 32 != 0:
            raise ValueError(f"image_size must be a positive multiple of 32, got {image_size}")
        self.image_size = int(image_size)

        # Resolve model checkpoint path if not explicitly supplied
        if model_path is not None and not os.path.exists(model_path):
            raise FileNotFoundError(f"Requested model checkpoint does not exist: {model_path}")
        resolved_path = model_path
        if not resolved_path and auto_discover_checkpoint:
            default_best = os.path.join(PROJECT_ROOT, "checkpoints", "best_model.pth")
            if os.path.exists(default_best):
                resolved_path = default_best

        self.model_path = resolved_path
        has_valid_checkpoint = bool(self.model_path and os.path.exists(self.model_path))

        # Avoid downloading ImageNet ResNet34 weights when loading from a complete local checkpoint
        self.model = UNet(pretrained=not has_valid_checkpoint).to(self.device)
        self.checkpoint_loaded = False
        self.checkpoint_metadata: Dict[str, Optional[Union[int, float, str]]] = {
            "model_path": self.model_path,
            "epoch": None,
            "validation_iou": None,
            "validation_loss": None,
        }

        if has_valid_checkpoint and self.model_path is not None:
            try:
                checkpoint = torch.load(
                    self.model_path, map_location=self.device, weights_only=False
                )
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["model_state_dict"])
                    self.checkpoint_metadata["epoch"] = checkpoint.get("epoch")
                    self.checkpoint_metadata["validation_iou"] = checkpoint.get("iou")
                    self.checkpoint_metadata["validation_loss"] = checkpoint.get("loss")
                else:
                    self.model.load_state_dict(checkpoint)
                self.checkpoint_loaded = True
                logger.info(
                    f"Model loaded from {self.model_path} "
                    f"(epoch={self.checkpoint_metadata['epoch']}, "
                    f"val_iou={self.checkpoint_metadata['validation_iou']})"
                )
            except Exception as e:
                logger.error(f"Failed to load weights from {self.model_path}: {e}")
                raise RuntimeError(f"Failed to load checkpoint {self.model_path}: {e}") from e
        else:
            logger.warning(
                "No model checkpoint loaded. Using ImageNet encoder + uninitialized decoder."
            )

        self.model.eval()
        self.valid_formats = (".jpg", ".png", ".jpeg", ".webp", ".bmp")

    @staticmethod
    def _guided_filter(
        guide: np.ndarray, src: np.ndarray, radius: int, eps: float
    ) -> np.ndarray:
        """Edge-preserving Guided Filter for refining upscaled segmentation masks."""
        guide_f = guide.astype(np.float32) / 255.0
        src_f = src.astype(np.float32)

        if guide_f.ndim == 3:
            guide_gray = (
                cv2.cvtColor((guide_f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(
                    np.float32
                )
                / 255.0
            )
        else:
            guide_gray = guide_f

        ksize = (max(1, int(radius)), max(1, int(radius)))
        mean_i = cv2.boxFilter(guide_gray, -1, ksize)
        mean_p = cv2.boxFilter(src_f, -1, ksize)
        mean_ip = cv2.boxFilter(guide_gray * src_f, -1, ksize)
        cov_ip = mean_ip - mean_i * mean_p

        mean_ii = cv2.boxFilter(guide_gray * guide_gray, -1, ksize)
        var_i = mean_ii - mean_i * mean_i

        a = cov_ip / (var_i + eps)
        b = mean_p - a * mean_i

        mean_a = cv2.boxFilter(a, -1, ksize)
        mean_b = cv2.boxFilter(b, -1, ksize)

        return mean_a * guide_gray + mean_b

    def clean_mask(
        self,
        mask: np.ndarray,
        image_guide: Optional[np.ndarray] = None,
        refinement_intensity: float = 0.6,
    ) -> np.ndarray:
        """
        Refine predicted soft mask using edge-aware Guided Filtering and background halo suppression.
        Compatible with both standalone mask arrays and image-guided refinement.
        """
        mask_f = np.clip(mask.astype(np.float32), 0.0, 1.0)
        refinement_intensity = float(np.clip(refinement_intensity, 0.0, 1.0))

        if image_guide is not None and refinement_intensity > 0.0:
            h_g, w_g = mask_f.shape[:2]
            min_dim = min(h_g, w_g)
            # On very small ROIs (< 32px), large box-filter radii wash out foreground probabilities
            if min_dim < 32:
                return mask_f
            eps = 1e-5 + (1.0 - refinement_intensity) * 0.04
            max_safe_radius = max(2, min_dim // 10)
            radius = min(max_safe_radius, int(2 + 8 * refinement_intensity))
            refined = self._guided_filter(image_guide, mask_f, radius, eps)
            refined = np.clip(refined, 0.0, 1.0)

            # Suppress very low background halo without eroding valid foreground midtones
            if refinement_intensity >= 0.5:
                refined[refined < 0.05] = 0.0
                refined[refined > 0.98] = 1.0
            return refined.astype(np.float32)

        # Fallback morphological cleanup + slight feathering when no guide image is provided
        binary = (mask_f > 0.5).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        smoothed = cv2.GaussianBlur(cleaned.astype(np.float32), (3, 3), 0)
        return np.clip(smoothed, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def create_rgba_cutout(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Create a true 4-channel RGBA image (H, W, 4) with a valid alpha channel from an RGB image and mask.
        Background pixels with zero alpha have RGB channels cleared to prevent color fringes.
        """
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}")

        h, w = image_rgb.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        alpha = np.clip(np.round(mask.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        rgb_clean = image_rgb.astype(np.uint8).copy()
        rgb_clean[alpha == 0] = 0
        rgba = np.dstack([rgb_clean, alpha])
        return rgba

    def segment_array(
        self,
        image_rgb: np.ndarray,
        custom_size: Optional[int] = None,
        refinement: bool = True,
        refinement_intensity: float = 0.6,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run segmentation on an in-memory RGB numpy array.
        Returns:
            rgba_cutout: uint8 array of shape (H, W, 4) with true alpha channel
            final_mask: float32 array of shape (H, W) in [0.0, 1.0]
        """
        if image_rgb is None or image_rgb.size == 0:
            raise ValueError("Empty image array provided to segment_array.")

        h_orig, w_orig = image_rgb.shape[:2]
        target_size = int(custom_size) if custom_size else self.image_size
        if target_size <= 0 or target_size % 32 != 0:
            raise ValueError(f"Inference resolution must be a positive multiple of 32, got {target_size}")

        transforms = get_val_transforms(image_size=target_size)

        # 1. Preprocess (Aspect-ratio preserving LongestMaxSize + PadIfNeeded)
        augmented = transforms(image=image_rgb)
        input_tensor = augmented["image"].unsqueeze(0).to(self.device)

        # 2. Model Prediction
        with torch.inference_mode():
            output = self.model(input_tensor)
            prediction = torch.sigmoid(output).squeeze().cpu().numpy()

        # 3. Undo PadIfNeeded centering
        scale = target_size / max(h_orig, w_orig)
        new_h, new_w = max(1, int(h_orig * scale)), max(1, int(w_orig * scale))
        pad_top = (target_size - new_h) // 2
        pad_left = (target_size - new_w) // 2

        valid_mask = prediction[pad_top : pad_top + new_h, pad_left : pad_left + new_w]

        # 4. Upscale to original resolution & refine edges
        upscaled_mask = cv2.resize(valid_mask, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        if refinement:
            final_mask = self.clean_mask(
                upscaled_mask, image_guide=image_rgb, refinement_intensity=refinement_intensity
            )
        else:
            final_mask = np.clip(upscaled_mask, 0.0, 1.0).astype(np.float32)

        rgba_cutout = self.create_rgba_cutout(image_rgb, final_mask)
        return rgba_cutout, final_mask

    def full_pipeline(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        save: bool = True,
        display: bool = False,
        custom_size: Optional[int] = None,
        refinement: bool = True,
        refinement_intensity: float = 0.6,
        transparent: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        End-to-end segmentation pipeline: Preprocess -> Predict -> Unpad -> Upscale -> Refine -> Output.
        When transparent=True (default), outputs a 4-channel RGBA image with transparent background.
        When transparent=False, outputs a 3-channel RGB image with black background.
        """
        if not image_path.lower().endswith(self.valid_formats):
            raise ValueError(
                f"Invalid image format: {image_path}. Supported: {self.valid_formats}"
            )

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        rgba_cutout, final_mask = self.segment_array(
            image_rgb,
            custom_size=custom_size,
            refinement=refinement,
            refinement_intensity=refinement_intensity,
        )

        if transparent:
            isolated_output = rgba_cutout
        else:
            isolated_output = (image_rgb * final_mask[:, :, None]).astype(np.uint8)

        # Save Output
        if save:
            if not output_path:
                timestamp = str(int(time.time() * 1000))
                output_folder = os.path.join(PROJECT_ROOT, "outputs")
                os.makedirs(output_folder, exist_ok=True)
                output_path = os.path.join(output_folder, f"isolated_{timestamp}.png")
            else:
                parent_dir = os.path.dirname(output_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)

            # Ensure PNG format when saving RGBA transparency
            if transparent and output_path.lower().endswith((".jpg", ".jpeg")):
                rgb_black = (image_rgb * final_mask[:, :, None]).astype(np.uint8)
                Image.fromarray(rgb_black, mode="RGB").save(output_path)
            elif transparent:
                Image.fromarray(rgba_cutout, mode="RGBA").save(output_path)
            else:
                Image.fromarray(isolated_output, mode="RGB").save(output_path)
            logger.info(f"Output saved: {output_path}")

        if display:
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(image_rgb)
            plt.title("Original")
            plt.axis("off")
            plt.subplot(1, 2, 2)
            plt.imshow(isolated_output)
            plt.title("Isolated (RGBA)" if transparent else "Isolated (Black BG)")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        return isolated_output, final_mask

    def batch_inference(
        self,
        folder_path: str,
        output_dir: str = "outputs",
        transparent: bool = True,
    ) -> list[str]:
        """Process all valid images in a folder and return generated output file paths."""
        if not os.path.exists(folder_path):
            logger.error(f"Folder {folder_path} does not exist.")
            return []

        images = [
            f for f in os.listdir(folder_path) if f.lower().endswith(self.valid_formats)
        ]
        logger.info(f"Found {len(images)} images. Processing batch...")

        os.makedirs(output_dir, exist_ok=True)
        saved_paths: list[str] = []
        start_time = time.time()
        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            stem = os.path.splitext(img_name)[0]
            out_path = os.path.join(output_dir, f"isolated_{stem}.png")
            try:
                self.full_pipeline(
                    img_path,
                    output_path=out_path,
                    save=True,
                    display=False,
                    transparent=transparent,
                )
                saved_paths.append(out_path)
            except Exception as e:
                logger.error(f"Error processing {img_name}: {e}")

        logger.info(f"Batch completed in: {time.time() - start_time:.2f}s.")
        return saved_paths


def resolve_default_checkpoint(checkpoint_dir: str = "checkpoints") -> Optional[str]:
    """Locate best_model.pth or latest epoch checkpoint."""
    if not os.path.exists(checkpoint_dir):
        checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
        if checkpoints:
            if "best_model.pth" in checkpoints:
                return os.path.join(checkpoint_dir, "best_model.pth")
            checkpoints.sort(
                key=lambda x: int(x.split("_")[-1].split(".")[0]) if "epoch" in x else 0
            )
            return os.path.join(checkpoint_dir, checkpoints[-1])
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VisionExtract Subject Isolation CLI")
    parser.add_argument("--image", type=str, help="Path to a single image")
    parser.add_argument("--dir", type=str, help="Path to a directory for batch processing")
    parser.add_argument("--output", type=str, help="Specify output path for single image")
    parser.add_argument(
        "--output_dir", type=str, default="outputs", help="Output directory for batch"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to model checkpoint (.pth)"
    )
    parser.add_argument("--size", type=int, default=256, help="Inference resolution (multiple of 32)")
    parser.add_argument(
        "--no-transparent",
        action="store_true",
        help="Output 3-channel black background instead of 4-channel RGBA transparent PNG",
    )
    parser.add_argument(
        "--no-refinement",
        action="store_true",
        help="Disable Guided Filter edge refinement",
    )
    parser.add_argument(
        "--display", action="store_true", help="Display results using Matplotlib"
    )

    args = parser.parse_args()

    model_path = args.checkpoint or resolve_default_checkpoint()
    pipeline = VisionExtractPipeline(model_path=model_path, image_size=args.size)

    if args.image:
        pipeline.full_pipeline(
            args.image,
            output_path=args.output,
            save=True,
            display=args.display,
            refinement=not args.no_refinement,
            transparent=not args.no_transparent,
        )
    elif args.dir:
        pipeline.batch_inference(
            args.dir,
            output_dir=args.output_dir,
            transparent=not args.no_transparent,
        )
    else:
        print(
            "Usage: python src/inference.py --image <path> [--output <path>] OR --dir <path>"
        )
