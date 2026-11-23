r"""
Hybrid Product Segmentation Service combining YOLOv8 Instance Masks and ResNet34-UNet.

Explicitly Documented Mask Selection & Review Decision Rules:
1. Do NOT assume naive averaging/fusion of YOLOv8-seg and ResNet34-UNet masks improves accuracy.
   ResNet34-UNet (`checkpoints/best_model.pth`, recorded COCO validation IoU = 0.6299) is a
   class-agnostic foreground saliency network trained at 256x256, whereas YOLOv8-seg produces
   instance-aware prototype masks at 1/4 stride.
2. For each selected representative product observation:
   - Extract the padded ROI crop `[rx1, ry1, rx2, ry2]` and preserve the unaltered original crop.
   - Extract the aligned YOLOv8-seg binary ROI mask $M_{\text{YOLO}}$.
   - Run the loaded ResNet34-UNet on the ROI crop to obtain soft probability mask $M_{\text{UNet}}$.
   - Compute Mask Agreement IoU:
     $$\text{IoU}_{\text{agreement}} = \frac{|M_{\text{YOLO}} \cap (M_{\text{UNet}} \ge 0.5)|}{|M_{\text{YOLO}} \cup (M_{\text{UNet}} \ge 0.5)|}$$
   - Evaluate mask validity for each mask:
     * Coverage ratio within `[0.02, 0.97]` of the ROI area.
     * Border leakage ratio (fraction of ROI perimeter pixels > 0.5) $\le 0.78$.
3. Decision Policy:
   - Rule 1 (High Agreement: $\text{IoU}_{\text{agreement}} \ge 0.55$ and both masks valid):
     Constrain the ResNet34-UNet soft mask to the dilated YOLO instance support region
     (eliminating exterior background saliency blobs) and refine edges using the OpenCV
     Guided Filter (`clean_mask`). `segmentation_model_used = "hybrid_guided_unet"`,
     `needs_review = False`.
   - Rule 2 (Disagreement: $\text{IoU}_{\text{agreement}} < 0.55$ or one mask fails validity):
     Do NOT fuse disagreeing masks. Automatically set `needs_review = True` with an explicit
     `review_reason` citing the measured $\text{IoU}_{\text{agreement}}$ and validity diagnostics.
     Select the valid single-model mask (`yolov8_seg_guided` if U-Net leaked into the ROI border,
     or `resnet34_unet` if valid) to generate the provisional RGBA asset for human inspection.
   - Rule 3 (Both masks invalid):
     Set `needs_review = True`, `mask_is_valid = False`, and fall back to the raw bounding-box
     YOLO mask so transparent PNG asset creation completes with full provenance.
"""

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from backend.app.config import settings
from backend.app.services.gpu_coordinator import gpu_execution_lock
from backend.app.services.yolo_service import DetectionInstance

PROJECT_ROOT = settings.project_root
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.inference import VisionExtractPipeline

logger = logging.getLogger(__name__)


@dataclass
class MaskValidityReport:
    coverage_ratio: float
    border_leakage_ratio: float
    largest_component_ratio: float
    is_valid: bool


@dataclass
class HybridSegmentationOutput:
    roi_bbox_xyxy: Tuple[int, int, int, int]
    width: int
    height: int
    agreement_iou: float
    selected_mask_coverage: float
    mask_is_valid: bool
    segmentation_model_used: str
    needs_review: bool
    review_reason: Optional[str]
    source_frame_path: str
    original_crop_path: str
    segmentation_mask_path: str
    rgba_asset_path: str
    rgba_sha256: str
    rgba_file_size_bytes: int
    border_leakage_ratio: float = 0.0
    largest_component_ratio: float = 1.0
    mask_source: str = "real_instance_mask"


class HybridSegmentationService:
    """
    Executes ROI-cropped ResNet34-UNet segmentation alongside YOLOv8 instance masks,
    evaluates cross-model agreement IoU, enforces explicit review routing on disagreement,
    and saves provenance-linked 4-channel RGBA PNG cutouts.
    """

    def __init__(
        self,
        unet_pipeline: Optional[VisionExtractPipeline] = None,
        agreement_iou_threshold: float = 0.55,
        roi_padding_ratio: float = 0.10,
        enable_sam2: Optional[bool] = None,
    ):
        self.unet_pipeline = unet_pipeline or VisionExtractPipeline(
            model_path=str(settings.resnet_unet_checkpoint),
            image_size=settings.resnet_unet_default_size,
        )
        self.agreement_iou_threshold = float(agreement_iou_threshold)
        self.roi_padding_ratio = float(np.clip(roi_padding_ratio, 0.0, 0.35))
        if enable_sam2 is None:
            # Keep injected dummy U-Net unit tests deterministic unless SAM 2 is explicitly requested.
            self.enable_sam2 = (
                unet_pipeline is None
                and bool(getattr(settings, "enable_sam2_refinement", True))
                and settings.sam2_checkpoint.exists()
            )
        else:
            self.enable_sam2 = bool(enable_sam2) and settings.sam2_checkpoint.exists()
        self._sam2_model: Any = None
        self._sam2_failed: bool = False

    def _get_sam2_model(self) -> Any:
        if not self.enable_sam2 or self._sam2_failed:
            return None
        if self._sam2_model is not None:
            return self._sam2_model
        try:
            from ultralytics import SAM

            self._sam2_model = SAM(str(settings.sam2_checkpoint))
            logger.info(f"Loaded SAM 2 refiner from {settings.sam2_checkpoint}")
            return self._sam2_model
        except Exception as err:
            logger.warning(f"SAM 2 checkpoint unavailable or failed to load ({err}); using hybrid U-Net.")
            self._sam2_failed = True
            return None

    @staticmethod
    def _filter_small_components(mask_soft: np.ndarray, min_rel_area: float = 0.05) -> np.ndarray:
        bin_mask = (mask_soft >= 0.5).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        if num_labels <= 2:
            return mask_soft
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas)) if len(areas) > 0 else 0
        if max_area <= 0:
            return mask_soft
        keep = np.zeros_like(bin_mask, dtype=bool)
        for lbl_idx in range(1, num_labels):
            if int(stats[lbl_idx, cv2.CC_STAT_AREA]) >= max(16, int(max_area * min_rel_area)):
                keep |= (labels == lbl_idx)
        return np.where(keep, mask_soft, 0.0).astype(np.float32)

    def _postprocess_sam2_full_mask(
        self,
        sm_raw: np.ndarray,
        frame_h: int,
        frame_w: int,
        rx1: int,
        ry1: int,
        rx2: int,
        ry2: int,
        bbox_support: np.ndarray,
    ) -> Optional[np.ndarray]:
        roi_h, roi_w = ry2 - ry1, rx2 - rx1
        sm = sm_raw.astype(np.float32)
        if sm.shape[:2] != (frame_h, frame_w):
            sm = cv2.resize(sm, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
        sam_roi = np.clip(sm[ry1:ry2, rx1:rx2], 0.0, 1.0)
        if sam_roi.shape[:2] != (roi_h, roi_w):
            return None
        sam_roi = sam_roi * bbox_support
        return self._filter_small_components(sam_roi, min_rel_area=0.05)

    def _segment_with_sam2_roi(
        self,
        frame_bgr: np.ndarray,
        detection: DetectionInstance,
        rx1: int,
        ry1: int,
        rx2: int,
        ry2: int,
        bbox_support: np.ndarray,
    ) -> Optional[np.ndarray]:
        sam_model = self._get_sam2_model()
        if sam_model is None:
            return None
        frame_h, frame_w = frame_bgr.shape[:2]
        try:
            with gpu_execution_lock("sam2_single_roi"):
                sam_res = sam_model.predict(
                    source=frame_bgr,
                    bboxes=[list(detection.bbox_xyxy)],
                    verbose=False,
                )[0]
                if sam_res.masks is None or len(sam_res.masks.data) == 0:
                    return None
                sm = sam_res.masks.data[0].detach().cpu().numpy()
            return self._postprocess_sam2_full_mask(
                sm_raw=sm,
                frame_h=frame_h,
                frame_w=frame_w,
                rx1=rx1,
                ry1=ry1,
                rx2=rx2,
                ry2=ry2,
                bbox_support=bbox_support,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            logger.warning(f"SAM 2 refinement error ({err}); falling back to Hybrid U-Net.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None

    def batch_segment_sam2_rois_for_frame(
        self,
        frame_bgr: np.ndarray,
        items: List[Tuple[Any, DetectionInstance]],
    ) -> Dict[Any, Optional[np.ndarray]]:
        """
        Batch multiple bounding-box prompts belonging to the same `frame_bgr` into a single
        SAM 2.1 predictor call so the Hiera image encoder runs once per frame while preserving
        strict 1-to-1 observation-to-mask mapping. Falls back safely to per-box inference if
        returned mask count mismatches.
        """
        if not items:
            return {}
        sam_model = self._get_sam2_model()
        if sam_model is None:
            return {k: None for k, _ in items}

        frame_h, frame_w = frame_bgr.shape[:2]
        roi_specs: List[Tuple[Any, DetectionInstance, int, int, int, int, np.ndarray]] = []
        for obs_key, det in items:
            rx1, ry1, rx2, ry2 = self.compute_padded_roi(det.bbox_xyxy, frame_w, frame_h)
            bbox_support = self.build_bbox_support_envelope(
                det.bbox_xyxy, rx1=rx1, ry1=ry1, roi_w=rx2 - rx1, roi_h=ry2 - ry1, margin_px=4
            )
            roi_specs.append((obs_key, det, rx1, ry1, rx2, ry2, bbox_support))

        if len(roi_specs) == 1:
            obs_key, det, rx1, ry1, rx2, ry2, bbox_support = roi_specs[0]
            return {
                obs_key: self._segment_with_sam2_roi(
                    frame_bgr=frame_bgr,
                    detection=det,
                    rx1=rx1,
                    ry1=ry1,
                    rx2=rx2,
                    ry2=ry2,
                    bbox_support=bbox_support,
                )
            }

        bboxes = [list(det.bbox_xyxy) for _, det, *_ in roi_specs]
        try:
            with gpu_execution_lock("sam2_batched_frame"):
                sam_res_list = sam_model.predict(
                    source=frame_bgr,
                    bboxes=bboxes,
                    verbose=False,
                )
                sam_res = sam_res_list[0] if sam_res_list and len(sam_res_list) > 0 else None
                if (
                    sam_res is not None
                    and sam_res.masks is not None
                    and len(sam_res.masks.data) == len(roi_specs)
                ):
                    masks_np = sam_res.masks.data.detach().cpu().numpy()
                else:
                    masks_np = None
            if masks_np is not None:
                out: Dict[Any, Optional[np.ndarray]] = {}
                for idx, (obs_key, _det, rx1, ry1, rx2, ry2, bbox_support) in enumerate(roi_specs):
                    out[obs_key] = self._postprocess_sam2_full_mask(
                        sm_raw=masks_np[idx],
                        frame_h=frame_h,
                        frame_w=frame_w,
                        rx1=rx1,
                        ry1=ry1,
                        rx2=rx2,
                        ry2=ry2,
                        bbox_support=bbox_support,
                    )
                return out
            logger.warning(
                f"Batched SAM 2 returned {0 if (sam_res is None or sam_res.masks is None) else len(sam_res.masks.data)} "
                f"masks for {len(roi_specs)} prompts; falling back to single-box inference."
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            logger.warning(f"Batched SAM 2 inference failed ({err}); falling back to single-box inference.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            obs_key: self._segment_with_sam2_roi(
                frame_bgr=frame_bgr,
                detection=det,
                rx1=rx1,
                ry1=ry1,
                rx2=rx2,
                ry2=ry2,
                bbox_support=bbox_support,
            )
            for obs_key, det, rx1, ry1, rx2, ry2, bbox_support in roi_specs
        }

    def _run_unet_on_roi(self, roi_rgb: np.ndarray) -> np.ndarray:
        """Run ResNet34-UNet on an ROI crop with automatic CUDA OOM fallback to CPU."""
        with gpu_execution_lock("unet_roi_segmentation"):
            try:
                _, unet_roi_mask = self.unet_pipeline.segment_array(
                    roi_rgb, refinement=True, refinement_intensity=0.6
                )
                return unet_roi_mask
            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                logger.warning(f"CUDA error in U-Net ROI segmentation ({err}); falling back to CPU.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.unet_pipeline.device = torch.device("cpu")
                self.unet_pipeline.model = self.unet_pipeline.model.to(self.unet_pipeline.device)
                _, unet_roi_mask = self.unet_pipeline.segment_array(
                    roi_rgb, refinement=True, refinement_intensity=0.6
                )
                return unet_roi_mask

    @staticmethod
    def compute_binary_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        bin_a = mask_a >= 0.5
        bin_b = mask_b >= 0.5
        intersection = int(np.logical_and(bin_a, bin_b).sum())
        union = int(np.logical_or(bin_a, bin_b).sum())
        if union == 0:
            return 0.0
        return float(intersection / union)

    @staticmethod
    def evaluate_mask_validity(mask: np.ndarray) -> MaskValidityReport:
        bin_mask = (mask >= 0.5).astype(np.uint8)
        h, w = bin_mask.shape[:2]
        total_px = float(max(1, h * w))
        fg_px = int(bin_mask.sum())
        coverage_ratio = float(fg_px / total_px)

        # Measure border leakage along the 1-pixel perimeter of the ROI
        top_bottom = int(bin_mask[0, :].sum() + bin_mask[-1, :].sum())
        left_right = int(bin_mask[1:-1, 0].sum() + bin_mask[1:-1, -1].sum()) if h > 2 else 0
        perimeter_px = max(1, 2 * w + 2 * max(0, h - 2))
        border_leakage_ratio = float((top_bottom + left_right) / perimeter_px)

        # Connected component solidity
        if fg_px > 0:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
            if num_labels > 1:
                largest_cc = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
                largest_component_ratio = float(largest_cc / fg_px)
            else:
                largest_component_ratio = 1.0
        else:
            largest_component_ratio = 0.0

        is_valid = (
            0.02 <= coverage_ratio <= 0.97
            and border_leakage_ratio <= 0.78
            and largest_component_ratio >= 0.25
        )
        return MaskValidityReport(
            coverage_ratio=round(coverage_ratio, 4),
            border_leakage_ratio=round(border_leakage_ratio, 4),
            largest_component_ratio=round(largest_component_ratio, 4),
            is_valid=is_valid,
        )

    @classmethod
    def _score_roi_mask_quality(cls, roi_rgb: np.ndarray, mask_soft: np.ndarray) -> float:
        """
        Score an ROI mask using boundary gradient alignment, foreground solidity, and
        border-leakage penalty so border-truncated objects keep cleaner masks.
        """
        val = cls.evaluate_mask_validity(mask_soft)
        if not val.is_valid:
            return -1.0

        bin_m = (mask_soft >= 0.5).astype(np.uint8)
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        boundary = cv2.dilate(bin_m, kernel, iterations=1) - cv2.erode(bin_m, kernel, iterations=1)
        b_px = boundary > 0
        boundary_grad = float(grad[b_px].mean()) if np.any(b_px) else 0.0

        fg_area = int(bin_m.sum())
        solidity = 1.0
        if fg_area > 0:
            contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_c = max(contours, key=cv2.contourArea)
                hull_area = float(cv2.contourArea(cv2.convexHull(largest_c)))
                if hull_area > 0:
                    solidity = float(np.clip(cv2.contourArea(largest_c) / hull_area, 0.0, 1.0))

        return float(0.55 * min(boundary_grad / 0.5, 1.0) + 0.25 * solidity - 0.85 * val.border_leakage_ratio)

    def compute_padded_roi(
        self, bbox_xyxy: Tuple[float, float, float, float], frame_w: int, frame_h: int
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * self.roi_padding_ratio
        pad_y = bh * self.roi_padding_ratio

        rx1 = max(0, int(np.floor(x1 - pad_x)))
        ry1 = max(0, int(np.floor(y1 - pad_y)))
        rx2 = min(frame_w, int(np.ceil(x2 + pad_x)))
        ry2 = min(frame_h, int(np.ceil(y2 + pad_y)))

        if rx2 <= rx1:
            rx2 = min(frame_w, rx1 + 1)
        if ry2 <= ry1:
            ry2 = min(frame_h, ry1 + 1)
        return rx1, ry1, rx2, ry2

    @staticmethod
    def build_bbox_support_envelope(
        bbox_xyxy: Tuple[float, float, float, float],
        rx1: int,
        ry1: int,
        roi_w: int,
        roi_h: int,
        margin_px: int = 4,
    ) -> np.ndarray:
        """
        Constrain ROI segmentation to the detected object box plus a narrow soft transition
        margin so neighboring products captured inside the 12% ROI border cannot bleed in.
        """
        support = np.zeros((roi_h, roi_w), dtype=np.float32)
        bx1 = max(0, int(np.floor(bbox_xyxy[0])) - rx1)
        by1 = max(0, int(np.floor(bbox_xyxy[1])) - ry1)
        bx2 = min(roi_w, int(np.ceil(bbox_xyxy[2])) - rx1)
        by2 = min(roi_h, int(np.ceil(bbox_xyxy[3])) - ry1)
        if bx2 <= bx1 or by2 <= by1:
            return np.ones((roi_h, roi_w), dtype=np.float32)
        support[by1:by2, bx1:bx2] = 1.0
        if margin_px > 0:
            k = 2 * margin_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            dilated = cv2.dilate(support, kernel, iterations=1)
            support = cv2.GaussianBlur(dilated, (k, k), sigmaX=max(1.0, margin_px * 0.6))
            support[by1:by2, bx1:bx2] = 1.0
        return np.clip(support, 0.0, 1.0)

    @staticmethod
    def build_bbox_fallback_mask(
        bbox_xyxy: Tuple[float, float, float, float],
        frame_h: int,
        frame_w: int,
    ) -> np.ndarray:
        """
        Build a clipped, bounding-box-only binary fallback mask of shape `(frame_h, frame_w)`.
        Background pixels outside the clipped detection box remain strictly 0.
        Used ONLY when a genuine instance segmentation mask is unavailable, and always
        paired with `has_instance_mask=False` so downstream logic never treats it as a real mask.
        """
        h = max(1, int(frame_h))
        w = max(1, int(frame_w))
        mask = np.zeros((h, w), dtype=np.uint8)
        x1 = max(0, min(w, int(np.floor(float(bbox_xyxy[0])))))
        y1 = max(0, min(h, int(np.floor(float(bbox_xyxy[1])))))
        x2 = max(0, min(w, int(np.ceil(float(bbox_xyxy[2])))))
        y2 = max(0, min(h, int(np.ceil(float(bbox_xyxy[3])))))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
        return mask

    def extract_and_segment_observation(
        self,
        frame_bgr: np.ndarray,
        detection: DetectionInstance,
        job_id: int,
        observation_id: int,
        output_base_dir: Optional[Path] = None,
        precomputed_sam2_roi_mask: Optional[np.ndarray] = None,
        sam2_precomputed: bool = False,
    ) -> HybridSegmentationOutput:
        """
        Execute the 9-step hybrid segmentation and RGBA extraction workflow for a selected observation.
        Skips redundant ResNet34-UNet execution when valid YOLO11-seg and SAM 2.1-b masks already
        satisfy `agreement_iou_threshold` (>= 0.55) and validity checks.
        """
        base_dir = output_base_dir or settings.storage_dir
        frames_dir = base_dir / "frames"
        crops_dir = base_dir / "crops"
        masks_dir = base_dir / "masks"
        rgba_dir = base_dir / "cutouts_rgba"
        for d in (frames_dir, crops_dir, masks_dir, rgba_dir):
            d.mkdir(parents=True, exist_ok=True)

        frame_h, frame_w = frame_bgr.shape[:2]
        rx1, ry1, rx2, ry2 = self.compute_padded_roi(detection.bbox_xyxy, frame_w, frame_h)
        roi_w, roi_h = rx2 - rx1, ry2 - ry1

        # 1 & 2. Extract and save source frame and unaltered original ROI crop
        prefix = f"job{job_id}_obs{observation_id}_t{detection.track_id or 0}_f{detection.frame_index}"
        source_frame_path = frames_dir / f"{prefix}_frame.jpg"
        original_crop_path = crops_dir / f"{prefix}_crop.png"
        segmentation_mask_path = masks_dir / f"{prefix}_mask.png"
        rgba_asset_path = rgba_dir / f"{prefix}_rgba.png"

        cv2.imwrite(str(source_frame_path), frame_bgr)
        roi_bgr = frame_bgr[ry1:ry2, rx1:rx2].copy()
        cv2.imwrite(str(original_crop_path), roi_bgr)
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

        # 3. Slice YOLO instance mask on the ROI and build tight detection-box support envelope
        bbox_support = self.build_bbox_support_envelope(
            detection.bbox_xyxy, rx1=rx1, ry1=ry1, roi_w=roi_w, roi_h=roi_h, margin_px=4
        )
        has_real_yolo_mask = bool(getattr(detection, "has_instance_mask", True))
        if (
            detection.instance_mask is not None
            and detection.instance_mask.shape[:2] == (frame_h, frame_w)
        ):
            yolo_roi_mask = detection.instance_mask[ry1:ry2, rx1:rx2].astype(np.float32)
        else:
            has_real_yolo_mask = False
            yolo_roi_mask = np.ones((roi_h, roi_w), dtype=np.float32) * bbox_support

        yolo_val = self.evaluate_mask_validity(yolo_roi_mask)

        # 4. Evaluate SAM 2.1-b mask first (reusing precomputed batched mask when provided)
        if sam2_precomputed:
            sam2_roi_mask = precomputed_sam2_roi_mask
        else:
            sam2_roi_mask = self._segment_with_sam2_roi(
                frame_bgr=frame_bgr,
                detection=detection,
                rx1=rx1,
                ry1=ry1,
                rx2=rx2,
                ry2=ry2,
                bbox_support=bbox_support,
            )
        sam2_val = self.evaluate_mask_validity(sam2_roi_mask) if sam2_roi_mask is not None else None

        # Fast path: when both real YOLO11-seg and SAM 2.1-b masks are valid and their cross-model
        # agreement already satisfies `agreement_iou_threshold`, skip redundant ResNet34-UNet inference.
        unet_roi_mask: Optional[np.ndarray] = None
        unet_val: Optional[MaskValidityReport] = None
        if (
            has_real_yolo_mask
            and yolo_val.is_valid
            and sam2_roi_mask is not None
            and sam2_val is not None
            and sam2_val.is_valid
        ):
            sam2_ref_iou = self.compute_binary_iou(sam2_roi_mask, yolo_roi_mask)
            if sam2_ref_iou >= self.agreement_iou_threshold:
                agreement_iou = round(sam2_ref_iou, 4)
                sam2_accepted = True
            else:
                unet_roi_mask = self._run_unet_on_roi(roi_rgb)
                unet_val = self.evaluate_mask_validity(unet_roi_mask)
                agreement_iou = round(self.compute_binary_iou(yolo_roi_mask, unet_roi_mask), 4)
                sam2_accepted = sam2_ref_iou >= 0.45
        else:
            unet_roi_mask = self._run_unet_on_roi(roi_rgb)
            unet_val = self.evaluate_mask_validity(unet_roi_mask)
            agreement_iou = round(self.compute_binary_iou(yolo_roi_mask, unet_roi_mask), 4)
            sam2_ref_iou = (
                self.compute_binary_iou(
                    sam2_roi_mask,
                    yolo_roi_mask if has_real_yolo_mask else unet_roi_mask,
                )
                if sam2_roi_mask is not None
                else 0.0
            )
            sam2_accepted = (
                sam2_roi_mask is not None
                and sam2_val is not None
                and sam2_val.is_valid
                and (
                    (has_real_yolo_mask and sam2_ref_iou >= 0.45)
                    or (not has_real_yolo_mask and (not unet_val.is_valid or sam2_ref_iou >= 0.35))
                )
            )

        # 7. Apply Explicitly Documented Mask Selection & Review Routing Rule
        needs_review = False
        review_reason: Optional[str] = None

        # V3 Arbitration: compare explicit boundary alignment + solidity - border leakage
        # between valid SAM 2.1-b and valid YOLO11-seg masks so border-truncated objects
        # keep whichever mask has genuinely cleaner edges and lower border bleed.
        yolo_beats_sam2 = False
        if (
            settings.enable_v3_reconciliation
            and sam2_accepted
            and sam2_roi_mask is not None
            and has_real_yolo_mask
            and yolo_val.is_valid
        ):
            sam2_q = self._score_roi_mask_quality(roi_rgb, sam2_roi_mask)
            yolo_q = self._score_roi_mask_quality(roi_rgb, yolo_roi_mask)
            if (sam2_val.border_leakage_ratio >= 0.22 and yolo_q > sam2_q + 0.08) or (
                yolo_q > sam2_q + 0.20
            ):
                yolo_beats_sam2 = True
                logger.info(
                    f"V3 segmentation arbitration selected YOLO11-seg over SAM 2.1-b "
                    f"(yolo_q={yolo_q:.3f}, sam2_q={sam2_q:.3f}, sam2_leak={sam2_val.border_leakage_ratio:.3f}, iou={sam2_ref_iou:.3f})."
                )

        if yolo_beats_sam2:
            final_soft_mask = self.unet_pipeline.clean_mask(
                yolo_roi_mask * bbox_support, image_guide=roi_rgb, refinement_intensity=0.55
            )
            segmentation_model_used = "yolo11_seg_guided"
            selected_val = self.evaluate_mask_validity(final_soft_mask)
        elif sam2_accepted and sam2_roi_mask is not None:
            final_soft_mask = sam2_roi_mask
            agreement_iou = round(max(agreement_iou, sam2_ref_iou), 4)
            segmentation_model_used = "sam2.1_b_refined"
            selected_val = sam2_val
            if agreement_iou < self.agreement_iou_threshold:
                needs_review = True
                review_reason = (
                    f"SAM 2.1-b refined cutout had moderate mask agreement "
                    f"(IoU={agreement_iou:.3f} < {self.agreement_iou_threshold:.2f})."
                )
        elif (
            agreement_iou >= self.agreement_iou_threshold
            and yolo_val.is_valid
            and unet_val.is_valid
        ):
            # High agreement: constrain within tight detection box + YOLO support
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            dilated_support = cv2.dilate(
                (yolo_roi_mask >= 0.5).astype(np.uint8), kernel, iterations=1
            ).astype(np.float32)
            if has_real_yolo_mask:
                # Preserve transparent/bright subparts detected by YOLO-seg while refining edges
                fused_fg = np.maximum(unet_roi_mask, 0.78 * yolo_roi_mask)
                supported_mask = fused_fg * dilated_support * bbox_support
            else:
                supported_mask = unet_roi_mask * dilated_support * bbox_support
            final_soft_mask = self.unet_pipeline.clean_mask(
                supported_mask, image_guide=roi_rgb, refinement_intensity=0.65
            )
            segmentation_model_used = "hybrid_guided_unet"
            selected_val = self.evaluate_mask_validity(final_soft_mask)
        elif (
            has_real_yolo_mask
            and yolo_val.is_valid
            and (not unet_val.is_valid or agreement_iou < self.agreement_iou_threshold)
        ):
            # Disagreement or U-Net background bleed: do NOT average masks; flag for review
            needs_review = True
            reasons = []
            if agreement_iou < self.agreement_iou_threshold:
                reasons.append(
                    f"Low mask agreement IoU ({agreement_iou:.3f} < {self.agreement_iou_threshold:.2f})"
                )
            if not unet_val.is_valid:
                reasons.append(
                    f"ResNet34-UNet ROI mask validity check failed "
                    f"(coverage={unet_val.coverage_ratio:.2f}, border_leak={unet_val.border_leakage_ratio:.2f})"
                )
            review_reason = "; ".join(reasons)
            final_soft_mask = self.unet_pipeline.clean_mask(
                yolo_roi_mask * bbox_support, image_guide=roi_rgb, refinement_intensity=0.55
            )
            segmentation_model_used = "yolov8_seg_guided"
            selected_val = yolo_val
        elif unet_val.is_valid:
            needs_review = True
            if not has_real_yolo_mask:
                review_reason = (
                    f"Real instance mask unavailable (bbox fallback); "
                    f"using ResNet34-UNet mask (bbox agreement IoU={agreement_iou:.3f})"
                )
            else:
                review_reason = (
                    f"YOLO instance mask invalid (coverage={yolo_val.coverage_ratio:.2f}); "
                    f"using ResNet34-UNet mask (agreement IoU={agreement_iou:.3f})"
                )
            final_soft_mask = unet_roi_mask * bbox_support
            segmentation_model_used = "resnet34_unet"
            selected_val = unet_val
        else:
            needs_review = True
            if not has_real_yolo_mask:
                review_reason = (
                    f"Real instance mask unavailable and neural refinement failed validity checks "
                    f"(agreement IoU={agreement_iou:.3f}, unet_cov={unet_val.coverage_ratio:.2f}); "
                    f"using clipped bounding-box fallback"
                )
                final_soft_mask = np.clip(yolo_roi_mask * bbox_support, 0.0, 1.0)
                segmentation_model_used = "fallback_bbox_estimated"
            else:
                review_reason = (
                    f"Both segmentation masks failed validity checks "
                    f"(agreement IoU={agreement_iou:.3f}, yolo_cov={yolo_val.coverage_ratio:.2f}, "
                    f"unet_cov={unet_val.coverage_ratio:.2f})"
                )
                final_soft_mask = np.clip(yolo_roi_mask, 0.0, 1.0)
                segmentation_model_used = "fallback_yolo_raw"
            selected_val = yolo_val

        mask_source = (
            "estimated_bbox_fallback"
            if segmentation_model_used == "fallback_bbox_estimated"
            else (
                "estimated_bbox_prior_neural_refined"
                if not has_real_yolo_mask
                else "real_instance_mask"
            )
        )

        selected_val = self.evaluate_mask_validity(final_soft_mask)

        # 8. Generate and save segmentation mask and 4-channel RGBA PNG cutout
        mask_uint8 = np.clip(np.round(final_soft_mask * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(segmentation_mask_path), mask_uint8)

        rgba_cutout = self.unet_pipeline.create_rgba_cutout(roi_rgb, final_soft_mask)
        Image.fromarray(rgba_cutout, mode="RGBA").save(str(rgba_asset_path))

        rgba_bytes = rgba_asset_path.read_bytes()
        rgba_sha256 = hashlib.sha256(rgba_bytes).hexdigest()

        return HybridSegmentationOutput(
            roi_bbox_xyxy=(rx1, ry1, rx2, ry2),
            width=roi_w,
            height=roi_h,
            agreement_iou=agreement_iou,
            selected_mask_coverage=selected_val.coverage_ratio,
            mask_is_valid=selected_val.is_valid,
            segmentation_model_used=segmentation_model_used,
            needs_review=needs_review,
            review_reason=review_reason,
            source_frame_path=str(source_frame_path),
            original_crop_path=str(original_crop_path),
            segmentation_mask_path=str(segmentation_mask_path),
            rgba_asset_path=str(rgba_asset_path),
            rgba_sha256=rgba_sha256,
            rgba_file_size_bytes=len(rgba_bytes),
            border_leakage_ratio=selected_val.border_leakage_ratio,
            largest_component_ratio=selected_val.largest_component_ratio,
            mask_source=mask_source,
        )

    def retry_roi_segmentation(
        self,
        crop_rgb: np.ndarray,
        target_size: int = 384,
        prior_mask_path: Optional[Path] = None,
    ) -> dict:
        """
        Re-run ResNet34-UNet at a higher input resolution on an existing ROI crop,
        optionally cross-checking against the prior saved segmentation mask.
        Includes CPU fallback on CUDA runtime/OOM errors and guards against replacing
        prior evidence with an empty/degenerate mask.
        """
        with gpu_execution_lock("unet_retry_roi_segmentation"):
            try:
                _, unet_mask = self.unet_pipeline.segment_array(
                    crop_rgb,
                    custom_size=target_size,
                    refinement=True,
                    refinement_intensity=0.70,
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                logger.warning(f"CUDA error in U-Net retry ({err}); falling back to CPU.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.unet_pipeline.device = torch.device("cpu")
                self.unet_pipeline.model = self.unet_pipeline.model.to(self.unet_pipeline.device)
                _, unet_mask = self.unet_pipeline.segment_array(
                    crop_rgb,
                    custom_size=target_size,
                    refinement=True,
                    refinement_intensity=0.70,
                )

        recomputed_iou: Optional[float] = None
        prior_mask_arr: Optional[np.ndarray] = None
        if prior_mask_path is not None and prior_mask_path.exists():
            raw_prior = cv2.imread(str(prior_mask_path), cv2.IMREAD_GRAYSCALE)
            if raw_prior is not None and raw_prior.size > 0:
                if raw_prior.shape[:2] != unet_mask.shape[:2]:
                    raw_prior = cv2.resize(
                        raw_prior,
                        (unet_mask.shape[1], unet_mask.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                prior_mask_arr = (raw_prior.astype(np.float32) / 255.0)
                recomputed_iou = round(self.compute_binary_iou(prior_mask_arr, unet_mask), 4)

        val_report = self.evaluate_mask_validity(unet_mask)
        usable_retry = bool(val_report.is_valid and val_report.coverage_ratio >= 0.03)

        return {
            "unet_mask": unet_mask,
            "val_report": val_report,
            "recomputed_iou": recomputed_iou,
            "usable_retry": usable_retry,
            "target_size": target_size,
        }
