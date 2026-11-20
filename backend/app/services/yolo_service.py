"""
Real Pretrained YOLO Instance Segmentation & ByteTrack Multi-Object Tracking Service.

Documented Limitations of Pretrained COCO-80 YOLO Models & ByteTrack:
1. Closed 80-Class COCO Taxonomy:
   Pretrained YOLOv8-seg models (`yolov8n-seg.pt` / `yolov8s-seg.pt`) are trained on the
   80-category MS COCO dataset. They do NOT cover the full open-world retail taxonomy.
   Many retail products (e.g., cosmetics cartons, pouches, blister packs, hardware tools,
   apparel, canned goods) are not explicit COCO classes and may either map to a geometric
   proxy class (such as `bottle`, `cup`, `book`, `vase`, `suitcase`, `bowl`) or fail to
   trigger above high confidence thresholds.
2. Super-Category Labels vs. Product Identity:
   COCO class names represent coarse visual categories (e.g., `bottle`, `backpack`, `clock`),
   never brand, SKU, flavor, or variant identity. Downstream visual embeddings and OCR
   are required to establish actual product identity.
3. Non-Product Living/Background Classes in COCO:
   COCO includes non-product classes (`person`, `car`, `bus`, `traffic light`, `fire hydrant`,
   animals). Therefore, VisionExtract explicitly separates COCO categories into retail
   product candidates vs. non-product context classes (`NON_PRODUCT_COCO_CLASSES`) rather
   than silently assuming every detected object is a catalog product.
4. Prototype Mask Resolution (Stride 4):
   YOLOv8 instance segmentation generates masks from 160x160 prototype feature maps,
   which can produce stepped/coarse boundaries on high-resolution packaging edges.
   Therefore, YOLO masks are supplemented with ROI-cropped ResNet34-UNet + Guided Filter
   refinement for final 4-channel RGBA cutouts.
5. ByteTrack Multi-Object Tracking Scope & Limitations:
   ByteTrack associates high- and low-confidence bounding boxes across consecutive frames
   using Kalman-filter motion prediction and IoU matching within a finite `track_buffer`.
   ByteTrack alone does NOT guarantee identity recovery after long occlusions exceeding
   `track_buffer`, scene cuts, rapid camera pans, or reentry from a different frame edge.
"""

from dataclasses import dataclass, field
import enum
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import torch

from backend.app.config import settings
from backend.app.services.video_service import SampledFrame
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# COCO classes that represent living beings, large vehicles, or street infrastructure
# rather than typical catalogable retail products
NON_PRODUCT_COCO_CLASSES: Set[str] = {
    "person",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}

PRETRAINED_DETECTOR_LIMITATIONS: Dict[str, Any] = {
    "taxonomy": "MS COCO 80-class closed vocabulary",
    "open_world_coverage": (
        "Not all retail products belong to a COCO category; unfamiliar packaging "
        "may map to geometric proxies (bottle, cup, book, suitcase) or go undetected."
    ),
    "mask_granularity": (
        "Prototype masks are generated at 1/4 network stride and upscaled; "
        "fine edges require secondary guided refinement."
    ),
    "identity_scope": (
        "Detector outputs class-level bounding boxes and instance masks only; "
        "brand, SKU, and variant identity require OCR and visual embedding association."
    ),
    "tracking_scope": (
        "ByteTrack maintains continuous motion tracks and handles short occlusions within "
        "its Kalman track buffer, but does not guarantee re-identification after long "
        "occlusions, camera cuts, or out-of-frame re-entry."
    ),
    "non_product_filtering": sorted(list(NON_PRODUCT_COCO_CLASSES)),
}


class TrackLifecycleState(str, enum.Enum):
    ACTIVE = "ACTIVE"
    TEMPORARILY_LOST = "TEMPORARILY_LOST"
    COMPLETED = "COMPLETED"


@dataclass
class DetectionInstance:
    detection_index: int
    class_id: int
    class_name: str
    is_coco_product_candidate: bool
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    bbox_xywh: Tuple[float, float, float, float]
    area_ratio: float
    instance_mask: np.ndarray  # Binary uint8 mask (0 or 1) of shape (H, W)
    polygon_xy: List[List[float]] = field(default_factory=list)
    track_id: Optional[int] = None
    frame_index: int = 0
    timestamp_sec: float = 0.0
    has_instance_mask: bool = True


@dataclass
class YOLOInferenceResult:
    image_path: Optional[str]
    image_shape: Tuple[int, int]  # (height, width)
    model_name: str
    device: str
    inference_time_ms: float
    detections: List[DetectionInstance]
    num_detections: int
    has_detections: bool
    frame_index: int = 0
    timestamp_sec: float = 0.0
    visualization_path: Optional[str] = None
    detector_limitations: Dict[str, Any] = field(
        default_factory=lambda: PRETRAINED_DETECTOR_LIMITATIONS
    )


@dataclass
class TrackHistory:
    track_id: int
    class_id: int
    class_name: str
    is_coco_product_candidate: bool
    first_frame_index: int
    last_frame_index: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    observations: List[DetectionInstance] = field(default_factory=list)
    missed_frames_count: int = 0
    reappearance_count: int = 0
    state: TrackLifecycleState = TrackLifecycleState.ACTIVE

    @property
    def num_observations(self) -> int:
        return len(self.observations)

    @property
    def max_confidence(self) -> float:
        if not self.observations:
            return 0.0
        return max(obs.confidence for obs in self.observations)

    @property
    def mean_confidence(self) -> float:
        if not self.observations:
            return 0.0
        return float(np.mean([obs.confidence for obs in self.observations]))


@dataclass
class VideoTrackingResult:
    model_name: str
    device: str
    frames_processed: int
    total_detections: int
    tracks: Dict[int, TrackHistory]
    frame_results: List[YOLOInferenceResult]
    processing_time_sec: float
    detector_limitations: Dict[str, Any] = field(
        default_factory=lambda: PRETRAINED_DETECTOR_LIMITATIONS
    )


class YOLOSegmentationService:
    """
    Production wrapper around Ultralytics YOLOv8 instance segmentation (`yolov8n-seg.pt`),
    fine-tuned retail detection (`sku110k_yolov8n_best.pt`), configurable hybrid
    detector->segmenter mode, and ByteTrack multi-object tracking.
    Supports GPU inference when CUDA is available with automatic CPU fallback and OOM recovery.
    """

    VALID_DETECTOR_MODES = {
        "coco_seg",
        "retail_detector",
        "retail_seg",
        "hybrid_detector_segmenter",
    }

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        tracker_config: Optional[str] = None,
        detector_mode: Optional[str] = None,
    ):
        self.detector_mode = (detector_mode or settings.detector_mode or "coco_seg").lower()
        if self.detector_mode not in self.VALID_DETECTOR_MODES:
            raise ValueError(
                f"Unsupported detector_mode '{self.detector_mode}'. "
                f"Valid modes: {sorted(self.VALID_DETECTOR_MODES)}"
            )

        if weights_path is not None:
            resolved_weights = Path(weights_path)
        elif self.detector_mode in ("retail_detector", "hybrid_detector_segmenter"):
            if settings.retail_detector_checkpoint.exists():
                resolved_weights = settings.retail_detector_checkpoint
            else:
                logger.warning(
                    f"Retail detector checkpoint missing at {settings.retail_detector_checkpoint}; "
                    f"falling back to {settings.yolo_seg_checkpoint}"
                )
                self.detector_mode = "coco_seg"
                resolved_weights = settings.yolo_seg_checkpoint
        elif self.detector_mode == "retail_seg":
            if settings.retail_seg_checkpoint.exists():
                resolved_weights = settings.retail_seg_checkpoint
            else:
                logger.warning(
                    f"Retail seg checkpoint missing at {settings.retail_seg_checkpoint}; "
                    f"falling back to {settings.yolo_seg_checkpoint}"
                )
                self.detector_mode = "coco_seg"
                resolved_weights = settings.yolo_seg_checkpoint
        else:
            resolved_weights = settings.yolo_seg_checkpoint

        self.weights_path = resolved_weights
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = float(settings.yolo_default_conf if conf_threshold is None else conf_threshold)
        self.iou_threshold = float(settings.yolo_default_iou if iou_threshold is None else iou_threshold)
        default_tracker = (
            settings.yolo_tracker_config
            if Path(settings.yolo_tracker_config).exists()
            else "bytetrack.yaml"
        )
        self.tracker_config = str(tracker_config or default_tracker)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA device requested for YOLO, but CUDA is unavailable. Falling back to CPU.")
            self.device = "cpu"
        else:
            self.device = device

        self.model = YOLO(str(self.weights_path))
        self.class_names: Dict[int, str] = dict(self.model.names)
        self._hybrid_segmenter = None
        self._openvocab_model = None
        self._openvocab_names: List[str] = [
            "electric kettle",
            "power adapter",
            "phone charger",
            "eyewear case",
        ]
        logger.info(
            f"Loaded YOLO model ({self.detector_mode}) from {self.weights_path} "
            f"on device={self.device} ({len(self.class_names)} classes)"
        )

    def _apply_hybrid_roi_segmentation(
        self, img_bgr: np.ndarray, detections: List[DetectionInstance]
    ) -> None:
        """
        In `hybrid_detector_segmenter` mode, populate full-frame `(H, W)` segmentation masks
        for bounding boxes emitted by a detection-only model using the existing ResNet34-UNet
        pipeline on each ROI crop.
        """
        if self.detector_mode != "hybrid_detector_segmenter" or not detections:
            return

        if self._hybrid_segmenter is None:
            import sys
            src_dir = str(settings.project_root / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from src.inference import VisionExtractPipeline

            self._hybrid_segmenter = VisionExtractPipeline(
                model_path=str(settings.resnet_unet_checkpoint),
                device=self.device,
                image_size=settings.resnet_unet_default_size,
            )

        h_img, w_img = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            ix1 = max(0, int(np.floor(x1)))
            iy1 = max(0, int(np.floor(y1)))
            ix2 = min(w_img, int(np.ceil(x2)))
            iy2 = min(h_img, int(np.ceil(y2)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            roi_rgb = img_rgb[iy1:iy2, ix1:ix2]
            _, roi_mask = self._hybrid_segmenter.segment_array(roi_rgb, refinement=True)
            full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            full_mask[iy1:iy2, ix1:ix2] = (roi_mask >= 0.5).astype(np.uint8)
            det.instance_mask = full_mask

    def reset_tracker_state(self) -> None:
        """Reset internal ByteTrack predictors so state does not bleed between video jobs."""
        if getattr(self.model, "predictor", None) is not None and hasattr(
            self.model.predictor, "trackers"
        ):
            for tracker in self.model.predictor.trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()

    def _parse_ultralytics_result(
        self,
        res: Any,
        h_orig: int,
        w_orig: int,
        only_product_candidates: bool,
        allowed_class_ids: Optional[Set[int]],
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        fallback_track_counter: Optional[Dict[int, int]] = None,
    ) -> List[DetectionInstance]:
        frame_area = float(max(1, h_orig * w_orig))
        detections: List[DetectionInstance] = []

        if res is None:
            return detections

        boxes = res.boxes
        masks = res.masks
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_np = boxes.xyxy.detach().cpu().numpy()
        cls_np = boxes.cls.detach().cpu().numpy().astype(int)
        conf_np = boxes.conf.detach().cpu().numpy().astype(float)

        track_ids_np: Optional[np.ndarray] = None
        if getattr(boxes, "id", None) is not None:
            track_ids_np = boxes.id.detach().cpu().numpy().astype(int)

        masks_data_np: Optional[np.ndarray] = None
        if masks is not None and masks.data is not None:
            masks_data_np = masks.data.detach().cpu().numpy()

        for raw_idx in range(len(xyxy_np)):
            class_id = int(cls_np[raw_idx])
            class_name = self.class_names.get(class_id, f"class_{class_id}")
            is_product_candidate = class_name not in NON_PRODUCT_COCO_CLASSES

            if allowed_class_ids is not None and class_id not in allowed_class_ids:
                continue
            if only_product_candidates and not is_product_candidate:
                continue

            x1, y1, x2, y2 = [float(v) for v in xyxy_np[raw_idx]]
            x1 = max(0.0, min(float(w_orig), x1))
            y1 = max(0.0, min(float(h_orig), y1))
            x2 = max(0.0, min(float(w_orig), x2))
            y2 = max(0.0, min(float(h_orig), y2))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw < 2.0 or bh < 2.0:
                continue
            area_ratio = (bw * bh) / frame_area

            has_inst_mask = bool(masks_data_np is not None and raw_idx < len(masks_data_np))
            if has_inst_mask:
                raw_mask = masks_data_np[raw_idx]
                if raw_mask.shape[:2] != (h_orig, w_orig):
                    resized_mask = cv2.resize(
                        raw_mask.astype(np.float32),
                        (w_orig, h_orig),
                        interpolation=cv2.INTER_LINEAR,
                    )
                else:
                    resized_mask = raw_mask.astype(np.float32)
                inst_mask = (resized_mask > 0.5).astype(np.uint8)
            else:
                inst_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
                inst_mask[int(y1) : int(y2), int(x1) : int(x2)] = 1

            polygon_coords: List[List[float]] = []
            if masks is not None and masks.xy is not None and raw_idx < len(masks.xy):
                poly = masks.xy[raw_idx]
                if poly is not None and len(poly) > 0:
                    polygon_coords = poly.astype(float).tolist()

            track_id: Optional[int] = None
            if track_ids_np is not None and raw_idx < len(track_ids_np):
                track_id = int(track_ids_np[raw_idx])
            elif fallback_track_counter is not None:
                fallback_track_counter["next_id"] += 1
                track_id = fallback_track_counter["next_id"]

            detections.append(
                DetectionInstance(
                    detection_index=len(detections),
                    class_id=class_id,
                    class_name=class_name,
                    is_coco_product_candidate=is_product_candidate,
                    confidence=float(conf_np[raw_idx]),
                    bbox_xyxy=(x1, y1, x2, y2),
                    bbox_xywh=(x1, y1, bw, bh),
                    area_ratio=float(area_ratio),
                    instance_mask=inst_mask,
                    polygon_xy=polygon_coords,
                    track_id=track_id,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    has_instance_mask=has_inst_mask,
                )
            )
        return detections

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        only_product_candidates: bool = False,
        allowed_class_ids: Optional[Set[int]] = None,
        save_visualization_path: Optional[Union[str, Path]] = None,
        device_override: Optional[str] = None,
    ) -> YOLOInferenceResult:
        """
        Run single-image YOLO instance segmentation.
        Handles 0 detections and CUDA OOM fallback cleanly.
        """
        image_path_str: Optional[str] = None
        if isinstance(image_input, (str, Path)):
            image_path_str = str(image_input)
            if not os.path.exists(image_path_str):
                raise FileNotFoundError(f"Input image not found: {image_path_str}")
            img_bgr = cv2.imread(image_path_str)
            if img_bgr is None:
                raise ValueError(f"Could not decode image file: {image_path_str}")
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] not in (3, 4):
                raise ValueError(f"Expected 3- or 4-channel image array, got shape {image_input.shape}")
            img_bgr = image_input[:, :, :3].copy()
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        h_orig, w_orig = img_bgr.shape[:2]
        conf = float(conf_threshold if conf_threshold is not None else self.conf_threshold)
        iou = float(iou_threshold if iou_threshold is not None else self.iou_threshold)
        target_device = device_override or self.device
        if target_device.startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"

        start_t = time.perf_counter()
        try:
            results = self.model.predict(
                source=img_bgr,
                conf=conf,
                iou=iou,
                device=target_device,
                verbose=False,
                retina_masks=True,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if target_device != "cpu":
                logger.warning(f"CUDA YOLO inference failed ({err}); clearing cache and retrying on CPU.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                target_device = "cpu"
                results = self.model.predict(
                    source=img_bgr,
                    conf=conf,
                    iou=iou,
                    device="cpu",
                    verbose=False,
                    retina_masks=True,
                )
            else:
                raise

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        res = results[0] if results and len(results) > 0 else None
        detections = self._parse_ultralytics_result(
            res=res,
            h_orig=h_orig,
            w_orig=w_orig,
            only_product_candidates=only_product_candidates,
            allowed_class_ids=allowed_class_ids,
        )
        self._apply_hybrid_roi_segmentation(img_bgr, detections)

        vis_path_str: Optional[str] = None
        if save_visualization_path is not None:
            vis_path_str = str(save_visualization_path)
            os.makedirs(os.path.dirname(vis_path_str) or ".", exist_ok=True)
            vis_img = self.render_verification_image(img_bgr, detections)
            cv2.imwrite(vis_path_str, vis_img)

        return YOLOInferenceResult(
            image_path=image_path_str,
            image_shape=(h_orig, w_orig),
            model_name=self.weights_path.name,
            device=target_device,
            inference_time_ms=round(elapsed_ms, 2),
            detections=detections,
            num_detections=len(detections),
            has_detections=len(detections) > 0,
            visualization_path=vis_path_str,
        )

    def track_video_frames(
        self,
        sampled_frames: Iterable[SampledFrame],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        only_product_candidates: bool = True,
        allowed_class_ids: Optional[Set[int]] = None,
        device_override: Optional[str] = None,
    ) -> VideoTrackingResult:
        """
        Execute real multi-object tracking across a stream of sampled video frames using
        Ultralytics YOLO + ByteTrack (`persist=True`).
        Maintains track lifecycles, observation histories, and temporary occlusion counters.
        """
        self.reset_tracker_state()

        conf = float(conf_threshold if conf_threshold is not None else self.conf_threshold)
        iou = float(iou_threshold if iou_threshold is not None else self.iou_threshold)
        target_device = device_override or self.device
        if target_device.startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"

        tracks: Dict[int, TrackHistory] = {}
        frame_results: List[YOLOInferenceResult] = []
        frames_processed = 0
        total_detections = 0
        fallback_counter = {"next_id": 10000}

        start_total = time.perf_counter()

        for sample in sampled_frames:
            frame_bgr = sample.frame_bgr
            h_orig, w_orig = frame_bgr.shape[:2]
            t0 = time.perf_counter()

            try:
                results = self.model.track(
                    source=frame_bgr,
                    persist=True,
                    tracker=self.tracker_config,
                    conf=conf,
                    iou=iou,
                    device=target_device,
                    verbose=False,
                    retina_masks=True,
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
                if target_device != "cpu":
                    logger.warning(
                        f"CUDA OOM/error during ByteTrack on frame {sample.frame_index} ({err}); "
                        "clearing cache and switching to CPU."
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    target_device = "cpu"
                    results = self.model.track(
                        source=frame_bgr,
                        persist=True,
                        tracker=self.tracker_config,
                        conf=conf,
                        iou=iou,
                        device="cpu",
                        verbose=False,
                        retina_masks=True,
                    )
                else:
                    raise

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res = results[0] if results and len(results) > 0 else None
            detections = self._parse_ultralytics_result(
                res=res,
                h_orig=h_orig,
                w_orig=w_orig,
                only_product_candidates=only_product_candidates,
                allowed_class_ids=allowed_class_ids,
                frame_index=sample.frame_index,
                timestamp_sec=sample.timestamp_sec,
                fallback_track_counter=fallback_counter,
            )

            seen_track_ids_in_frame: Set[int] = set()
            for det in detections:
                tid = det.track_id if det.track_id is not None else -1
                seen_track_ids_in_frame.add(tid)
                if tid not in tracks:
                    tracks[tid] = TrackHistory(
                        track_id=tid,
                        class_id=det.class_id,
                        class_name=det.class_name,
                        is_coco_product_candidate=det.is_coco_product_candidate,
                        first_frame_index=sample.frame_index,
                        last_frame_index=sample.frame_index,
                        first_timestamp_sec=sample.timestamp_sec,
                        last_timestamp_sec=sample.timestamp_sec,
                        observations=[det],
                        state=TrackLifecycleState.ACTIVE,
                    )
                else:
                    th = tracks[tid]
                    if th.state == TrackLifecycleState.TEMPORARILY_LOST:
                        th.reappearance_count += 1
                    th.state = TrackLifecycleState.ACTIVE
                    th.last_frame_index = sample.frame_index
                    th.last_timestamp_sec = sample.timestamp_sec
                    th.observations.append(det)

            # Update lifecycle state for tracks not observed in the current sampled frame
            for tid, th in tracks.items():
                if tid not in seen_track_ids_in_frame and th.state == TrackLifecycleState.ACTIVE:
                    th.missed_frames_count += 1
                    th.state = TrackLifecycleState.TEMPORARILY_LOST
                elif tid not in seen_track_ids_in_frame and th.state == TrackLifecycleState.TEMPORARILY_LOST:
                    th.missed_frames_count += 1

            frame_results.append(
                YOLOInferenceResult(
                    image_path=None,
                    image_shape=(h_orig, w_orig),
                    model_name=self.weights_path.name,
                    device=target_device,
                    inference_time_ms=round(elapsed_ms, 2),
                    detections=detections,
                    num_detections=len(detections),
                    has_detections=len(detections) > 0,
                    frame_index=sample.frame_index,
                    timestamp_sec=sample.timestamp_sec,
                )
            )
            frames_processed += 1
            total_detections += len(detections)

        # Mark all tracks as COMPLETED at end of stream
        for th in tracks.values():
            th.state = TrackLifecycleState.COMPLETED

        total_time = round(time.perf_counter() - start_total, 4)
        return VideoTrackingResult(
            model_name=self.weights_path.name,
            device=target_device,
            frames_processed=frames_processed,
            total_detections=total_detections,
            tracks=tracks,
            frame_results=frame_results,
            processing_time_sec=total_time,
        )

    @staticmethod
    def render_verification_image(
        image_bgr: np.ndarray, detections: List[DetectionInstance]
    ) -> np.ndarray:
        """Render bounding boxes, track IDs, class labels, confidences, and instance masks."""
        canvas = image_bgr.copy()
        overlay = image_bgr.copy()

        palette = [
            (0, 210, 255),
            (255, 90, 145),
            (80, 220, 100),
            (255, 180, 0),
            (180, 105, 255),
            (0, 140, 255),
        ]

        if not detections:
            cv2.rectangle(canvas, (10, 10), (430, 55), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                "YOLO Verification: 0 objects detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )
            return canvas

        for det in detections:
            color_idx = (det.track_id if det.track_id is not None else det.detection_index) % len(
                palette
            )
            color = palette[color_idx]
            mask_bool = det.instance_mask > 0
            overlay[mask_bool] = color

        canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)

        for det in detections:
            color_idx = (det.track_id if det.track_id is not None else det.detection_index) % len(
                palette
            )
            color = palette[color_idx]
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            track_prefix = f"ID:{det.track_id} " if det.track_id is not None else ""
            tag = f"{track_prefix}[{det.class_id}] {det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y1 = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, label_y1), (x1 + tw + 10, label_y1 + th + 8), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 5, label_y1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (10, 10, 10),
                2,
                cv2.LINE_AA,
            )

        return canvas

    @staticmethod
    def _compute_box_iou(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return float(inter / union) if union > 0.0 else 0.0

    def _get_openvocab_model(self):
        """
        Lazily load YOLOE-11s-seg with the offline precomputed prompt-embedding cache
        (`yoloe_targeted_fallback_pe.pt`) so runtime fallback requires zero MobileCLIP
        text encoding or network downloads.
        """
        if self._openvocab_model is not None:
            return self._openvocab_model
        if not settings.enable_openvocab_fallback:
            return None
        weights_p = Path(settings.openvocab_checkpoint)
        pe_p = Path(settings.openvocab_pe_cache)
        if not weights_p.exists() or not pe_p.exists():
            logger.warning(
                f"Open-vocab fallback assets missing (weights={weights_p.exists()}, pe={pe_p.exists()}); skipping."
            )
            return None
        try:
            from ultralytics import YOLOE

            model = YOLOE(str(weights_p))
            pe_payload = torch.load(str(pe_p), map_location="cpu", weights_only=True)
            if isinstance(pe_payload, dict):
                classes = list(pe_payload.get("classes", self._openvocab_names))
                pe = pe_payload["pe"]
            else:
                classes = list(self._openvocab_names)
                pe = pe_payload
            self._openvocab_names = classes
            model.set_classes(classes, pe)
            self._openvocab_model = model
            logger.info(
                f"Loaded offline YOLOE open-vocab fallback from {weights_p} "
                f"(classes={self._openvocab_names})"
            )
        except Exception as err:
            logger.warning(f"Failed to load YOLOE open-vocab model ({err}); continuing without fallback.")
            self._openvocab_model = None
        return self._openvocab_model

    def detect_openvocab_fallback(
        self,
        frame_bgr: np.ndarray,
        existing_detections: List[DetectionInstance],
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        conf_threshold: Optional[float] = None,
        overlap_iou_threshold: float = 0.35,
    ) -> List[DetectionInstance]:
        """
        Selective open-vocabulary fallback probe using YOLOE-11s-seg on classes omitted
        from COCO-80 (e.g., electric kettle, power adapter, phone charger, eyewear case).
        Retains only detections uncovered (IoU < overlap_iou_threshold) by primary detections.
        """
        model = self._get_openvocab_model()
        if model is None:
            return []

        h_orig, w_orig = frame_bgr.shape[:2]
        frame_area = float(max(1, h_orig * w_orig))
        conf = float(conf_threshold if conf_threshold is not None else settings.openvocab_conf_threshold)
        iou = float(settings.yolo_default_iou)
        target_device = self.device
        if target_device.startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"

        try:
            results = model.predict(
                source=frame_bgr,
                conf=conf,
                iou=iou,
                device=target_device,
                verbose=False,
                retina_masks=True,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if target_device != "cpu":
                logger.warning(f"CUDA YOLOE fallback failed ({err}); retrying on CPU.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                target_device = "cpu"
                results = model.predict(
                    source=frame_bgr,
                    conf=conf,
                    iou=iou,
                    device="cpu",
                    verbose=False,
                    retina_masks=True,
                )
            else:
                raise

        res = results[0] if results and len(results) > 0 else None
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy_np = res.boxes.xyxy.cpu().numpy()
        conf_np = res.boxes.conf.cpu().numpy()
        cls_np = res.boxes.cls.cpu().numpy().astype(int)
        masks = res.masks
        masks_data = masks.data.cpu().numpy() if (masks is not None and masks.data is not None) else None

        recovered: List[DetectionInstance] = []
        existing_boxes = [
            d.bbox_xyxy
            for d in existing_detections
            if getattr(d, "is_coco_product_candidate", True)
        ]

        for idx in range(len(xyxy_np)):
            x1, y1, x2, y2 = [float(v) for v in xyxy_np[idx]]
            x1 = max(0.0, min(x1, float(w_orig)))
            y1 = max(0.0, min(y1, float(h_orig)))
            x2 = max(0.0, min(x2, float(w_orig)))
            y2 = max(0.0, min(y2, float(h_orig)))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if min(bw, bh) < 44.0:
                continue
            area_ratio = (bw * bh) / frame_area
            if area_ratio > 0.65:
                continue

            cand_box = (x1, y1, x2, y2)
            if any(self._compute_box_iou(cand_box, eb) >= overlap_iou_threshold for eb in existing_boxes):
                continue
            if any(self._compute_box_iou(cand_box, rb.bbox_xyxy) >= 0.45 for rb in recovered):
                continue

            cls_idx = int(cls_np[idx])
            cls_name = (
                self._openvocab_names[cls_idx]
                if 0 <= cls_idx < len(self._openvocab_names)
                else str(res.names.get(cls_idx, f"openvocab_{cls_idx}")).lower()
            )
            has_inst_mask = masks_data is not None and idx < len(masks_data)
            if has_inst_mask:
                raw_m = masks_data[idx]
                if raw_m.shape != (h_orig, w_orig):
                    raw_m = cv2.resize(raw_m.astype(np.float32), (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
                else:
                    raw_m = raw_m.astype(np.float32)
                inst_mask = (raw_m > 0.5).astype(np.uint8)
            else:
                inst_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
                inst_mask[int(y1) : int(y2), int(x1) : int(x2)] = 1

            polygon_coords: List[List[float]] = []
            if masks is not None and masks.xy is not None and idx < len(masks.xy):
                poly = masks.xy[idx]
                if poly is not None and len(poly) > 0:
                    polygon_coords = poly.astype(float).tolist()

            recovered.append(
                DetectionInstance(
                    detection_index=len(existing_detections) + len(recovered),
                    class_id=9000 + cls_idx,
                    class_name=cls_name,
                    is_coco_product_candidate=True,
                    confidence=float(conf_np[idx]),
                    bbox_xyxy=cand_box,
                    bbox_xywh=(x1, y1, bw, bh),
                    area_ratio=float(area_ratio),
                    instance_mask=inst_mask,
                    polygon_xy=polygon_coords,
                    track_id=None,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    has_instance_mask=has_inst_mask,
                )
            )
        return recovered
