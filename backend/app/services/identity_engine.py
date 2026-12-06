"""
Product Identity, Feature Embedding, Track Re-Association & Deduplication Engine (`identity_engine.py`).

Addresses the core problem of:
1. Grouping observations belonging to the same physical product within and across tracks.
2. Recovering candidate matches across fragmented ByteTrack trajectories.
3. Distinguishing visually similar but distinct products (e.g., two different bottles or vases
   sharing the same COCO class label, or two color/size variants of similar packaging).
4. Preventing irreversible false-positive merges via explicit multi-modal safeguards.
5. Routing ambiguous candidate matches (`ambiguous_review_threshold <= sim < auto_merge_threshold`)
   to human review as persistent `DuplicateCandidate` records rather than blindly merging them.

Note on Thresholds & Calibration:
Matching thresholds in `IdentityMatchingConfig` are configurable engineering decision boundaries.
Similarity scores are multi-modal cosine/histogram/token affinities in `[0.0, 1.0]` and must NOT
be interpreted as calibrated probabilities of identity correctness.
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import torch

from backend.app.config import settings

PROJECT_ROOT = settings.project_root
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.dataset import get_val_transforms
from src.inference import VisionExtractPipeline

logger = logging.getLogger(__name__)

# Categories that YOLO frequently swaps on geometrically similar retail items
COMPATIBLE_CATEGORY_GROUPS: List[Set[str]] = [
    {"bottle", "vase", "cup", "wine glass", "bowl", "packaged_retail_product"},
    {"cup", "bowl", "vase", "packaged_retail_product"},
    {"backpack", "handbag", "suitcase"},
    {"laptop", "tv", "keyboard", "cell phone"},
    {"book", "cell phone", "remote", "mouse", "packaged_retail_product"},
    {"oven", "microwave", "toaster", "refrigerator"},
]


@dataclass
class IdentityMatchingConfig:
    """
    Configurable thresholds and weights for multi-modal product identity matching.
    Note: Thresholds are conservative operational boundaries, not calibrated probabilities.
    """

    w_embedding: float = 0.45
    w_color: float = 0.35
    w_ocr: float = 0.10
    w_spatial_temporal: float = 0.10

    # Conservative threshold required to automatically merge two tracks into one Product
    auto_merge_threshold: float = 0.82
    # Threshold above which two un-merged tracks/products are flagged as DuplicateCandidates for review
    ambiguous_review_threshold: float = 0.62

    # Hard safeguard minimums required before any auto-merge is permitted
    min_embedding_sim_for_auto_merge: float = 0.78
    min_color_sim_for_auto_merge: float = 0.68
    min_ocr_sim_when_both_have_text: float = 0.70


@dataclass
class ObservationIdentityFeatures:
    observation_id: int
    video_job_id: int
    track_id: int
    frame_index: int
    timestamp_sec: float
    bbox_xyxy: Tuple[float, float, float, float]
    coco_class_name: str
    detection_confidence: float
    quality_score: float
    visual_embedding: np.ndarray  # 512-D L2-normalized float32 vector
    color_histogram: np.ndarray  # L2-normalized HSV+LAB foreground color descriptor
    ocr_tokens: List[str] = field(default_factory=list)
    brand_candidate: str = "unknown"
    quantity_candidate: str = "unknown"
    barcode_value: str = "unknown"
    dominant_color: str = "unknown"
    frame_bboxes: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)
    raw_detector_class: str = "unknown"
    raw_detector_confidence: float = 0.0
    rgba_or_crop_path: Optional[str] = None


@dataclass
class TrackIdentityDescriptor:
    track_id: int
    video_job_id: int
    coco_class_name: str
    observation_ids: List[int]
    frame_indices: List[int]
    first_timestamp_sec: float
    last_timestamp_sec: float
    first_bbox_xyxy: Tuple[float, float, float, float]
    last_bbox_xyxy: Tuple[float, float, float, float]
    representative_observation_id: int
    representative_image_path: Optional[str]
    centroid_embedding: np.ndarray
    centroid_color_histogram: np.ndarray
    intra_track_cohesion: float
    ocr_tokens: List[str] = field(default_factory=list)
    brand_candidate: str = "unknown"
    quantity_candidate: str = "unknown"
    barcode_value: str = "unknown"
    dominant_color: str = "unknown"
    frame_bboxes: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)
    raw_detector_class: str = "unknown"
    raw_detector_confidence: float = 0.0


@dataclass
class PairwiseMatchEvaluation:
    track_a_id: int
    track_b_id: int
    embedding_similarity: float
    color_similarity: float
    ocr_similarity: float
    spatial_temporal_score: float
    composite_similarity: float
    decision: str  # "AUTO_MERGED", "AMBIGUOUS_NEEDS_REVIEW", "DISTINCT_SEPARATED"
    veto_reasons: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProductIdentityCluster:
    cluster_index: int
    track_ids: List[int]
    observation_ids: List[int]
    primary_category: str
    representative_observation_id: int
    representative_image_path: Optional[str]
    centroid_embedding: List[float]
    centroid_color_histogram: List[float]
    identity_confidence: float
    needs_identity_review: bool
    review_reasons: List[str]
    evidence: Dict[str, Any]


class ProductIdentityEngine:
    """
    Extracts visual embeddings (via ResNet34 encoder) and foreground color descriptors,
    evaluates multi-modal similarity across tracks and products, enforces anti-merge safeguards,
    groups same-product observations, and flags ambiguous duplicate candidates for review.
    """

    def __init__(
        self,
        unet_pipeline: Optional[VisionExtractPipeline] = None,
        config: Optional[IdentityMatchingConfig] = None,
    ):
        self.unet_pipeline = unet_pipeline or VisionExtractPipeline(
            model_path=str(settings.resnet_unet_checkpoint),
            image_size=settings.resnet_unet_default_size,
        )
        self.config = config or IdentityMatchingConfig()
        self._transforms = get_val_transforms(image_size=self.unet_pipeline.image_size)

    @staticmethod
    def _load_rgb_and_mask(
        image_input: Union[str, Path, np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if isinstance(image_input, (str, Path)):
            p = str(image_input)
            if not os.path.exists(p):
                raise FileNotFoundError(f"Image file not found for feature extraction: {p}")
            raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                raise ValueError(f"Could not read image for feature extraction: {p}")
        elif isinstance(image_input, np.ndarray):
            raw = image_input.copy()
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        if raw.ndim == 3 and raw.shape[2] == 4:
            # If loaded via cv2.imread from disk, channels are BGRA; if numpy RGB-A, handle consistently
            if isinstance(image_input, (str, Path)):
                rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
            else:
                rgb = raw[:, :, :3].copy()
            alpha_mask = (raw[:, :, 3] > 64).astype(np.uint8)
            return rgb, alpha_mask
        elif raw.ndim == 3 and raw.shape[2] == 3:
            if isinstance(image_input, (str, Path)):
                rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            else:
                rgb = raw.copy()
            return rgb, None
        else:
            raise ValueError(f"Unexpected image shape {raw.shape}")

    def extract_visual_embedding(
        self, image_input: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        """
        Extract 512-D L2-normalized visual feature embedding using the ResNet34 encoder
        from `ResNetUNet` (`src/model.py`).
        Uses foreground-masked spatial pooling (combining foreground average + max activation)
        and channel mean-centering to remove positive-orthant ReLU bias and background clutter.
        """
        rgb, alpha_mask = self._load_rgb_and_mask(image_input)
        work_rgb = rgb.copy()
        has_fg_mask = bool(alpha_mask is not None and int(np.sum(alpha_mask > 0)) >= 16)
        if has_fg_mask and alpha_mask is not None:
            bg_mask = alpha_mask == 0
            work_rgb[bg_mask] = np.array([124, 116, 104], dtype=np.uint8)

        augmented = self._transforms(image=work_rgb)
        tensor = augmented["image"].unsqueeze(0).to(self.unet_pipeline.device)

        with torch.inference_mode():
            if hasattr(self.unet_pipeline.model, "encode"):
                _, _, _, _, x_4 = self.unet_pipeline.model.encode(tensor)
                fh, fw = int(x_4.shape[2]), int(x_4.shape[3])
                if has_fg_mask and alpha_mask is not None:
                    mask_small = cv2.resize(
                        alpha_mask.astype(np.float32),
                        (fw, fh),
                        interpolation=cv2.INTER_AREA,
                    )
                    mask_t = (
                        torch.from_numpy(mask_small)
                        .to(x_4.device, dtype=x_4.dtype)
                        .unsqueeze(0)
                        .unsqueeze(0)
                    )
                    mask_sum = torch.clamp(mask_t.sum(dim=(2, 3)), min=1e-5)
                    avg_pool = (x_4 * mask_t).sum(dim=(2, 3)) / mask_sum
                    masked_for_max = x_4 * (0.25 + 0.75 * (mask_t > 0.15).to(x_4.dtype))
                    max_pool = torch.amax(masked_for_max, dim=(2, 3))
                else:
                    avg_pool = torch.mean(x_4, dim=(2, 3))
                    max_pool = torch.amax(x_4, dim=(2, 3))

                pooled = 0.65 * avg_pool + 0.35 * max_pool
                # Channel mean-centering removes constant non-negative ReLU floor across unrelated objects
                centered = pooled - torch.mean(pooled, dim=1, keepdim=True)
                emb_tensor = torch.nn.functional.normalize(centered, p=2, dim=1)
            else:
                emb_tensor = self.unet_pipeline.model.extract_embedding(tensor)
            emb_np = emb_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

        norm = float(np.linalg.norm(emb_np))
        if norm > 1e-8:
            emb_np = emb_np / norm
        return emb_np

    def extract_color_histogram(
        self, image_input: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        """
        Compute a 144-D L2-normalized foreground color descriptor combining:
        - 3D HSV histogram (8 Hue x 4 Saturation x 4 Value = 128 bins)
        - 2D CIELAB a*b* chromaticity histogram (4 x 4 = 16 bins)
        Computed strictly on foreground pixels when an alpha mask is present.
        """
        rgb, alpha_mask = self._load_rgb_and_mask(image_input)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

        cv_mask = None
        if alpha_mask is not None and int(np.sum(alpha_mask > 0)) >= 16:
            cv_mask = (alpha_mask * 255).astype(np.uint8)

        hist_hsv = cv2.calcHist(
            [hsv], [0, 1, 2], cv_mask, [8, 4, 4], [0, 180, 0, 256, 0, 256]
        ).flatten()
        hist_ab = cv2.calcHist(
            [lab], [1, 2], cv_mask, [4, 4], [0, 256, 0, 256]
        ).flatten()

        # Normalize each component to sum=1 before concatenation, then L2-normalize
        s_hsv = float(hist_hsv.sum())
        if s_hsv > 0:
            hist_hsv = hist_hsv / s_hsv
        s_ab = float(hist_ab.sum())
        if s_ab > 0:
            hist_ab = hist_ab / s_ab

        combined = np.concatenate([hist_hsv, hist_ab]).astype(np.float32)
        norm = float(np.linalg.norm(combined))
        if norm > 1e-8:
            combined = combined / norm
        return combined

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        if vec_a is None or vec_b is None or vec_a.size == 0 or vec_b.size == 0:
            return 0.0
        na = float(np.linalg.norm(vec_a))
        nb = float(np.linalg.norm(vec_b))
        if na <= 1e-8 or nb <= 1e-8:
            return 0.0
        cos = float(np.dot(vec_a, vec_b) / (na * nb))
        return float(np.clip(cos, 0.0, 1.0))

    @staticmethod
    def histogram_similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
        """
        Compute color similarity combining cosine affinity and histogram intersection.
        Sensitive to distinct color variants of identically shaped containers.
        """
        if hist_a is None or hist_b is None or hist_a.size == 0 or hist_b.size == 0:
            return 0.0
        cos_sim = ProductIdentityEngine.cosine_similarity(hist_a, hist_b)
        # L1-normalize for histogram intersection
        l1_a = hist_a / max(1e-8, float(np.sum(np.abs(hist_a))))
        l1_b = hist_b / max(1e-8, float(np.sum(np.abs(hist_b))))
        intersection = float(np.sum(np.minimum(l1_a, l1_b)))
        return float(np.clip(0.50 * cos_sim + 0.50 * intersection, 0.0, 1.0))

    @staticmethod
    def compute_ocr_similarity(tokens_a: List[str], tokens_b: List[str]) -> Tuple[float, bool]:
        """
        Compute OCR text similarity when both tracks have extracted text tokens.
        Returns (similarity_score_in_0_1, both_have_text_flag).
        """
        clean_a = [t.strip().lower() for t in tokens_a if len(t.strip()) >= 2]
        clean_b = [t.strip().lower() for t in tokens_b if len(t.strip()) >= 2]
        if not clean_a or not clean_b:
            return 0.5, False

        str_a = " ".join(sorted(set(clean_a)))
        str_b = " ".join(sorted(set(clean_b)))
        seq_ratio = SequenceMatcher(None, str_a, str_b).ratio()

        set_a = set(clean_a)
        set_b = set(clean_b)
        jaccard = len(set_a & set_b) / float(max(1, len(set_a | set_b)))
        sim = float(np.clip(0.60 * seq_ratio + 0.40 * jaccard, 0.0, 1.0))
        return round(sim, 4), True

    @staticmethod
    def are_categories_compatible(cat_a: str, cat_b: str) -> Tuple[bool, bool]:
        """
        Returns (is_exact_match, is_compatible_proxy_group).
        """
        a = (cat_a or "unknown").lower().strip()
        b = (cat_b or "unknown").lower().strip()
        if a == b:
            return True, True
        if a == "unknown" or b == "unknown":
            return False, True
        ambiguous_proxy_set = {"unidentified_product", "cell phone", "remote", "mouse", "book"}
        if a == "unidentified_product" or b == "unidentified_product":
            other = b if a == "unidentified_product" else a
            return (False, other in ambiguous_proxy_set)
        for group in COMPATIBLE_CATEGORY_GROUPS:
            if a in group and b in group:
                return False, True
        return False, False

    @staticmethod
    def compute_spatial_temporal_continuity(
        desc_a: TrackIdentityDescriptor,
        desc_b: TrackIdentityDescriptor,
        frame_diag_px: float = 1000.0,
    ) -> Tuple[float, bool, float, float]:
        """
        Evaluate whether two tracks could be fragments of the same trajectory vs.
        simultaneously visible objects in the same frame.
        Returns (continuity_score, has_simultaneous_frame_overlap, spatial_jump_ratio, time_gap_sec).
        """
        if desc_a.video_job_id != desc_b.video_job_id:
            return 0.5, False, 0.0, 0.0

        frames_a = set(desc_a.frame_indices)
        frames_b = set(desc_b.frame_indices)
        common_frames = frames_a & frames_b
        simultaneous_overlap = len(common_frames) > 0

        # Order chronologically
        first, second = (
            (desc_a, desc_b)
            if desc_a.last_timestamp_sec <= desc_b.first_timestamp_sec
            else (desc_b, desc_a)
        )
        time_gap = max(0.0, second.first_timestamp_sec - first.last_timestamp_sec)

        # Center distance between last bbox of first track and first bbox of second track
        cx1 = 0.5 * (first.last_bbox_xyxy[0] + first.last_bbox_xyxy[2])
        cy1 = 0.5 * (first.last_bbox_xyxy[1] + first.last_bbox_xyxy[3])
        cx2 = 0.5 * (second.first_bbox_xyxy[0] + second.first_bbox_xyxy[2])
        cy2 = 0.5 * (second.first_bbox_xyxy[1] + second.first_bbox_xyxy[3])
        dist = float(np.hypot(cx2 - cx1, cy2 - cy1))
        spatial_jump_ratio = float(dist / max(100.0, frame_diag_px))

        if simultaneous_overlap:
            # Distinguish two physically separate objects in the same frame (low IoU)
            # from duplicate overlapping detector boxes on the exact same object (IoU >= 0.50).
            if desc_a.frame_bboxes and desc_b.frame_bboxes:
                ious: List[float] = []
                center_dists: List[float] = []
                for fidx in common_frames:
                    ba = desc_a.frame_bboxes.get(fidx)
                    bb = desc_b.frame_bboxes.get(fidx)
                    if ba is None or bb is None:
                        continue
                    ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
                    ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_a = max(0.0, ba[2] - ba[0]) * max(0.0, ba[3] - ba[1])
                    area_b = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                    union = area_a + area_b - inter
                    if union > 0.0:
                        ious.append(inter / union)
                    cxa, cya = 0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3])
                    cxb, cyb = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                    center_dists.append(
                        float(np.hypot(cxa - cxb, cya - cyb)) / max(100.0, frame_diag_px)
                    )
                if ious and float(np.mean(ious)) >= 0.50:
                    return round(float(np.mean(ious)), 4), False, round(spatial_jump_ratio, 4), 0.0
                if center_dists:
                    spatial_jump_ratio = float(np.mean(center_dists))
            return 0.0, True, round(spatial_jump_ratio, 4), 0.0

        spatial_score = float(np.clip(1.0 - spatial_jump_ratio, 0.0, 1.0))
        decay_sec = 10.0 if settings.enable_v3_reconciliation else 5.0
        temporal_score = float(np.exp(-time_gap / decay_sec))
        return (
            round(0.55 * spatial_score + 0.45 * temporal_score, 4),
            False,
            round(spatial_jump_ratio, 4),
            round(time_gap, 4),
        )

    def build_track_descriptor(
        self,
        track_id: int,
        obs_features: List[ObservationIdentityFeatures],
    ) -> TrackIdentityDescriptor:
        """
        Aggregate observation-level embeddings, color histograms, and OCR evidence into a
        canonical TrackIdentityDescriptor.
        """
        if not obs_features:
            raise ValueError(f"Cannot build TrackIdentityDescriptor for empty track {track_id}")

        sorted_obs = sorted(obs_features, key=lambda o: o.frame_index)
        best_obs = max(sorted_obs, key=lambda o: o.quality_score)

        # Quality-weighted centroid visual embedding
        weights = np.array([max(0.05, o.quality_score) for o in sorted_obs], dtype=np.float32)
        weights = weights / weights.sum()

        emb_stack = np.stack([o.visual_embedding for o in sorted_obs], axis=0)
        centroid_emb = np.sum(emb_stack * weights[:, None], axis=0)
        emb_norm = float(np.linalg.norm(centroid_emb))
        if emb_norm > 1e-8:
            centroid_emb = centroid_emb / emb_norm

        col_stack = np.stack([o.color_histogram for o in sorted_obs], axis=0)
        centroid_col = np.sum(col_stack * weights[:, None], axis=0)
        col_norm = float(np.linalg.norm(centroid_col))
        if col_norm > 1e-8:
            centroid_col = centroid_col / col_norm

        # Measure intra-track visual cohesion
        cohesion_scores = [
            self.cosine_similarity(o.visual_embedding, centroid_emb) for o in sorted_obs
        ]
        intra_cohesion = float(np.mean(cohesion_scores)) if cohesion_scores else 1.0

        # Weighted category reconciliation & V3/V4 uncertainty gate
        raw_det_cat = sorted_obs[0].coco_class_name
        max_det_conf = max((float(o.detection_confidence) for o in sorted_obs), default=0.0)
        mean_det_conf = (
            float(np.mean([float(o.detection_confidence) for o in sorted_obs]))
            if sorted_obs
            else 0.0
        )
        if settings.enable_v3_reconciliation:
            cat_weights: Dict[str, float] = {}
            for o in sorted_obs:
                c = (o.coco_class_name or "unknown").strip()
                if c in ("unknown", "unidentified_product"):
                    continue
                w = float(max(0.05, o.detection_confidence)) * float(max(0.25, o.quality_score))
                cat_weights[c] = cat_weights.get(c, 0.0) + w

            has_any_ocr = any(len(o.ocr_tokens) > 0 for o in sorted_obs)

            if cat_weights:
                total_w = float(sum(cat_weights.values()))
                top_cat, top_w = max(cat_weights.items(), key=lambda kv: kv[1])
                raw_det_cat = top_cat
                top_ratio = top_w / max(1e-6, total_w)

                # Incompatible non-trivial secondary class inside the same track
                has_incompat_conflict = any(
                    (not self.are_categories_compatible(top_cat, other_c)[1])
                    and (other_w / max(1e-6, total_w) >= 0.15)
                    for other_c, other_w in cat_weights.items()
                    if other_c != top_cat
                )
                # Generic ambiguous small-object proxy instability (e.g., remote/mouse flip)
                generic_swap = set(cat_weights.keys()) <= {"remote", "mouse"} and len(cat_weights) > 1 and top_ratio < 0.70
                # High-confusion COCO-80 geometric proxy classes (rectangular cases, optics boxes,
                # pouches, adapters frequently fire as remote/mouse/cell phone/book at 0.50-0.80).
                # Without corroborating OCR/packaging text or decisive confidence (>=0.85 max & >=0.75 mean),
                # withhold forced product naming and preserve raw_detector_class for human review.
                weak_proxy_guess = (
                    top_cat in {"cell phone", "remote", "mouse", "book"}
                    and (max_det_conf < 0.85 or mean_det_conf < 0.75)
                    and not has_any_ocr
                )
                if (has_incompat_conflict and top_ratio < 0.62) or generic_swap or weak_proxy_guess:
                    majority_cat = "unidentified_product"
                else:
                    majority_cat = top_cat
            else:
                majority_cat = sorted_obs[0].coco_class_name
        else:
            cats = [o.coco_class_name for o in sorted_obs if o.coco_class_name != "unknown"]
            majority_cat = max(set(cats), key=cats.count) if cats else sorted_obs[0].coco_class_name
            raw_det_cat = majority_cat

        # Aggregate OCR tokens, brand, quantity, barcode, color
        all_tokens: List[str] = []
        for o in sorted_obs:
            all_tokens.extend(o.ocr_tokens)

        brands = [o.brand_candidate for o in sorted_obs if o.brand_candidate != "unknown"]
        qtys = [o.quantity_candidate for o in sorted_obs if o.quantity_candidate != "unknown"]
        barcodes = [o.barcode_value for o in sorted_obs if o.barcode_value != "unknown"]
        colors = [o.dominant_color for o in sorted_obs if o.dominant_color != "unknown"]

        return TrackIdentityDescriptor(
            track_id=track_id,
            video_job_id=sorted_obs[0].video_job_id,
            coco_class_name=majority_cat,
            observation_ids=[o.observation_id for o in sorted_obs],
            frame_indices=[o.frame_index for o in sorted_obs],
            first_timestamp_sec=sorted_obs[0].timestamp_sec,
            last_timestamp_sec=sorted_obs[-1].timestamp_sec,
            first_bbox_xyxy=sorted_obs[0].bbox_xyxy,
            last_bbox_xyxy=sorted_obs[-1].bbox_xyxy,
            representative_observation_id=best_obs.observation_id,
            representative_image_path=best_obs.rgba_or_crop_path,
            centroid_embedding=centroid_emb,
            centroid_color_histogram=centroid_col,
            intra_track_cohesion=round(intra_cohesion, 4),
            ocr_tokens=sorted(set(all_tokens)),
            brand_candidate=brands[0] if brands else "unknown",
            quantity_candidate=qtys[0] if qtys else "unknown",
            barcode_value=barcodes[0] if barcodes else "unknown",
            dominant_color=max(set(colors), key=colors.count) if colors else "unknown",
            frame_bboxes={o.frame_index: o.bbox_xyxy for o in sorted_obs},
            raw_detector_class=raw_det_cat,
            raw_detector_confidence=round(max_det_conf, 4),
        )

    def evaluate_pair(
        self,
        desc_a: TrackIdentityDescriptor,
        desc_b: TrackIdentityDescriptor,
        frame_diag_px: float = 1000.0,
    ) -> PairwiseMatchEvaluation:
        """
        Evaluate whether two tracks represent the same product, a candidate duplicate
        requiring human review, or distinct products. Enforces explicit anti-merge safeguards.
        """
        cfg = self.config
        emb_sim = round(
            self.cosine_similarity(desc_a.centroid_embedding, desc_b.centroid_embedding), 4
        )
        col_sim = round(
            self.histogram_similarity(
                desc_a.centroid_color_histogram, desc_b.centroid_color_histogram
            ),
            4,
        )
        ocr_sim, both_have_ocr = self.compute_ocr_similarity(desc_a.ocr_tokens, desc_b.ocr_tokens)
        st_score, simultaneous_overlap, spatial_jump_ratio, time_gap = (
            self.compute_spatial_temporal_continuity(desc_a, desc_b, frame_diag_px=frame_diag_px)
        )

        # If neither or only one has OCR, weight appearance (embedding + color + spatial-temporal)
        if both_have_ocr:
            composite = (
                cfg.w_embedding * emb_sim
                + cfg.w_color * col_sim
                + cfg.w_ocr * ocr_sim
                + cfg.w_spatial_temporal * st_score
            )
        else:
            # Redistribute w_ocr proportionally across embedding and color when text isn't visible on both
            w_e = cfg.w_embedding + 0.5 * cfg.w_ocr
            w_c = cfg.w_color + 0.5 * cfg.w_ocr
            composite = w_e * emb_sim + w_c * col_sim + cfg.w_spatial_temporal * st_score

        composite = round(float(np.clip(composite, 0.0, 1.0)), 4)

        # Explicit Anti-Merge Safeguards
        veto_reasons: List[str] = []
        exact_cat, compatible_cat = self.are_categories_compatible(
            desc_a.coco_class_name, desc_b.coco_class_name
        )

        if not compatible_cat:
            veto_reasons.append(
                f"Incompatible detector categories ('{desc_a.coco_class_name}' vs '{desc_b.coco_class_name}')"
            )

        if simultaneous_overlap:
            veto_reasons.append(
                "Tracks co-occur simultaneously in the same video frames (physically separate instances)"
            )
        elif desc_a.video_job_id == desc_b.video_job_id and time_gap <= 2.0 and spatial_jump_ratio > 0.22:
            veto_reasons.append(
                f"Implausible spatial jump ({spatial_jump_ratio:.2f} of frame diagonal in {time_gap:.2f}s) "
                "indicates separate physical location"
            )

        if (
            desc_a.barcode_value != "unknown"
            and desc_b.barcode_value != "unknown"
            and desc_a.barcode_value != desc_b.barcode_value
        ):
            veto_reasons.append(
                f"Conflicting barcodes ('{desc_a.barcode_value}' vs '{desc_b.barcode_value}')"
            )

        if (
            desc_a.brand_candidate != "unknown"
            and desc_b.brand_candidate != "unknown"
            and SequenceMatcher(
                None, desc_a.brand_candidate.lower(), desc_b.brand_candidate.lower()
            ).ratio()
            < 0.65
        ):
            veto_reasons.append(
                f"Conflicting OCR brand candidates ('{desc_a.brand_candidate}' vs '{desc_b.brand_candidate}')"
            )

        if (
            desc_a.quantity_candidate != "unknown"
            and desc_b.quantity_candidate != "unknown"
            and desc_a.quantity_candidate.lower() != desc_b.quantity_candidate.lower()
        ):
            veto_reasons.append(
                f"Conflicting visible quantities ('{desc_a.quantity_candidate}' vs '{desc_b.quantity_candidate}')"
            )

        if both_have_ocr and ocr_sim < cfg.min_ocr_sim_when_both_have_text:
            veto_reasons.append(
                f"Low OCR text similarity ({ocr_sim:.2f} < {cfg.min_ocr_sim_when_both_have_text:.2f})"
            )

        if col_sim < cfg.min_color_sim_for_auto_merge:
            veto_reasons.append(
                f"Color histogram similarity ({col_sim:.2f}) below auto-merge safeguard ({cfg.min_color_sim_for_auto_merge:.2f})"
            )

        if emb_sim < cfg.min_embedding_sim_for_auto_merge:
            veto_reasons.append(
                f"Visual embedding similarity ({emb_sim:.2f}) below auto-merge safeguard ({cfg.min_embedding_sim_for_auto_merge:.2f})"
            )

        same_object_dual_box = (
            not simultaneous_overlap
            and desc_a.video_job_id == desc_b.video_job_id
            and len(set(desc_a.frame_indices) & set(desc_b.frame_indices)) > 0
            and st_score >= 0.50
        )
        if not exact_cat and compatible_cat and not (both_have_ocr and ocr_sim >= 0.85):
            if not (same_object_dual_box and emb_sim >= 0.85 and col_sim >= 0.78):
                veto_reasons.append(
                    f"Cross-category proxy match ('{desc_a.coco_class_name}' vs '{desc_b.coco_class_name}') requires human verification"
                )

        # Evaluate multi-frame spatial-temporal co-occurrence cannot-link evidence:
        # When two tracks are simultaneously visible in the same frame(s) with verified disjoint
        # bounding boxes (IoU < 0.18 and spatial center separation >= 0.08 * frame_diag), they are
        # physically separate objects (`cannot_link = True`, never AUTO_MERGED).
        # If they co-occur with disjoint boxes across >= 2 frames (or have no shared OCR/barcode SKU identity
        # across co-occurring disjoint frames), classify directly as DISTINCT_SEPARATED rather than
        # generating false duplicate warnings on multi-instance scenes (e.g. multiple cups on a table).
        cooccurring_disjoint_frames = 0
        if simultaneous_overlap and desc_a.frame_bboxes and desc_b.frame_bboxes:
            common_f = set(desc_a.frame_indices) & set(desc_b.frame_indices)
            for fidx in common_f:
                ba = desc_a.frame_bboxes.get(fidx)
                bb = desc_b.frame_bboxes.get(fidx)
                if ba is None or bb is None:
                    continue
                ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
                ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(0.0, ba[2] - ba[0]) * max(0.0, ba[3] - ba[1])
                area_b = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                union = area_a + area_b - inter
                iou_f = (inter / union) if union > 0.0 else 0.0
                cxa, cya = 0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3])
                cxb, cyb = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                cdist = float(np.hypot(cxa - cxb, cya - cyb)) / max(100.0, frame_diag_px)
                if iou_f < 0.18 and cdist >= 0.08:
                    cooccurring_disjoint_frames += 1

        has_shared_sku_text_or_barcode = bool(
            (both_have_ocr and ocr_sim >= 0.75)
            or (
                desc_a.barcode_value != "unknown"
                and desc_a.barcode_value == desc_b.barcode_value
            )
        )
        cannot_link_cooccurrence = bool(
            simultaneous_overlap
            and (
                cooccurring_disjoint_frames >= 2
                or (cooccurring_disjoint_frames >= 1 and not has_shared_sku_text_or_barcode)
            )
        )

        # Hard conflicts (incompatible categories, conflicting barcodes, conflicting brands/quantities,
        # or verified multi-frame/unbranded physical co-occurrence with disjoint bounding boxes)
        # mean the two tracks are definitively distinct physical objects.
        hard_conflict = (
            cannot_link_cooccurrence
            or any(
                r.startswith("Incompatible detector categories")
                or r.startswith("Conflicting barcodes")
                or r.startswith("Conflicting OCR brand")
                or r.startswith("Conflicting visible quantities")
                for r in veto_reasons
            )
        )

        cannot_link = bool(
            hard_conflict
            or simultaneous_overlap
            or any(r.startswith("Implausible spatial jump") for r in veto_reasons)
        )

        # Identical barcode override (when no simultaneous frame conflict and compatible category)
        identical_barcode = (
            desc_a.barcode_value != "unknown"
            and desc_a.barcode_value == desc_b.barcode_value
            and compatible_cat
            and not cannot_link
        )

        if hard_conflict:
            decision = "DISTINCT_SEPARATED"
        elif (composite >= cfg.auto_merge_threshold and len(veto_reasons) == 0 and not cannot_link) or identical_barcode:
            decision = "AUTO_MERGED"
        elif composite >= cfg.ambiguous_review_threshold or (
            emb_sim >= 0.78 and col_sim >= 0.65 and not hard_conflict
        ):
            decision = "AMBIGUOUS_NEEDS_REVIEW"
        else:
            decision = "DISTINCT_SEPARATED"

        overlap_count = (
            len(set(desc_a.frame_indices) & set(desc_b.frame_indices))
            if desc_a.video_job_id == desc_b.video_job_id
            else 0
        )
        cat_compat_status = (
            "EXACT_MATCH"
            if exact_cat
            else ("COMPATIBLE_PROXY" if compatible_cat else "INCOMPATIBLE")
        )

        evidence = {
            "track_a_id": desc_a.track_id,
            "track_b_id": desc_b.track_id,
            "category_a": desc_a.coco_class_name,
            "category_b": desc_b.coco_class_name,
            "category_exact_match": exact_cat,
            "category_compatible": compatible_cat,
            "category_compatibility": cat_compat_status,
            "dominant_color_a": desc_a.dominant_color,
            "dominant_color_b": desc_b.dominant_color,
            "brand_a": desc_a.brand_candidate,
            "brand_b": desc_b.brand_candidate,
            "quantity_a": desc_a.quantity_candidate,
            "quantity_b": desc_b.quantity_candidate,
            "barcode_a": desc_a.barcode_value,
            "barcode_b": desc_b.barcode_value,
            "embedding_similarity": emb_sim,
            "color_similarity": col_sim,
            "ocr_similarity": ocr_sim,
            "both_have_ocr": both_have_ocr,
            "spatial_temporal_score": st_score,
            "simultaneous_frame_overlap": simultaneous_overlap,
            "cooccurring_disjoint_frames": cooccurring_disjoint_frames,
            "cannot_link": cannot_link,
            "overlapping_frames_count": overlap_count,
            "frame_range_a": [min(desc_a.frame_indices), max(desc_a.frame_indices)] if desc_a.frame_indices else [],
            "frame_range_b": [min(desc_b.frame_indices), max(desc_b.frame_indices)] if desc_b.frame_indices else [],
            "time_gap_sec": time_gap,
            "spatial_jump_ratio": spatial_jump_ratio,
            "composite_similarity": composite,
            "veto_reasons": veto_reasons,
            "final_decision": decision,
        }

        return PairwiseMatchEvaluation(
            track_a_id=desc_a.track_id,
            track_b_id=desc_b.track_id,
            embedding_similarity=emb_sim,
            color_similarity=col_sim,
            ocr_similarity=ocr_sim,
            spatial_temporal_score=st_score,
            composite_similarity=composite,
            decision=decision,
            veto_reasons=veto_reasons,
            evidence=evidence,
        )

    def resolve_product_identities(
        self,
        track_descriptors: List[TrackIdentityDescriptor],
        frame_diag_px: float = 1000.0,
    ) -> Tuple[List[ProductIdentityCluster], List[PairwiseMatchEvaluation]]:
        """
        Group track descriptors into deduplicated ProductIdentityClusters using conservative
        single-link/complete-link verification (every track in a merged cluster must pass
        `AUTO_MERGED` with all other tracks in that cluster to prevent transitive chaining!).
        Ambiguous pairs remain separate and are returned for `DuplicateCandidate` persistence.
        """
        n = len(track_descriptors)
        if n == 0:
            return [], []

        by_tid = {d.track_id: d for d in track_descriptors}
        pairwise_evals: List[PairwiseMatchEvaluation] = []
        eval_lookup: Dict[Tuple[int, int], PairwiseMatchEvaluation] = {}

        for i in range(n):
            for j in range(i + 1, n):
                da = track_descriptors[i]
                db = track_descriptors[j]
                ev = self.evaluate_pair(da, db, frame_diag_px=frame_diag_px)
                pairwise_evals.append(ev)
                eval_lookup[(da.track_id, db.track_id)] = ev
                eval_lookup[(db.track_id, da.track_id)] = ev

        # Complete-linkage greedy merging sorted by descending composite_similarity:
        # two clusters merge ONLY if EVERY pair of tracks across the two clusters achieved AUTO_MERGED
        # AND no cross-pair violates an explicit cannot-link constraint.
        cannot_link_pairs: Set[Tuple[int, int]] = set()
        for ev in pairwise_evals:
            if ev.evidence.get("cannot_link") or ev.decision == "DISTINCT_SEPARATED":
                cannot_link_pairs.add((ev.track_a_id, ev.track_b_id))
                cannot_link_pairs.add((ev.track_b_id, ev.track_a_id))

        clusters_tids: List[List[int]] = [[d.track_id] for d in track_descriptors]
        auto_merge_pairs = sorted(
            [e for e in pairwise_evals if e.decision == "AUTO_MERGED"],
            key=lambda x: x.composite_similarity,
            reverse=True,
        )

        for ev in auto_merge_pairs:
            ca_idx = next(idx for idx, c in enumerate(clusters_tids) if ev.track_a_id in c)
            cb_idx = next(idx for idx, c in enumerate(clusters_tids) if ev.track_b_id in c)
            if ca_idx == cb_idx:
                continue

            cluster_a = clusters_tids[ca_idx]
            cluster_b = clusters_tids[cb_idx]
            # Verify complete-linkage and zero cannot-link constraint violations across all cross-pairs
            has_cannot_link = any(
                (ta, tb) in cannot_link_pairs
                for ta in cluster_a
                for tb in cluster_b
            )
            all_compatible = (not has_cannot_link) and all(
                eval_lookup[(ta, tb)].decision == "AUTO_MERGED"
                for ta in cluster_a
                for tb in cluster_b
            )
            if all_compatible:
                clusters_tids[ca_idx] = sorted(cluster_a + cluster_b)
                clusters_tids.pop(cb_idx)

        # Build ProductIdentityCluster objects
        identity_clusters: List[ProductIdentityCluster] = []
        for c_idx, tid_list in enumerate(clusters_tids):
            members = [by_tid[tid] for tid in tid_list]
            all_obs_ids: List[int] = []
            for m in members:
                all_obs_ids.extend(m.observation_ids)

            rep_member = max(members, key=lambda m: m.intra_track_cohesion)
            emb_avg = np.mean([m.centroid_embedding for m in members], axis=0)
            emb_norm = float(np.linalg.norm(emb_avg))
            if emb_norm > 1e-8:
                emb_avg = emb_avg / emb_norm

            col_avg = np.mean([m.centroid_color_histogram for m in members], axis=0)
            col_norm = float(np.linalg.norm(col_avg))
            if col_norm > 1e-8:
                col_avg = col_avg / col_norm

            # Check if any member track is involved in an un-merged AMBIGUOUS_NEEDS_REVIEW pair
            ambiguous_reasons: List[str] = []
            for ev in pairwise_evals:
                if ev.decision == "AMBIGUOUS_NEEDS_REVIEW":
                    in_a = ev.track_a_id in tid_list
                    in_b = ev.track_b_id in tid_list
                    if in_a ^ in_b:
                        other_tid = ev.track_b_id if in_a else ev.track_a_id
                        veto_str = "; ".join(ev.veto_reasons) if ev.veto_reasons else "similarity in ambiguous review band"
                        ambiguous_reasons.append(
                            f"Ambiguous duplicate candidate with track {other_tid} "
                            f"(sim={ev.composite_similarity:.3f}: {veto_str})"
                        )

            if len(members) > 1:
                pair_sims = [
                    eval_lookup[(members[a].track_id, members[b].track_id)].composite_similarity
                    for a in range(len(members))
                    for b in range(a + 1, len(members))
                ]
                id_conf = float(np.mean(pair_sims))
            else:
                id_conf = float(members[0].intra_track_cohesion)

            needs_id_review = len(ambiguous_reasons) > 0
            review_reasons_list = list(ambiguous_reasons)
            if settings.enable_v3_reconciliation and rep_member.coco_class_name == "unidentified_product":
                needs_id_review = True
                raw_cls = getattr(rep_member, "raw_detector_class", "unknown")
                raw_cf = float(getattr(rep_member, "raw_detector_confidence", 0.0))
                if raw_cls and raw_cls not in ("unknown", "unidentified_product"):
                    review_reasons_list.append(
                        f"High-confusion COCO proxy class '{raw_cls}' (max_conf={raw_cf:.2f}) lacked corroborating "
                        f"OCR/brand/barcode evidence; withheld as 'unidentified_product' for human review."
                    )
                else:
                    review_reasons_list.append(
                        "Low-confidence or ambiguous category classified as 'unidentified_product' for human review."
                    )

            identity_clusters.append(
                ProductIdentityCluster(
                    cluster_index=c_idx,
                    track_ids=tid_list,
                    observation_ids=sorted(all_obs_ids),
                    primary_category=rep_member.coco_class_name,
                    representative_observation_id=rep_member.representative_observation_id,
                    representative_image_path=rep_member.representative_image_path,
                    centroid_embedding=emb_avg.round(5).tolist(),
                    centroid_color_histogram=col_avg.round(5).tolist(),
                    identity_confidence=round(id_conf, 4),
                    needs_identity_review=needs_id_review,
                    review_reasons=review_reasons_list,
                    evidence={
                        "merged_track_ids": tid_list,
                        "observation_count": len(all_obs_ids),
                        "intra_track_cohesion": round(
                            float(np.mean([m.intra_track_cohesion for m in members])), 4
                        ),
                        "ambiguous_candidates_count": len(ambiguous_reasons),
                        "raw_detector_class": getattr(rep_member, "raw_detector_class", rep_member.coco_class_name),
                        "raw_detector_confidence": float(getattr(rep_member, "raw_detector_confidence", 0.0)),
                    },
                )
            )

        return identity_clusters, pairwise_evals
