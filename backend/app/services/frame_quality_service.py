"""
Frame Quality Scoring and Representative Observation Selection Engine.

Calculates deterministic, normalized per-observation quality metrics:
1. Laplacian sharpness (variance of 2D Laplacian on the product ROI).
2. Exposure quality (luminance balance, contrast, and absence of highlight/shadow clipping).
3. Bounding-box truncation (proximity/contact with frame boundaries).
4. Visible object area (mask/box area relative to frame dimensions).
5. Overlap-based occlusion estimate (pairwise bounding-box IoSelf overlap + mask fill solidity).
6. Detection confidence (from YOLO detector).

Note on Metric Interpretation:
All composite quality scores produced by this engine are heuristic frame-selection scores
in [0.0, 1.0] used to rank observations within a track. They must NEVER be represented as
measured model accuracy.
"""

from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.services.yolo_service import DetectionInstance

logger = logging.getLogger(__name__)


@dataclass
class FrameQualityWeights:
    sharpness: float = 0.25
    detection_confidence: float = 0.20
    visibility: float = 0.15
    non_truncation: float = 0.22
    exposure: float = 0.10
    visible_area: float = 0.08

    def validate(self) -> None:
        total = (
            self.sharpness
            + self.detection_confidence
            + self.visibility
            + self.non_truncation
            + self.exposure
            + self.visible_area
        )
        if total <= 0.0:
            raise ValueError("Sum of FrameQualityWeights must be positive.")

    def normalized(self) -> "FrameQualityWeights":
        self.validate()
        total = (
            self.sharpness
            + self.detection_confidence
            + self.visibility
            + self.non_truncation
            + self.exposure
            + self.visible_area
        )
        return FrameQualityWeights(
            sharpness=self.sharpness / total,
            detection_confidence=self.detection_confidence / total,
            visibility=self.visibility / total,
            non_truncation=self.non_truncation / total,
            exposure=self.exposure / total,
            visible_area=self.visible_area / total,
        )


@dataclass
class ObservationQualityMetrics:
    laplacian_variance_raw: float
    sharpness_score: float  # Normalized [0.0, 1.0]
    exposure_score: float  # Normalized [0.0, 1.0]
    truncation_ratio: float  # [0.0, 1.0] where 0 = no truncation
    truncation_score: float  # [0.0, 1.0] where 1 = no border truncation
    visible_area_px: int
    visible_area_ratio: float  # Fraction of full frame area [0.0, 1.0]
    area_score: float  # Normalized [0.0, 1.0]
    overlap_occlusion_ratio: float  # [0.0, 1.0]
    occlusion_score: float  # [0.0, 1.0] where 0 = unoccluded, 1 = heavily occluded
    visibility_score: float  # [0.0, 1.0] = 1.0 - occlusion_score
    detection_confidence: float  # [0.0, 1.0]
    heuristic_quality_score: float  # Weighted composite score in [0.0, 1.0]


class FrameQualityEngine:
    """
    Evaluates per-observation visual quality and selects representative keyframes per track.
    """

    def __init__(
        self,
        weights: Optional[FrameQualityWeights] = None,
        reference_laplacian_var: float = 350.0,
        reference_area_ratio: float = 0.08,
        border_margin_ratio: float = 0.015,
    ):
        self.weights = (weights or FrameQualityWeights()).normalized()
        self.reference_laplacian_var = max(1.0, float(reference_laplacian_var))
        self.reference_area_ratio = max(1e-4, float(reference_area_ratio))
        self.border_margin_ratio = float(np.clip(border_margin_ratio, 0.001, 0.1))

    @staticmethod
    def _compute_intersection_over_self(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter_area = iw * ih
        self_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        return float(np.clip(inter_area / self_area, 0.0, 1.0))

    def evaluate_observation(
        self,
        frame_bgr: np.ndarray,
        detection: DetectionInstance,
        peer_detections_in_frame: Optional[List[DetectionInstance]] = None,
    ) -> ObservationQualityMetrics:
        """Compute all normalized quality metrics for a single product observation."""
        h_frame, w_frame = frame_bgr.shape[:2]
        frame_area = float(max(1, h_frame * w_frame))

        x1, y1, x2, y2 = detection.bbox_xyxy
        ix1 = max(0, min(w_frame - 1, int(round(x1))))
        iy1 = max(0, min(h_frame - 1, int(round(y1))))
        ix2 = max(ix1 + 1, min(w_frame, int(round(x2))))
        iy2 = max(iy1 + 1, min(h_frame, int(round(y2))))

        roi_bgr = frame_bgr[iy1:iy2, ix1:ix2]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Laplacian Sharpness
        lap = cv2.Laplacian(roi_gray, cv2.CV_64F)
        lap_var = float(lap.var()) if lap.size > 0 else 0.0
        sharpness_score = float(np.clip(lap_var / self.reference_laplacian_var, 0.0, 1.0))

        # 2. Exposure Quality (brightness balance, dynamic range contrast, low clipping)
        mean_luma = float(np.mean(roi_gray)) if roi_gray.size > 0 else 0.0
        std_luma = float(np.std(roi_gray)) if roi_gray.size > 0 else 0.0
        under_clip = float(np.mean(roi_gray < 8)) if roi_gray.size > 0 else 1.0
        over_clip = float(np.mean(roi_gray > 247)) if roi_gray.size > 0 else 1.0

        brightness_balance = 1.0 - min(1.0, abs(mean_luma - 127.5) / 127.5)
        contrast_score = min(1.0, std_luma / 48.0)
        clip_penalty = min(1.0, (under_clip + over_clip) * 1.5)
        exposure_score = float(
            np.clip(
                (0.50 * brightness_balance + 0.35 * contrast_score + 0.15 * (1.0 - clip_penalty)),
                0.0,
                1.0,
            )
        )

        # 3. Bounding-Box Truncation against Frame Borders
        margin_x = max(2.0, w_frame * self.border_margin_ratio)
        margin_y = max(2.0, h_frame * self.border_margin_ratio)
        truncated_edges = 0.0
        if x1 <= margin_x:
            truncated_edges += 1.0 - (x1 / margin_x)
        if y1 <= margin_y:
            truncated_edges += 1.0 - (y1 / margin_y)
        if (w_frame - x2) <= margin_x:
            truncated_edges += 1.0 - max(0.0, (w_frame - x2) / margin_x)
        if (h_frame - y2) <= margin_y:
            truncated_edges += 1.0 - max(0.0, (h_frame - y2) / margin_y)

        # Normalize truncation across 2 adjacent edges (touching 2 edges = heavily truncated)
        truncation_ratio = float(np.clip(truncated_edges / 2.0, 0.0, 1.0))
        truncation_score = float(1.0 - truncation_ratio)

        # 4. Visible Object Area
        if detection.instance_mask is not None and detection.instance_mask.shape[:2] == (
            h_frame,
            w_frame,
        ):
            visible_area_px = int(np.sum(detection.instance_mask > 0))
        else:
            visible_area_px = int((ix2 - ix1) * (iy2 - iy1))

        visible_area_ratio = float(np.clip(visible_area_px / frame_area, 0.0, 1.0))
        area_score = float(np.clip(visible_area_ratio / self.reference_area_ratio, 0.0, 1.0))

        # 5. Overlap-Based Occlusion Estimate
        max_peer_overlap = 0.0
        if peer_detections_in_frame:
            for peer in peer_detections_in_frame:
                if peer is detection or peer.detection_index == detection.detection_index:
                    continue
                overlap = self._compute_intersection_over_self(
                    detection.bbox_xyxy, peer.bbox_xyxy
                )
                if overlap > max_peer_overlap:
                    max_peer_overlap = overlap

        bbox_area = float(max(1, (ix2 - ix1) * (iy2 - iy1)))
        mask_fill_ratio = float(np.clip(visible_area_px / bbox_area, 0.0, 1.0))
        # Sparse mask fill (< 0.35 of bbox) combined with peer overlap indicates occlusion
        fill_deficit = max(0.0, (0.35 - mask_fill_ratio) / 0.35)
        occlusion_score = float(
            np.clip(0.75 * max_peer_overlap + 0.25 * fill_deficit, 0.0, 1.0)
        )
        visibility_score = float(1.0 - occlusion_score)

        # 6. Detection Confidence
        det_conf = float(np.clip(detection.confidence, 0.0, 1.0))

        # 7. Weighted Composite Heuristic Quality Score
        w = self.weights
        composite = (
            w.sharpness * sharpness_score
            + w.detection_confidence * det_conf
            + w.visibility * visibility_score
            + w.non_truncation * truncation_score
            + w.exposure * exposure_score
            + w.visible_area * area_score
        )
        heuristic_quality_score = float(np.clip(composite, 0.0, 1.0))

        return ObservationQualityMetrics(
            laplacian_variance_raw=round(lap_var, 3),
            sharpness_score=round(sharpness_score, 4),
            exposure_score=round(exposure_score, 4),
            truncation_ratio=round(truncation_ratio, 4),
            truncation_score=round(truncation_score, 4),
            visible_area_px=visible_area_px,
            visible_area_ratio=round(visible_area_ratio, 6),
            area_score=round(area_score, 4),
            overlap_occlusion_ratio=round(max_peer_overlap, 4),
            occlusion_score=round(occlusion_score, 4),
            visibility_score=round(visibility_score, 4),
            detection_confidence=round(det_conf, 4),
            heuristic_quality_score=round(heuristic_quality_score, 4),
        )

    def select_representative_indices(
        self,
        observations: List[DetectionInstance],
        quality_metrics: List[ObservationQualityMetrics],
        top_k: int = 2,
        min_frame_gap: int = 5,
    ) -> List[int]:
        """
        Select indices (into `observations`) of the top-K representative frames for a track.
        Enforces temporal spacing (`min_frame_gap`) where possible so redundant adjacent
        frames are avoided, while guaranteeing up to `top_k` selections.
        """
        if not observations or not quality_metrics:
            return []
        if len(observations) != len(quality_metrics):
            raise ValueError("observations and quality_metrics lists must have identical length.")

        k = max(1, int(top_k))
        ranked_indices = sorted(
            range(len(observations)),
            key=lambda idx: quality_metrics[idx].heuristic_quality_score,
            reverse=True,
        )

        selected: List[int] = []
        for candidate_idx in ranked_indices:
            cand_frame = observations[candidate_idx].frame_index
            if all(
                abs(cand_frame - observations[sel_idx].frame_index) >= min_frame_gap
                for sel_idx in selected
            ):
                selected.append(candidate_idx)
                if len(selected) >= k:
                    break

        # If track was shorter than min_frame_gap * k, fill remaining slots by rank
        if len(selected) < min(k, len(observations)):
            for candidate_idx in ranked_indices:
                if candidate_idx not in selected:
                    selected.append(candidate_idx)
                    if len(selected) >= k:
                        break

        return sorted(selected)
