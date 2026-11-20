"""
Quality, Reliability & Review Routing Decision Engine (`quality_engine.py`).

Combines heterogeneous evidence signals from:
- Detection confidence (YOLO detector score).
- Tracking consistency (track observation count, frame continuity).
- Frame quality (Laplacian sharpness, exposure, border truncation, visibility).
- Segmentation agreement (binary IoU between YOLOv8-seg and ResNet34-UNet + mask validity).
- OCR confidence (mean EasyOCR recognition confidence).
- Identity similarity (intra-product visual cohesion and ambiguous duplicate flags).
- Attribute conflicts (conflicting brands, quantities, barcodes, or colors across observations).

Important Epistemic Safeguard:
These heterogeneous scores measure stage-specific signal quality and cross-model consistency.
They are NEVER interpreted or reported as calibrated probabilities of ground-truth accuracy.

Implements transparent, deterministic decision primitives for:
1. Accepting candidate observations (`ACCEPT_OBSERVATION`).
2. Requesting another frame (`REQUEST_ANOTHER_FRAME`) when sharpness, truncation, or occlusion fails.
3. Flagging poor segmentation (`FLAG_POOR_SEGMENTATION`) when mask agreement IoU or validity fails.
4. Flagging uncertain identity matches (`FLAG_UNCERTAIN_IDENTITY`).
5. Flagging conflicting OCR attributes (`FLAG_CONFLICTING_ATTRIBUTES`).
6. Routing products to human review (`ReviewStatus.NEEDS_REVIEW`) with full diagnostic reasons.
"""

from dataclasses import dataclass, field
import enum
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.models.entities import ReviewStatus


class ObservationActionDecision(str, enum.Enum):
    ACCEPT_OBSERVATION = "ACCEPT_OBSERVATION"
    REQUEST_ANOTHER_FRAME = "REQUEST_ANOTHER_FRAME"
    FLAG_POOR_SEGMENTATION = "FLAG_POOR_SEGMENTATION"
    REJECT_LOW_QUALITY = "REJECT_LOW_QUALITY"


class SegmentationQualityGateStatus(str, enum.Enum):
    CATALOG_READY = "CATALOG_READY"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"


@dataclass
class SegmentationQualityGateReport:
    status: SegmentationQualityGateStatus
    mask_is_valid: bool
    mask_coverage_ratio: float
    border_leakage_ratio: float
    truncation_score: float
    sharpness_score: float
    exposure_score: float
    agreement_iou: float
    visible_area_ratio: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "mask_is_valid": self.mask_is_valid,
            "mask_coverage_ratio": round(self.mask_coverage_ratio, 4),
            "border_leakage_ratio": round(self.border_leakage_ratio, 4),
            "truncation_score": round(self.truncation_score, 4),
            "sharpness_score": round(self.sharpness_score, 4),
            "exposure_score": round(self.exposure_score, 4),
            "agreement_iou": round(self.agreement_iou, 4),
            "visible_area_ratio": round(self.visible_area_ratio, 6),
            "reasons": list(self.reasons),
        }


@dataclass
class QualityThresholds:
    min_detection_confidence: float = 0.35
    min_sharpness_score: float = 0.25
    min_exposure_score: float = 0.30
    min_truncation_score: float = 0.45
    min_visibility_score: float = 0.50
    min_segmentation_agreement_iou: float = 0.55
    min_identity_confidence: float = 0.70
    require_verified_identity_for_auto_approval: bool = True


@dataclass
class ObservationDecisionReport:
    observation_id: int
    decision: ObservationActionDecision
    request_another_frame: bool
    flag_poor_segmentation: bool
    needs_review: bool
    reasons: List[str] = field(default_factory=list)
    stage_telemetry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProductQualityReport:
    review_status: ReviewStatus
    needs_human_review: bool
    request_additional_frame: bool
    poor_segmentation_flagged: bool
    uncertain_identity_flagged: bool
    conflicting_ocr_attributes_flagged: bool
    unverified_identity_flagged: bool
    overall_quality_index: float  # Heuristic composite index in [0.0, 1.0], NOT accuracy probability
    segmentation_quality_score: float
    identity_confidence: float
    ocr_confidence: float
    review_reasons: List[str] = field(default_factory=list)
    telemetry_summary: Dict[str, Any] = field(default_factory=dict)


class QualityAndReliabilityEngine:
    """
    Deterministic evaluation and decision engine that audits observation and product
    evidence and routes uncertain or conflicting records to human review.
    """

    def __init__(self, thresholds: Optional[QualityThresholds] = None):
        self.thresholds = thresholds or QualityThresholds()

    def evaluate_segmentation_quality_gate(
        self,
        *,
        mask_is_valid: Optional[bool],
        mask_coverage_ratio: Optional[float],
        border_leakage_ratio: Optional[float] = None,
        truncation_score: float = 1.0,
        sharpness_score: float = 1.0,
        exposure_score: float = 1.0,
        visibility_score: float = 1.0,
        agreement_iou: Optional[float] = None,
        visible_area_ratio: float = 1.0,
        min_crop_dim_px: Optional[int] = None,
    ) -> SegmentationQualityGateReport:
        """
        Classify extraction quality into `CATALOG_READY`, `NEEDS_REVIEW`, or `EXTRACTION_FAILED`.
        Heuristic stage gate only; scores are not calibrated probabilities.
        """
        t = self.thresholds
        cov = float(mask_coverage_ratio if mask_coverage_ratio is not None else 0.0)
        leak = float(border_leakage_ratio if border_leakage_ratio is not None else 0.0)
        iou_val = float(agreement_iou if agreement_iou is not None else 0.0)
        area = float(visible_area_ratio or 0.0)

        failure_reasons: List[str] = []
        review_reasons: List[str] = []

        if mask_is_valid is False:
            failure_reasons.append("Mask failed foreground validity checks")
        if cov < 0.03 or cov > 0.97:
            failure_reasons.append(f"Degenerate foreground coverage ratio ({cov:.3f} outside [0.03, 0.97])")
        if min_crop_dim_px is not None and min_crop_dim_px > 0 and min_crop_dim_px < 24:
            failure_reasons.append(f"Object crop too small for reliable cutout ({min_crop_dim_px}px < 24px)")
        elif 0.0 < area < 0.002:
            failure_reasons.append(f"Object area too small ({area:.4f} < 0.0020 of frame)")
        if leak > 0.78:
            failure_reasons.append(f"Severe crop-border background leakage proxy ({leak:.2f} > 0.78)")
        if agreement_iou is not None and iou_val < 0.10:
            failure_reasons.append(f"Severely discordant segmentation agreement IoU ({iou_val:.3f} < 0.10)")

        if not failure_reasons:
            if agreement_iou is not None and iou_val < t.min_segmentation_agreement_iou:
                review_reasons.append(
                    f"Low cross-model segmentation agreement ({iou_val:.3f} < {t.min_segmentation_agreement_iou:.2f})"
                )
            if leak > 0.50:
                review_reasons.append(f"Elevated crop-border background bleed proxy ({leak:.2f} > 0.50)")
            if truncation_score < t.min_truncation_score:
                review_reasons.append(
                    f"Object truncated at frame edge (non-truncation={truncation_score:.2f} < {t.min_truncation_score:.2f})"
                )
            if sharpness_score < t.min_sharpness_score:
                review_reasons.append(
                    f"Low crop sharpness ({sharpness_score:.2f} < {t.min_sharpness_score:.2f})"
                )
            if exposure_score < t.min_exposure_score:
                review_reasons.append(
                    f"Suboptimal exposure ({exposure_score:.2f} < {t.min_exposure_score:.2f})"
                )
            if visibility_score < t.min_visibility_score:
                review_reasons.append(
                    f"Partial occlusion detected (visibility={visibility_score:.2f} < {t.min_visibility_score:.2f})"
                )
            if (min_crop_dim_px is not None and 24 <= min_crop_dim_px < 36) or (0.002 <= area < 0.005):
                review_reasons.append("Small object footprint; verify cutout edge fidelity manually")

        if failure_reasons:
            status = SegmentationQualityGateStatus.EXTRACTION_FAILED
            reasons = failure_reasons
        elif review_reasons:
            status = SegmentationQualityGateStatus.NEEDS_REVIEW
            reasons = review_reasons
        else:
            status = SegmentationQualityGateStatus.CATALOG_READY
            reasons = []

        return SegmentationQualityGateReport(
            status=status,
            mask_is_valid=bool(mask_is_valid),
            mask_coverage_ratio=cov,
            border_leakage_ratio=leak,
            truncation_score=truncation_score,
            sharpness_score=sharpness_score,
            exposure_score=exposure_score,
            agreement_iou=iou_val,
            visible_area_ratio=area,
            reasons=reasons,
        )

    def evaluate_observation_decision(
        self,
        observation_id: int,
        detection_confidence: float,
        sharpness_score: float,
        exposure_score: float,
        truncation_score: float,
        visibility_score: float,
        segmentation_agreement_iou: Optional[float] = None,
        mask_is_valid: Optional[bool] = None,
    ) -> ObservationDecisionReport:
        """
        Evaluate a single product observation and determine whether to accept it,
        request another frame from the track, or flag poor segmentation.
        """
        t = self.thresholds
        reasons: List[str] = []
        request_another_frame = False
        flag_poor_seg = False

        if detection_confidence < t.min_detection_confidence:
            request_another_frame = True
            reasons.append(
                f"Low detection confidence ({detection_confidence:.2f} < {t.min_detection_confidence:.2f})"
            )

        if sharpness_score < t.min_sharpness_score:
            request_another_frame = True
            reasons.append(
                f"Motion blur / low sharpness ({sharpness_score:.2f} < {t.min_sharpness_score:.2f})"
            )

        if exposure_score < t.min_exposure_score:
            request_another_frame = True
            reasons.append(
                f"Poor exposure ({exposure_score:.2f} < {t.min_exposure_score:.2f})"
            )

        if truncation_score < t.min_truncation_score:
            request_another_frame = True
            reasons.append(
                f"Object truncated at frame border (non-truncation={truncation_score:.2f} < {t.min_truncation_score:.2f})"
            )

        if visibility_score < t.min_visibility_score:
            request_another_frame = True
            reasons.append(
                f"High estimated occlusion (visibility={visibility_score:.2f} < {t.min_visibility_score:.2f})"
            )

        if mask_is_valid is False:
            flag_poor_seg = True
            reasons.append("Segmentation mask failed coverage/border-leakage validity checks")

        if (
            segmentation_agreement_iou is not None
            and segmentation_agreement_iou < t.min_segmentation_agreement_iou
        ):
            flag_poor_seg = True
            reasons.append(
                f"Low segmentation agreement IoU between YOLOv8-seg and ResNet34-UNet "
                f"({segmentation_agreement_iou:.3f} < {t.min_segmentation_agreement_iou:.2f})"
            )

        if request_another_frame:
            decision = ObservationActionDecision.REQUEST_ANOTHER_FRAME
        elif flag_poor_seg:
            decision = ObservationActionDecision.FLAG_POOR_SEGMENTATION
        else:
            decision = ObservationActionDecision.ACCEPT_OBSERVATION

        telemetry = {
            "metric_type": "heuristic_stage_telemetry_not_calibrated_probability",
            "detection_confidence": round(detection_confidence, 4),
            "sharpness_score": round(sharpness_score, 4),
            "exposure_score": round(exposure_score, 4),
            "truncation_score": round(truncation_score, 4),
            "visibility_score": round(visibility_score, 4),
            "segmentation_agreement_iou": (
                round(segmentation_agreement_iou, 4)
                if segmentation_agreement_iou is not None
                else None
            ),
            "mask_is_valid": mask_is_valid,
        }

        return ObservationDecisionReport(
            observation_id=observation_id,
            decision=decision,
            request_another_frame=request_another_frame,
            flag_poor_segmentation=flag_poor_seg,
            needs_review=(request_another_frame or flag_poor_seg),
            reasons=reasons,
            stage_telemetry=telemetry,
        )

    def evaluate_product_record(
        self,
        observation_reports: List[ObservationDecisionReport],
        identity_confidence: float,
        needs_identity_review: bool,
        identity_review_reasons: List[str],
        mean_ocr_confidence: float,
        is_verified_identity: bool,
        has_attribute_conflicts: bool,
        attribute_conflict_reasons: List[str],
        track_observation_count: int,
        segmentation_gate: Optional[SegmentationQualityGateReport] = None,
    ) -> ProductQualityReport:
        """
        Aggregate observation, segmentation, identity, and OCR evidence to determine
        product review routing and diagnostic explanations.
        """
        t = self.thresholds
        review_reasons: List[str] = []

        # 1. Check observation & frame quality
        accepted_obs = [
            r
            for r in observation_reports
            if r.decision == ObservationActionDecision.ACCEPT_OBSERVATION
        ]
        request_additional_frame = len(accepted_obs) == 0 and any(
            r.request_another_frame for r in observation_reports
        )
        if request_additional_frame:
            obs_reasons = "; ".join(
                {reason for r in observation_reports for reason in r.reasons if "segmentation" not in reason.lower()}
            )
            review_reasons.append(
                f"All representative frames had frame-quality warnings ({obs_reasons})"
            )

        # 2. Check segmentation quality across representative observations
        seg_ious = [
            float(r.stage_telemetry["segmentation_agreement_iou"])
            for r in observation_reports
            if r.stage_telemetry.get("segmentation_agreement_iou") is not None
        ]
        best_seg_iou = max(seg_ious) if seg_ious else 0.0
        poor_seg_flagged = (all(r.flag_poor_segmentation for r in observation_reports) if observation_reports else True) or (
            segmentation_gate is not None
            and segmentation_gate.status == SegmentationQualityGateStatus.EXTRACTION_FAILED
        )
        if poor_seg_flagged:
            review_reasons.append(
                f"Uncertain foreground segmentation across representative frames "
                f"(best mask agreement IoU={best_seg_iou:.3f} < {t.min_segmentation_agreement_iou:.2f})"
            )
        if segmentation_gate is not None and segmentation_gate.reasons:
            for g_reason in segmentation_gate.reasons:
                if g_reason not in review_reasons:
                    review_reasons.append(g_reason)

        # 3. Check product identity confidence & duplicate ambiguity
        uncertain_identity = bool(
            needs_identity_review or identity_confidence < t.min_identity_confidence
        )
        if needs_identity_review:
            review_reasons.extend(identity_review_reasons)
        if identity_confidence < t.min_identity_confidence:
            review_reasons.append(
                f"Low intra-product identity cohesion ({identity_confidence:.2f} < {t.min_identity_confidence:.2f})"
            )

        # 4. Check OCR / attribute conflicts
        if has_attribute_conflicts:
            review_reasons.extend(attribute_conflict_reasons)

        # 5. Check whether product identity is verified (brand/barcode vs coarse COCO category only)
        unverified_identity_flagged = not is_verified_identity
        if unverified_identity_flagged and t.require_verified_identity_for_auto_approval:
            review_reasons.append(
                "Coarse detector category only: brand and barcode are 'unknown' (human verification required)"
            )

        # Tracking stability score (rewards multi-frame tracks >= 3 observations)
        track_stability = float(np.clip(track_observation_count / 5.0, 0.2, 1.0))
        det_confs = [
            float(r.stage_telemetry.get("detection_confidence", 0.0)) for r in observation_reports
        ]
        mean_det_conf = float(np.mean(det_confs)) if det_confs else 0.0

        # Heuristic composite index (explicitly documented as non-probability telemetry)
        overall_index = float(
            np.clip(
                0.25 * mean_det_conf
                + 0.25 * best_seg_iou
                + 0.25 * identity_confidence
                + 0.15 * track_stability
                + 0.10 * (mean_ocr_confidence if mean_ocr_confidence > 0 else 0.5),
                0.0,
                1.0,
            )
        )

        gate_status_str = (
            segmentation_gate.status.value
            if segmentation_gate is not None
            else (
                SegmentationQualityGateStatus.NEEDS_REVIEW.value
                if poor_seg_flagged or request_additional_frame
                else SegmentationQualityGateStatus.CATALOG_READY.value
            )
        )

        needs_human_review = bool(
            request_additional_frame
            or poor_seg_flagged
            or uncertain_identity
            or has_attribute_conflicts
            or gate_status_str != SegmentationQualityGateStatus.CATALOG_READY.value
            or (unverified_identity_flagged and t.require_verified_identity_for_auto_approval)
        )

        review_status = (
            ReviewStatus.NEEDS_REVIEW if needs_human_review else ReviewStatus.PENDING_REVIEW
        )

        telemetry_summary = {
            "epistemic_notice": (
                "Stage scores are heuristic quality and cross-model consistency indicators, "
                "not calibrated probabilities of ground-truth accuracy."
            ),
            "resnet34_unet_recorded_val_iou": 0.6299,
            "quality_gate_status": gate_status_str,
            "quality_gate": segmentation_gate.to_dict() if segmentation_gate is not None else None,
            "mean_detection_confidence": round(mean_det_conf, 4),
            "track_observation_count": track_observation_count,
            "track_stability_score": round(track_stability, 4),
            "best_segmentation_agreement_iou": round(best_seg_iou, 4),
            "identity_confidence": round(identity_confidence, 4),
            "mean_ocr_confidence": round(mean_ocr_confidence, 4),
            "overall_quality_index": round(overall_index, 4),
            "flags": {
                "request_additional_frame": request_additional_frame,
                "poor_segmentation_flagged": poor_seg_flagged,
                "uncertain_identity_flagged": uncertain_identity,
                "conflicting_ocr_attributes_flagged": has_attribute_conflicts,
                "unverified_identity_flagged": unverified_identity_flagged,
            },
            "review_reasons": review_reasons,
        }

        return ProductQualityReport(
            review_status=review_status,
            needs_human_review=needs_human_review,
            request_additional_frame=request_additional_frame,
            poor_segmentation_flagged=poor_seg_flagged,
            uncertain_identity_flagged=uncertain_identity,
            conflicting_ocr_attributes_flagged=has_attribute_conflicts,
            unverified_identity_flagged=unverified_identity_flagged,
            overall_quality_index=round(overall_index, 4),
            segmentation_quality_score=round(best_seg_iou, 4),
            identity_confidence=round(identity_confidence, 4),
            ocr_confidence=round(mean_ocr_confidence, 4),
            review_reasons=review_reasons,
            telemetry_summary=telemetry_summary,
        )
