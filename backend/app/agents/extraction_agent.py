"""
Stateful, Evidence-Driven Product Extraction Agent (`backend/app/agents/extraction_agent.py`).

Implements a controlled finite-state orchestration loop that inspects each product's
observations, quality metrics, segmentation agreement, OCR evidence, attribute conflicts,
and duplicate candidates, dynamically selects and executes real tools from existing services,
observes the updated state, and converges to an explicit terminal state:
- `ACCEPTED_BY_AGENT` (`ReviewStatus.APPROVED`, `approval_source="AUTO_AGENT"`)
- `ESCALATED_TO_HUMAN_REVIEW` (`ReviewStatus.NEEDS_REVIEW`, `approval_source="NONE"`)
- `FAILED_ESCALATED` (`ReviewStatus.NEEDS_REVIEW`, `approval_source="NONE"`)

Safety & Control Guarantees:
- Bounded step loop (`max_steps_per_product`) and per-tool retry limits (`max_retries_per_tool`).
- Per-product wall-clock timeout (`timeout_sec`).
- Idempotent tool tracking (`executed_tool_keys`) preventing infinite retry loops.
- Persistent step-by-step audit trail in `agent_execution_logs`.
- Safe failure recovery routing to human review when tools fail repeatedly.
"""

from dataclasses import dataclass, field
import enum
import hashlib
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models.entities import (
    AgentExecutionLog,
    AssetType,
    DuplicateCandidate,
    OCRResultRecord,
    Product,
    ProductAsset,
    ProductAttributeRecord,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.identity_engine import ProductIdentityEngine
from backend.app.services.quality_engine import QualityAndReliabilityEngine, QualityThresholds
from backend.app.services.understanding_engine import (
    OCRDetectionItem,
    ProductUnderstandingEngine,
)
from backend.app.services.yolo_service import DetectionInstance

logger = logging.getLogger(__name__)


class AgentState(str, enum.Enum):
    INSPECTING = "INSPECTING"
    SELECTING_ALTERNATIVE_FRAME = "SELECTING_ALTERNATIVE_FRAME"
    RETRYING_SEGMENTATION = "RETRYING_SEGMENTATION"
    RETRYING_OCR = "RETRYING_OCR"
    RECHECKING_IDENTITY = "RECHECKING_IDENTITY"
    FLAGGING_CONFLICTS = "FLAGGING_CONFLICTS"
    ACCEPTED_BY_AGENT = "ACCEPTED_BY_AGENT"
    ESCALATED_TO_HUMAN_REVIEW = "ESCALATED_TO_HUMAN_REVIEW"
    FAILED_ESCALATED = "FAILED_ESCALATED"


TERMINAL_STATES: Set[AgentState] = {
    AgentState.ACCEPTED_BY_AGENT,
    AgentState.ESCALATED_TO_HUMAN_REVIEW,
    AgentState.FAILED_ESCALATED,
}


@dataclass
class AgentPolicyConfig:
    max_steps_per_product: int = settings.agent_max_steps_per_product
    max_retries_per_tool: int = settings.agent_max_retries_per_tool
    timeout_sec: float = settings.agent_product_timeout_sec
    min_sharpness: float = 0.25
    min_exposure: float = 0.30
    min_truncation: float = 0.45
    min_visibility: float = 0.50
    min_seg_agreement_iou: float = 0.55
    min_identity_confidence: float = 0.70
    min_ocr_confidence: float = 0.45


@dataclass
class AgentProductSummary:
    product_id: int
    terminal_state: str
    review_status: str
    approval_source: str
    steps_executed: int
    actions_taken: List[str]
    escalation_reasons: List[str]
    duration_ms: float


class ProductExtractionAgent:
    """
    Controlled stateful agent orchestrating vision, OCR, segmentation, identity,
    and quality-review tools per product record.
    """

    AGENT_IDENTITY_NAME = "visionextract_agent_v1"

    def __init__(
        self,
        segmentation_service: Optional[HybridSegmentationService] = None,
        understanding_engine: Optional[ProductUnderstandingEngine] = None,
        identity_engine: Optional[ProductIdentityEngine] = None,
        quality_engine: Optional[QualityAndReliabilityEngine] = None,
        policy: Optional[AgentPolicyConfig] = None,
    ):
        self.segmentation_service = segmentation_service
        self.understanding_engine = understanding_engine
        self.identity_engine = identity_engine
        self.quality_engine = quality_engine or QualityAndReliabilityEngine()
        self.policy = policy or AgentPolicyConfig()

    def _get_segmentation_service(self) -> HybridSegmentationService:
        if self.segmentation_service is None:
            self.segmentation_service = HybridSegmentationService()
        return self.segmentation_service

    def _get_understanding_engine(self) -> ProductUnderstandingEngine:
        if self.understanding_engine is None:
            self.understanding_engine = ProductUnderstandingEngine()
        return self.understanding_engine

    def _get_identity_engine(self) -> ProductIdentityEngine:
        if self.identity_engine is None:
            self.identity_engine = ProductIdentityEngine(
                unet_pipeline=self._get_segmentation_service().unet_pipeline
            )
        return self.identity_engine

    # ------------------------------------------------------------------
    # Evidence Inspection Helper
    # ------------------------------------------------------------------
    def _inspect_product_evidence(self, db: Session, product: Product) -> Dict[str, Any]:
        observations = list(
            db.scalars(
                select(ProductObservation)
                .where(ProductObservation.product_id == product.id)
                .order_by(ProductObservation.quality_score.desc())
            ).all()
        )
        rep_obs = next(
            (o for o in observations if o.id == product.representative_observation_id),
            None,
        )
        if rep_obs is None and observations:
            rep_obs = next((o for o in observations if o.is_representative_frame), observations[0])

        attrs = list(
            db.scalars(
                select(ProductAttributeRecord).where(
                    ProductAttributeRecord.product_id == product.id
                )
            ).all()
        )
        ocr_records = list(
            db.scalars(
                select(OCRResultRecord).where(OCRResultRecord.product_id == product.id)
            ).all()
        )
        ambiguous_dups = list(
            db.scalars(
                select(DuplicateCandidate).where(
                    ((DuplicateCandidate.product_a_id == product.id) | (DuplicateCandidate.product_b_id == product.id)),
                    DuplicateCandidate.decision == "AMBIGUOUS_NEEDS_REVIEW",
                    DuplicateCandidate.resolution_action.is_(None),
                )
            ).all()
        )

        # Evaluate current representative observation frame quality
        frame_quality_ok = False
        seg_ok = False
        if rep_obs is not None:
            p = self.policy
            frame_quality_ok = (
                rep_obs.sharpness_score >= p.min_sharpness
                and rep_obs.exposure_score >= p.min_exposure
                and rep_obs.truncation_score >= p.min_truncation
                and rep_obs.visibility_score >= p.min_visibility
            )
            seg_iou = rep_obs.segmentation_iou_agreement or 0.0
            seg_ok = (
                (rep_obs.mask_is_valid is True)
                and (seg_iou >= p.min_seg_agreement_iou)
            )

        # Alternative candidate observations for frame/OCR retry
        alt_sharp_obs = [
            o
            for o in observations
            if rep_obs is None or o.id != rep_obs.id
        ]
        good_alt_frame = next(
            (
                o
                for o in alt_sharp_obs
                if o.sharpness_score >= self.policy.min_sharpness
                and o.exposure_score >= self.policy.min_exposure
                and o.truncation_score >= self.policy.min_truncation
                and o.visibility_score >= self.policy.min_visibility
            ),
            None,
        )

        conflicting_attrs = [a for a in attrs if a.has_conflict]
        has_ocr = len(ocr_records) > 0 and product.ocr_confidence >= self.policy.min_ocr_confidence

        return {
            "product": product,
            "observations": observations,
            "rep_obs": rep_obs,
            "good_alt_frame": good_alt_frame,
            "alt_observations": alt_sharp_obs,
            "attributes": attrs,
            "ocr_records": ocr_records,
            "ambiguous_dups": ambiguous_dups,
            "conflicting_attrs": conflicting_attrs,
            "frame_quality_ok": frame_quality_ok,
            "seg_ok": seg_ok,
            "has_ocr": has_ocr,
            "snapshot": {
                "product_id": product.id,
                "rep_obs_id": rep_obs.id if rep_obs else None,
                "num_observations": len(observations),
                "frame_quality_ok": frame_quality_ok,
                "rep_sharpness": rep_obs.sharpness_score if rep_obs else 0.0,
                "rep_visibility": rep_obs.visibility_score if rep_obs else 0.0,
                "seg_ok": seg_ok,
                "rep_seg_iou": rep_obs.segmentation_iou_agreement if rep_obs else None,
                "rep_mask_valid": rep_obs.mask_is_valid if rep_obs else None,
                "has_ocr": has_ocr,
                "ocr_confidence": product.ocr_confidence,
                "is_verified_identity": product.is_verified_identity,
                "identity_confidence": product.identity_confidence,
                "ambiguous_duplicates": len(ambiguous_dups),
                "conflicting_attributes": [a.attribute_name for a in conflicting_attrs],
            },
        }

    # ------------------------------------------------------------------
    # Tool Implementations (Idempotent, DB-backed, Real Services)
    # ------------------------------------------------------------------
    def _tool_select_alternative_frame(
        self, db: Session, ev: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Switch representative frame to the highest-quality observation and extract RGBA cutout if needed."""
        product: Product = ev["product"]
        old_rep: Optional[ProductObservation] = ev["rep_obs"]
        alt_obs: Optional[ProductObservation] = ev["good_alt_frame"]

        if alt_obs is None:
            return {"changed": False, "reason": "No higher-quality alternative observation available in track"}

        # Ensure alternative observation has an extracted crop/RGBA asset (read from video if missing)
        if not alt_obs.rgba_asset_path or not Path(alt_obs.rgba_asset_path).exists():
            job = db.get(VideoJob, alt_obs.video_job_id)
            if job is None or not Path(job.file_path).exists():
                return {"changed": False, "reason": "Source video unavailable to extract alternative frame"}

            cap = cv2.VideoCapture(job.file_path)
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, alt_obs.frame_index)
                ok, frame_bgr = cap.read()
            finally:
                cap.release()

            if not ok or frame_bgr is None:
                return {"changed": False, "reason": f"Failed to decode frame {alt_obs.frame_index}"}

            seg_svc = self._get_segmentation_service()
            det = DetectionInstance(
                detection_index=0,
                class_id=alt_obs.coco_class_id or 0,
                class_name=alt_obs.coco_class_name,
                is_coco_product_candidate=alt_obs.is_coco_product_candidate,
                confidence=alt_obs.detection_confidence,
                bbox_xyxy=(alt_obs.bbox_x1, alt_obs.bbox_y1, alt_obs.bbox_x2, alt_obs.bbox_y2),
                bbox_xywh=(
                    alt_obs.bbox_x1,
                    alt_obs.bbox_y1,
                    alt_obs.bbox_x2 - alt_obs.bbox_x1,
                    alt_obs.bbox_y2 - alt_obs.bbox_y1,
                ),
                area_ratio=alt_obs.visible_area_ratio,
                instance_mask=np.ones(frame_bgr.shape[:2], dtype=np.uint8),
                track_id=alt_obs.track_id,
                frame_index=alt_obs.frame_index,
                timestamp_sec=alt_obs.timestamp_sec,
            )
            seg_out = seg_svc.extract_and_segment_observation(
                frame_bgr=frame_bgr,
                detection=det,
                job_id=job.id,
                observation_id=alt_obs.id,
            )
            alt_obs.source_frame_path = seg_out.source_frame_path
            alt_obs.original_crop_path = seg_out.original_crop_path
            alt_obs.segmentation_mask_path = seg_out.segmentation_mask_path
            alt_obs.rgba_asset_path = seg_out.rgba_asset_path
            alt_obs.segmentation_iou_agreement = seg_out.agreement_iou
            alt_obs.mask_coverage_ratio = seg_out.selected_mask_coverage
            alt_obs.mask_is_valid = seg_out.mask_is_valid
            alt_obs.segmentation_model_used = seg_out.segmentation_model_used

            # Idempotent asset registration (update or insert)
            existing_rgba = db.scalar(
                select(ProductAsset).where(
                    ProductAsset.observation_id == alt_obs.id,
                    ProductAsset.asset_type == AssetType.RGBA_CUTOUT,
                )
            )
            if existing_rgba is None:
                db.add(
                    ProductAsset(
                        product_id=product.id,
                        observation_id=alt_obs.id,
                        video_job_id=job.id,
                        asset_type=AssetType.RGBA_CUTOUT,
                        file_path=seg_out.rgba_asset_path,
                        width=seg_out.width,
                        height=seg_out.height,
                        channels=4,
                        has_alpha_channel=True,
                        file_size_bytes=seg_out.rgba_file_size_bytes,
                        sha256_hash=seg_out.rgba_sha256,
                        quality_score=alt_obs.quality_score,
                        is_primary=True,
                        source_timestamp_sec=alt_obs.timestamp_sec,
                    )
                )

        if old_rep is not None:
            old_rep.is_representative_frame = False
            for a in old_rep.assets:
                a.is_primary = False

        alt_obs.is_representative_frame = True
        for a in alt_obs.assets:
            if a.asset_type == AssetType.RGBA_CUTOUT:
                a.is_primary = True
        product.representative_observation_id = alt_obs.id
        product.representative_image_path = alt_obs.rgba_asset_path or alt_obs.original_crop_path
        if alt_obs.segmentation_iou_agreement is not None:
            product.segmentation_quality_score = alt_obs.segmentation_iou_agreement
        db.commit()

        return {
            "changed": True,
            "previous_obs_id": old_rep.id if old_rep else None,
            "new_obs_id": alt_obs.id,
            "new_sharpness": alt_obs.sharpness_score,
            "new_quality_score": alt_obs.quality_score,
        }

    def _tool_retry_segmentation(
        self, db: Session, ev: Dict[str, Any], retry_idx: int
    ) -> Dict[str, Any]:
        """
        Retry segmentation on the representative crop at higher resolution (384px / 512px).
        Never overwrites an existing valid/fallback asset with a degenerate (0% coverage) mask.
        Recomputes cross-check IoU against the prior saved mask and refreshes quality gate state.
        """
        product: Product = ev["product"]
        rep_obs: Optional[ProductObservation] = ev["rep_obs"]
        if rep_obs is None or not rep_obs.original_crop_path or not Path(rep_obs.original_crop_path).exists():
            return {"improved": False, "mask_is_valid": False, "reason": "Original crop missing for segmentation retry"}

        crop_bgr = cv2.imread(rep_obs.original_crop_path)
        if crop_bgr is None or crop_bgr.size == 0:
            return {"improved": False, "mask_is_valid": False, "reason": "Could not read original crop"}

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        seg_svc = self._get_segmentation_service()
        target_size = 384 if retry_idx == 0 else 512
        prior_was_retry = "retry" in (rep_obs.segmentation_model_used or "").lower()
        prior_mask_path = (
            Path(rep_obs.segmentation_mask_path)
            if (not prior_was_retry)
            and rep_obs.segmentation_mask_path
            and Path(rep_obs.segmentation_mask_path).exists()
            else None
        )

        retry_res = seg_svc.retry_roi_segmentation(
            crop_rgb=crop_rgb,
            target_size=target_size,
            prior_mask_path=prior_mask_path,
        )
        unet_mask = retry_res["unet_mask"]
        val_report = retry_res["val_report"]
        recomputed_iou = retry_res["recomputed_iou"]
        usable_retry = bool(retry_res["usable_retry"])
        prev_iou = float(rep_obs.segmentation_iou_agreement or 0.0)

        has_existing_rgba = bool(rep_obs.rgba_asset_path and Path(rep_obs.rgba_asset_path).exists())
        preserved_prior_asset = False
        if not usable_retry and has_existing_rgba:
            # Never clobber existing fallback/prior asset with a degenerate 0%-coverage retry mask
            preserved_prior_asset = True
            rep_obs.mask_is_valid = False
            db.commit()
            return {
                "improved": False,
                "preserved_prior_asset": True,
                "retried_resolution": target_size,
                "mask_is_valid": val_report.is_valid,
                "coverage_ratio": val_report.coverage_ratio,
                "border_leakage_ratio": val_report.border_leakage_ratio,
                "previous_agreement_iou": prev_iou,
                "recomputed_iou": recomputed_iou,
            }

        # Never replace an existing valid higher-quality mask with a worse retry mask
        if has_existing_rgba:
            prior_arr: Optional[np.ndarray] = None
            if rep_obs.segmentation_mask_path and Path(rep_obs.segmentation_mask_path).exists():
                raw_pm = cv2.imread(rep_obs.segmentation_mask_path, cv2.IMREAD_GRAYSCALE)
                if raw_pm is not None and raw_pm.size > 0:
                    prior_arr = raw_pm.astype(np.float32) / 255.0
            elif rep_obs.rgba_asset_path and Path(rep_obs.rgba_asset_path).exists():
                raw_rgba = cv2.imread(rep_obs.rgba_asset_path, cv2.IMREAD_UNCHANGED)
                if raw_rgba is not None and raw_rgba.ndim >= 3 and raw_rgba.shape[2] == 4:
                    prior_arr = raw_rgba[:, :, 3].astype(np.float32) / 255.0

            if prior_arr is not None:
                prior_val = seg_svc.evaluate_mask_validity(prior_arr)
                if prior_val.is_valid:
                    if (
                        settings.enable_v3_reconciliation
                        and (rep_obs.segmentation_model_used or "") in ("yolo11_seg_guided", "sam2.1_b_refined")
                    ):
                        rep_obs.mask_is_valid = True
                        db.commit()
                        return {
                            "improved": False,
                            "preserved_prior_asset": True,
                            "retained_higher_quality_mask": True,
                            "retried_resolution": target_size,
                            "mask_is_valid": True,
                            "prior_border_leak": prior_val.border_leakage_ratio,
                            "retry_border_leak": val_report.border_leakage_ratio,
                            "previous_agreement_iou": prev_iou,
                            "recomputed_iou": recomputed_iou,
                        }

                    def _mask_rank(v: Any) -> float:
                        cov_bal = max(0.0, 1.0 - abs(v.coverage_ratio - 0.55) / 0.55)
                        return 0.45 * (1.0 - v.border_leakage_ratio) + 0.35 * v.largest_component_ratio + 0.20 * cov_bal

                    if (
                        not val_report.is_valid
                        or val_report.border_leakage_ratio > prior_val.border_leakage_ratio + 0.06
                        or val_report.largest_component_ratio < prior_val.largest_component_ratio - 0.10
                        or _mask_rank(val_report) < _mask_rank(prior_val)
                    ):
                        rep_obs.mask_is_valid = True
                        db.commit()
                        return {
                            "improved": False,
                            "preserved_prior_asset": True,
                            "retained_higher_quality_mask": True,
                            "retried_resolution": target_size,
                            "mask_is_valid": True,
                            "prior_border_leak": prior_val.border_leakage_ratio,
                            "retry_border_leak": val_report.border_leakage_ratio,
                            "previous_agreement_iou": prev_iou,
                            "recomputed_iou": recomputed_iou,
                        }

        new_rgba = seg_svc.unet_pipeline.create_rgba_cutout(crop_rgb, unet_mask)

        out_rgba_path = Path(
            rep_obs.rgba_asset_path
            or (settings.storage_dir / "cutouts_rgba" / f"job{product.primary_video_job_id}_obs{rep_obs.id}_retry_rgba.png")
        )
        out_rgba_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(new_rgba, mode="RGBA").save(str(out_rgba_path))

        out_mask_path = Path(
            rep_obs.segmentation_mask_path
            or (settings.storage_dir / "masks" / f"job{product.primary_video_job_id}_obs{rep_obs.id}_retry_mask.png")
        )
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(out_mask_path),
            np.clip(np.round(unet_mask * 255.0), 0, 255).astype(np.uint8),
        )

        rep_obs.mask_is_valid = val_report.is_valid
        rep_obs.mask_coverage_ratio = val_report.coverage_ratio
        if recomputed_iou is not None and not prior_was_retry and recomputed_iou > prev_iou:
            rep_obs.segmentation_iou_agreement = recomputed_iou
            product.segmentation_quality_score = recomputed_iou
        rep_obs.segmentation_model_used = f"resnet34_unet_{target_size}px_retry"
        rep_obs.rgba_asset_path = str(out_rgba_path)
        rep_obs.segmentation_mask_path = str(out_mask_path)

        # Update existing RGBA and MASK ProductAsset metadata in place
        rgba_asset = db.scalar(
            select(ProductAsset).where(
                ProductAsset.observation_id == rep_obs.id,
                ProductAsset.asset_type == AssetType.RGBA_CUTOUT,
            )
        )
        if rgba_asset is not None:
            raw_bytes = out_rgba_path.read_bytes()
            rgba_asset.file_size_bytes = len(raw_bytes)
            rgba_asset.sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

        mask_asset = db.scalar(
            select(ProductAsset).where(
                ProductAsset.observation_id == rep_obs.id,
                ProductAsset.asset_type == AssetType.SEGMENTATION_MASK,
            )
        )
        if mask_asset is not None:
            mask_asset.file_size_bytes = out_mask_path.stat().st_size

        # Refresh product segmentation quality gate in quality_summary_json
        gate_report = self.quality_engine.evaluate_segmentation_quality_gate(
            mask_is_valid=rep_obs.mask_is_valid,
            mask_coverage_ratio=rep_obs.mask_coverage_ratio,
            border_leakage_ratio=val_report.border_leakage_ratio,
            truncation_score=rep_obs.truncation_score,
            sharpness_score=rep_obs.sharpness_score,
            exposure_score=rep_obs.exposure_score,
            visibility_score=rep_obs.visibility_score,
            agreement_iou=rep_obs.segmentation_iou_agreement,
            visible_area_ratio=rep_obs.visible_area_ratio,
            min_crop_dim_px=min(crop_bgr.shape[0], crop_bgr.shape[1]),
        )
        summary_dict = dict(product.quality_summary_json or {})
        summary_dict["quality_gate_status"] = gate_report.status.value
        summary_dict["quality_gate"] = gate_report.to_dict()
        product.quality_summary_json = summary_dict

        db.commit()
        return {
            "improved": bool(usable_retry and (recomputed_iou or 0.0) >= prev_iou),
            "preserved_prior_asset": preserved_prior_asset,
            "retried_resolution": target_size,
            "mask_is_valid": val_report.is_valid,
            "coverage_ratio": val_report.coverage_ratio,
            "border_leakage_ratio": val_report.border_leakage_ratio,
            "previous_agreement_iou": prev_iou,
            "recomputed_iou": recomputed_iou,
            "quality_gate_status": gate_report.status.value,
        }

    def _tool_rerun_ocr_on_alternative_observation(
        self, db: Session, ev: Dict[str, Any], target_obs: ProductObservation
    ) -> Dict[str, Any]:
        """Run EasyOCR on an alternative observation crop and refresh product attributes."""
        product: Product = ev["product"]
        und_eng = self._get_understanding_engine()

        crop_path = target_obs.original_crop_path or target_obs.rgba_asset_path
        if not crop_path or not Path(crop_path).exists():
            job = db.get(VideoJob, target_obs.video_job_id)
            if job is None or not Path(job.file_path).exists():
                return {"ocr_found": 0, "reason": "No crop or video frame available for OCR"}

            cap = cv2.VideoCapture(job.file_path)
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_obs.frame_index)
                ok, frame_bgr = cap.read()
            finally:
                cap.release()
            if not ok or frame_bgr is None:
                return {"ocr_found": 0, "reason": "Failed decoding video frame for OCR"}

            h_f, w_f = frame_bgr.shape[:2]
            x1 = max(0, int(target_obs.bbox_x1))
            y1 = max(0, int(target_obs.bbox_y1))
            x2 = min(w_f, int(target_obs.bbox_x2))
            y2 = min(h_f, int(target_obs.bbox_y2))
            crop_img = frame_bgr[y1:y2, x1:x2]
            saved_crop = (
                settings.storage_dir
                / "crops"
                / f"job{job.id}_obs{target_obs.id}_ocr_crop.png"
            )
            saved_crop.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(saved_crop), crop_img)
            target_obs.original_crop_path = str(saved_crop)
            crop_path = str(saved_crop)

        new_items = und_eng.run_ocr_on_crop(
            crop_path,
            source_observation_id=target_obs.id,
            source_timestamp_sec=target_obs.timestamp_sec,
        )
        if not new_items:
            return {"ocr_found": 0, "observation_id": target_obs.id}

        # Persist non-duplicate OCR records
        existing_texts = {
            r.normalized_text
            for r in db.scalars(
                select(OCRResultRecord).where(OCRResultRecord.observation_id == target_obs.id)
            ).all()
        }
        added = 0
        for item in new_items:
            if item.normalized_text in existing_texts:
                continue
            db.add(
                OCRResultRecord(
                    observation_id=target_obs.id,
                    product_id=product.id,
                    raw_text=item.raw_text,
                    normalized_text=item.normalized_text,
                    confidence=item.confidence,
                    bbox_polygon_json=item.bbox_polygon,
                    is_barcode=item.is_barcode,
                    source_timestamp_sec=target_obs.timestamp_sec,
                )
            )
            added += 1

        target_obs.ocr_raw_text = " | ".join(i.raw_text for i in new_items)
        target_obs.ocr_confidence = round(float(np.mean([i.confidence for i in new_items])), 4)
        db.flush()

        # Re-run product understanding across all OCR records now attached to the product
        all_ocr_rows = list(
            db.scalars(
                select(OCRResultRecord).where(OCRResultRecord.product_id == product.id)
            ).all()
        )
        precomputed_ocr = [
            OCRDetectionItem(
                raw_text=r.raw_text,
                normalized_text=r.normalized_text,
                confidence=r.confidence,
                bbox_polygon=r.bbox_polygon_json,
                source_observation_id=r.observation_id,
                source_timestamp_sec=r.source_timestamp_sec,
                is_barcode=r.is_barcode,
            )
            for r in all_ocr_rows
        ]
        und_res = und_eng.extract_product_understanding(
            detected_category=product.category,
            observation_inputs=[
                {
                    "observation_id": target_obs.id,
                    "timestamp_sec": target_obs.timestamp_sec,
                    "crop_image": crop_path,
                    "rgba_image": target_obs.rgba_asset_path or crop_path,
                    "detection_confidence": target_obs.detection_confidence,
                    "precomputed_ocr": precomputed_ocr,
                }
            ],
        )
        product.brand = und_res.brand_candidate
        product.size_or_weight = und_res.quantity_or_weight
        product.variant = und_res.variant_candidate
        product.barcode_value = und_res.barcode_or_qr
        product.canonical_name = und_res.product_name_candidate
        product.description = und_res.grounded_description
        product.is_verified_identity = und_res.is_verified_identity
        product.ocr_confidence = und_res.mean_ocr_confidence
        if und_res.packaging_text != "unknown":
            product.detected_text_summary = und_res.packaging_text

        # Refresh ProductAttributeRecord rows idempotently
        for attr_name, attr_val in und_res.attributes.items():
            existing_attr = db.scalar(
                select(ProductAttributeRecord).where(
                    ProductAttributeRecord.product_id == product.id,
                    ProductAttributeRecord.attribute_name == attr_name,
                )
            )
            if existing_attr is not None:
                existing_attr.attribute_value = attr_val.attribute_value
                existing_attr.is_known = attr_val.is_known
                existing_attr.is_verified_identity = attr_val.is_verified_identity
                existing_attr.confidence_score = attr_val.confidence_score
                existing_attr.evidence_text = attr_val.evidence_text
                existing_attr.has_conflict = attr_val.has_conflict
                existing_attr.conflict_details_json = attr_val.conflict_details
            else:
                db.add(
                    ProductAttributeRecord(
                        product_id=product.id,
                        source_observation_id=attr_val.source_observation_id,
                        attribute_name=attr_val.attribute_name,
                        attribute_value=attr_val.attribute_value,
                        is_known=attr_val.is_known,
                        is_verified_identity=attr_val.is_verified_identity,
                        confidence_score=attr_val.confidence_score,
                        extraction_method=attr_val.extraction_method,
                        evidence_text=attr_val.evidence_text,
                        source_timestamp_sec=attr_val.source_timestamp_sec,
                        has_conflict=attr_val.has_conflict,
                        conflict_details_json=attr_val.conflict_details,
                    )
                )

        db.commit()
        return {
            "ocr_found": len(new_items),
            "ocr_rows_added": added,
            "new_ocr_confidence": product.ocr_confidence,
            "brand_candidate": product.brand,
            "is_verified_identity": product.is_verified_identity,
            "has_conflicts": und_res.has_attribute_conflicts,
        }

    def _tool_reevaluate_identity(self, db: Session, ev: Dict[str, Any]) -> Dict[str, Any]:
        """Re-evaluate product identity against other products in the same video job."""
        product: Product = ev["product"]
        if not product.visual_embedding_json:
            return {"rechecked": False, "reason": "No visual embedding present on product"}

        id_eng = self._get_identity_engine()
        vec_a = np.array(product.visual_embedding_json, dtype=np.float32)

        peers = list(
            db.scalars(
                select(Product).where(
                    Product.primary_video_job_id == product.primary_video_job_id,
                    Product.id != product.id,
                    Product.is_archived.is_(False),
                )
            ).all()
        )
        best_sim = 0.0
        best_peer_id: Optional[int] = None
        for peer in peers:
            if not peer.visual_embedding_json:
                continue
            vec_b = np.array(peer.visual_embedding_json, dtype=np.float32)
            sim = id_eng.cosine_similarity(vec_a, vec_b)
            if sim > best_sim:
                best_sim = sim
                best_peer_id = peer.id

        return {
            "rechecked": True,
            "peers_checked": len(peers),
            "highest_peer_embedding_similarity": round(best_sim, 4),
            "closest_peer_product_id": best_peer_id,
            "unresolved_ambiguous_duplicates": len(ev["ambiguous_dups"]),
        }

    def _tool_flag_conflicts(self, db: Session, ev: Dict[str, Any]) -> Dict[str, Any]:
        """Record conflicting attributes in product review diagnostics."""
        product: Product = ev["product"]
        conflicts = [
            f"{a.attribute_name}: {a.conflict_details_json or a.attribute_value}"
            for a in ev["conflicting_attrs"]
        ]
        if conflicts:
            existing = product.review_reason or ""
            msg = "Conflicting attributes flagged by agent: " + "; ".join(conflicts)
            if msg not in existing:
                product.review_reason = f"{existing}; {msg}".strip("; ")
            db.commit()
        return {"flagged_count": len(conflicts), "conflicts": conflicts}

    # ------------------------------------------------------------------
    # Stateful Orchestration Loop per Product
    # ------------------------------------------------------------------
    def process_product(self, db: Session, product: Product) -> AgentProductSummary:
        """
        Execute the controlled stateful agent loop for a single Product record.
        """
        t_start = time.perf_counter()
        state = AgentState.INSPECTING
        step_index = 0
        actions_taken: List[str] = []
        executed_tool_keys: Set[Tuple[str, Any]] = set()
        tool_retry_counts: Dict[str, int] = {}
        escalation_reasons: List[str] = []

        def log_step(
            s_before: AgentState,
            s_after: AgentState,
            action: str,
            tool: str,
            tool_in: Dict[str, Any],
            tool_out: Dict[str, Any],
            reason: str,
            snapshot: Dict[str, Any],
            retry_num: int,
            succeeded: bool,
            err_msg: Optional[str],
            step_t0: float,
        ) -> None:
            db.add(
                AgentExecutionLog(
                    video_job_id=product.primary_video_job_id or 0,
                    product_id=product.id,
                    step_index=step_index,
                    state_before=s_before.value,
                    state_after=s_after.value,
                    selected_action=action,
                    tool_name=tool,
                    tool_input_json=tool_in,
                    tool_output_json=tool_out,
                    decision_reason=reason,
                    evidence_snapshot_json=snapshot,
                    retry_number=retry_num,
                    succeeded=succeeded,
                    error_message=err_msg,
                    duration_ms=round((time.perf_counter() - step_t0) * 1000.0, 2),
                )
            )
            db.commit()

        while state not in TERMINAL_STATES:
            elapsed_sec = time.perf_counter() - t_start
            if elapsed_sec > self.policy.timeout_sec:
                ev = self._inspect_product_evidence(db, product)
                step_index += 1
                reason = f"Product agent timeout exceeded ({elapsed_sec:.2f}s > {self.policy.timeout_sec:.1f}s)"
                escalation_reasons.append(reason)
                product.review_status = ReviewStatus.NEEDS_REVIEW
                product.approval_source = "NONE"
                product.review_reason = "; ".join(sorted(set(escalation_reasons)))
                db.commit()
                log_step(
                    state,
                    AgentState.FAILED_ESCALATED,
                    "escalate_timeout",
                    "escalate_for_review",
                    {"timeout_sec": self.policy.timeout_sec},
                    {"review_status": ReviewStatus.NEEDS_REVIEW.value},
                    reason,
                    ev["snapshot"],
                    0,
                    False,
                    reason,
                    time.perf_counter(),
                )
                state = AgentState.FAILED_ESCALATED
                actions_taken.append("escalate_timeout")
                break

            if step_index >= self.policy.max_steps_per_product:
                ev = self._inspect_product_evidence(db, product)
                step_index += 1
                reason = f"Maximum agent step limit ({self.policy.max_steps_per_product}) reached without auto-acceptance"
                escalation_reasons.append(reason)
                product.review_status = ReviewStatus.NEEDS_REVIEW
                product.approval_source = "NONE"
                product.review_reason = "; ".join(sorted(set(escalation_reasons)))
                db.commit()
                log_step(
                    state,
                    AgentState.ESCALATED_TO_HUMAN_REVIEW,
                    "escalate_max_steps",
                    "escalate_for_review",
                    {"max_steps": self.policy.max_steps_per_product},
                    {"review_status": ReviewStatus.NEEDS_REVIEW.value},
                    reason,
                    ev["snapshot"],
                    0,
                    True,
                    None,
                    time.perf_counter(),
                )
                state = AgentState.ESCALATED_TO_HUMAN_REVIEW
                actions_taken.append("escalate_max_steps")
                break

            step_t0 = time.perf_counter()
            step_index += 1
            ev = self._inspect_product_evidence(db, product)
            rep_obs = ev["rep_obs"]
            snapshot = ev["snapshot"]

            # Policy Decision Tree: inspect live evidence -> pick next best tool or terminal decision

            # 1. Blurry / Poor Representative Frame -> Select Better Frame
            if (
                not ev["frame_quality_ok"]
                and ev["good_alt_frame"] is not None
                and ("select_alternative_frame", ev["good_alt_frame"].id) not in executed_tool_keys
                and tool_retry_counts.get("select_alternative_frame", 0) < self.policy.max_retries_per_tool
            ):
                alt_id = ev["good_alt_frame"].id
                executed_tool_keys.add(("select_alternative_frame", alt_id))
                r_num = tool_retry_counts.get("select_alternative_frame", 0)
                tool_retry_counts["select_alternative_frame"] = r_num + 1
                try:
                    out = self._tool_select_alternative_frame(db, ev)
                    next_state = AgentState.INSPECTING
                    log_step(
                        state,
                        next_state,
                        "select_alternative_frame",
                        "FrameQuality+HybridSegmentation",
                        {"target_obs_id": alt_id},
                        out,
                        f"Representative observation {rep_obs.id if rep_obs else None} failed frame quality checks "
                        f"(sharpness={snapshot['rep_sharpness']:.2f}, visibility={snapshot['rep_visibility']:.2f}); "
                        f"switched to observation {alt_id}.",
                        snapshot,
                        r_num,
                        True,
                        None,
                        step_t0,
                    )
                    state = next_state
                    actions_taken.append("select_alternative_frame")
                    continue
                except Exception as exc:
                    escalation_reasons.append(f"Alternative frame selection error: {exc}")
                    log_step(
                        state,
                        AgentState.FAILED_ESCALATED,
                        "select_alternative_frame",
                        "FrameQuality+HybridSegmentation",
                        {"target_obs_id": alt_id},
                        {},
                        "Tool execution failed; escalating safely.",
                        snapshot,
                        r_num,
                        False,
                        str(exc),
                        step_t0,
                    )
                    product.review_status = ReviewStatus.NEEDS_REVIEW
                    product.approval_source = "NONE"
                    product.review_reason = "; ".join(sorted(set(escalation_reasons)))
                    db.commit()
                    state = AgentState.FAILED_ESCALATED
                    actions_taken.append("select_alternative_frame_failed")
                    break

            # 2. Poor Segmentation -> Retry Segmentation (up to max_retries_per_tool)
            seg_retry_num = tool_retry_counts.get("retry_segmentation", 0)
            if (
                not ev["seg_ok"]
                and rep_obs is not None
                and ("retry_segmentation", f"{rep_obs.id}_{seg_retry_num}") not in executed_tool_keys
                and seg_retry_num < self.policy.max_retries_per_tool
            ):
                executed_tool_keys.add(("retry_segmentation", f"{rep_obs.id}_{seg_retry_num}"))
                tool_retry_counts["retry_segmentation"] = seg_retry_num + 1
                try:
                    out = self._tool_retry_segmentation(db, ev, seg_retry_num)
                    next_state = AgentState.INSPECTING
                    log_step(
                        state,
                        next_state,
                        "retry_segmentation",
                        "HybridSegmentationService",
                        {"obs_id": rep_obs.id, "retry": seg_retry_num},
                        out,
                        f"Segmentation quality insufficient (iou={snapshot['rep_seg_iou']}, valid={snapshot['rep_mask_valid']}); "
                        f"retried ROI segmentation at higher resolution.",
                        snapshot,
                        seg_retry_num,
                        bool(out.get("mask_is_valid", False)),
                        None,
                        step_t0,
                    )
                    state = next_state
                    actions_taken.append("retry_segmentation")
                    if not out.get("mask_is_valid", False) and seg_retry_num + 1 >= self.policy.max_retries_per_tool:
                        escalation_reasons.append("Segmentation mask remained invalid after retry limit")
                    continue
                except Exception as exc:
                    escalation_reasons.append(f"Segmentation retry failed: {exc}")
                    log_step(
                        state,
                        AgentState.FAILED_ESCALATED,
                        "retry_segmentation",
                        "HybridSegmentationService",
                        {"obs_id": rep_obs.id, "retry": seg_retry_num},
                        {},
                        f"Segmentation retry raised error: {exc}",
                        snapshot,
                        seg_retry_num,
                        False,
                        str(exc),
                        step_t0,
                    )
                    if seg_retry_num + 1 >= self.policy.max_retries_per_tool:
                        product.review_status = ReviewStatus.NEEDS_REVIEW
                        product.approval_source = "NONE"
                        product.review_reason = "; ".join(sorted(set(escalation_reasons)))
                        db.commit()
                        state = AgentState.FAILED_ESCALATED
                        actions_taken.append("retry_segmentation_failed_escalated")
                        break
                    state = AgentState.INSPECTING
                    continue

            # 3. Unreadable / Missing OCR -> Try OCR on another observation
            untested_alt_ocr = next(
                (
                    o
                    for o in ev["alt_observations"]
                    if ("rerun_ocr", o.id) not in executed_tool_keys
                ),
                None,
            )
            ocr_retry_num = tool_retry_counts.get("rerun_ocr", 0)
            if (
                not ev["has_ocr"]
                and untested_alt_ocr is not None
                and ocr_retry_num < self.policy.max_retries_per_tool
            ):
                executed_tool_keys.add(("rerun_ocr", untested_alt_ocr.id))
                tool_retry_counts["rerun_ocr"] = ocr_retry_num + 1
                try:
                    out = self._tool_rerun_ocr_on_alternative_observation(db, ev, untested_alt_ocr)
                    log_step(
                        state,
                        AgentState.INSPECTING,
                        "rerun_ocr",
                        "ProductUnderstandingEngine",
                        {"obs_id": untested_alt_ocr.id},
                        out,
                        f"No high-confidence OCR text on primary observation (ocr_conf={product.ocr_confidence:.2f}); "
                        f"re-ran EasyOCR on alternative observation {untested_alt_ocr.id}.",
                        snapshot,
                        ocr_retry_num,
                        True,
                        None,
                        step_t0,
                    )
                    state = AgentState.INSPECTING
                    actions_taken.append("rerun_ocr")
                    continue
                except Exception as exc:
                    escalation_reasons.append(f"OCR retry failed: {exc}")
                    log_step(
                        state,
                        AgentState.INSPECTING,
                        "rerun_ocr",
                        "ProductUnderstandingEngine",
                        {"obs_id": untested_alt_ocr.id},
                        {},
                        f"OCR retry failed on observation {untested_alt_ocr.id}: {exc}",
                        snapshot,
                        ocr_retry_num,
                        False,
                        str(exc),
                        step_t0,
                    )
                    state = AgentState.INSPECTING
                    actions_taken.append("rerun_ocr_failed")
                    continue

            # 4. Conflicting Attributes -> Flag Explicitly
            if ev["conflicting_attrs"] and ("flag_conflicts", product.id) not in executed_tool_keys:
                executed_tool_keys.add(("flag_conflicts", product.id))
                out = self._tool_flag_conflicts(db, ev)
                escalation_reasons.extend(
                    [f"Attribute conflict on {a.attribute_name}" for a in ev["conflicting_attrs"]]
                )
                log_step(
                    state,
                    AgentState.INSPECTING,
                    "flag_attribute_conflicts",
                    "QualityAndReliabilityEngine",
                    {"product_id": product.id},
                    out,
                    "Detected contradictory attribute evidence across observations; flagged conflicts.",
                    snapshot,
                    0,
                    True,
                    None,
                    step_t0,
                )
                state = AgentState.INSPECTING
                actions_taken.append("flag_attribute_conflicts")
                continue

            # 5. Ambiguous Duplicates / Low Identity Confidence -> Re-evaluate Identity
            if (
                (ev["ambiguous_dups"] or product.identity_confidence < self.policy.min_identity_confidence)
                and ("reevaluate_identity", product.id) not in executed_tool_keys
            ):
                executed_tool_keys.add(("reevaluate_identity", product.id))
                out = self._tool_reevaluate_identity(db, ev)
                if ev["ambiguous_dups"]:
                    escalation_reasons.append(
                        f"{len(ev['ambiguous_dups'])} unresolved ambiguous duplicate candidate(s)"
                    )
                if product.identity_confidence < self.policy.min_identity_confidence:
                    escalation_reasons.append(
                        f"Identity confidence ({product.identity_confidence:.2f}) below threshold ({self.policy.min_identity_confidence:.2f})"
                    )
                log_step(
                    state,
                    AgentState.INSPECTING,
                    "reevaluate_identity",
                    "ProductIdentityEngine",
                    {"product_id": product.id},
                    out,
                    "Re-evaluated multi-modal visual identity and ambiguous duplicate candidates.",
                    snapshot,
                    0,
                    True,
                    None,
                    step_t0,
                )
                state = AgentState.INSPECTING
                actions_taken.append("reevaluate_identity")
                continue

            # 6. Terminal Decision: Accept vs. Escalate to Human Review
            quality_gate_status = (product.quality_summary_json or {}).get("quality_gate_status")
            can_auto_accept = (
                ev["frame_quality_ok"]
                and ev["seg_ok"]
                and quality_gate_status != "EXTRACTION_FAILED"
                and product.is_verified_identity
                and product.identity_confidence >= self.policy.min_identity_confidence
                and len(ev["ambiguous_dups"]) == 0
                and len(ev["conflicting_attrs"]) == 0
            )

            if can_auto_accept:
                product.review_status = ReviewStatus.APPROVED
                product.approval_source = "AUTO_AGENT"
                product.approved_by = self.AGENT_IDENTITY_NAME
                product.review_reason = None
                db.commit()
                log_step(
                    state,
                    AgentState.ACCEPTED_BY_AGENT,
                    "accept_catalog_record",
                    "CatalogApprovalPolicy",
                    {"product_id": product.id},
                    {
                        "review_status": ReviewStatus.APPROVED.value,
                        "approval_source": "AUTO_AGENT",
                    },
                    "All frame quality, segmentation agreement, verified OCR/barcode identity, "
                    "non-conflict, and uniqueness criteria satisfied.",
                    snapshot,
                    0,
                    True,
                    None,
                    step_t0,
                )
                state = AgentState.ACCEPTED_BY_AGENT
                actions_taken.append("accept_catalog_record")
                break
            else:
                if not ev["frame_quality_ok"]:
                    escalation_reasons.append("Frame quality below auto-acceptance threshold")
                if not ev["seg_ok"]:
                    escalation_reasons.append(
                        f"Segmentation agreement IoU ({snapshot['rep_seg_iou']}) or mask validity failed"
                    )
                if not product.is_verified_identity:
                    escalation_reasons.append("Product identity unverified (brand and barcode unknown)")
                if ev["ambiguous_dups"]:
                    escalation_reasons.append("Unresolved ambiguous duplicate candidates")
                if ev["conflicting_attrs"]:
                    escalation_reasons.append("Conflicting attribute evidence detected")

                dedup_reasons = sorted(set(escalation_reasons))
                if product.review_reason:
                    combined = f"{product.review_reason}; " + "; ".join(dedup_reasons)
                else:
                    combined = "; ".join(dedup_reasons)

                product.review_status = ReviewStatus.NEEDS_REVIEW
                product.approval_source = "NONE"
                product.review_reason = combined
                db.commit()
                log_step(
                    state,
                    AgentState.ESCALATED_TO_HUMAN_REVIEW,
                    "escalate_for_review",
                    "ReviewEscalationPolicy",
                    {"product_id": product.id},
                    {
                        "review_status": ReviewStatus.NEEDS_REVIEW.value,
                        "reasons": dedup_reasons,
                    },
                    "Escalated to human review due to unmet verification or quality criteria: "
                    + "; ".join(dedup_reasons),
                    snapshot,
                    0,
                    True,
                    None,
                    step_t0,
                )
                state = AgentState.ESCALATED_TO_HUMAN_REVIEW
                actions_taken.append("escalate_for_review")
                break

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return AgentProductSummary(
            product_id=product.id,
            terminal_state=state.value,
            review_status=product.review_status.value,
            approval_source=product.approval_source,
            steps_executed=step_index,
            actions_taken=actions_taken,
            escalation_reasons=sorted(set(escalation_reasons)),
            duration_ms=total_ms,
        )

    def run_for_video_job(
        self, db: Session, video_job_id: int
    ) -> List[AgentProductSummary]:
        """Execute stateful agent orchestration across all products extracted from `video_job_id`."""
        products = list(
            db.scalars(
                select(Product)
                .where(
                    Product.primary_video_job_id == video_job_id,
                    Product.is_archived.is_(False),
                )
                .order_by(Product.id.asc())
            ).all()
        )
        summaries: List[AgentProductSummary] = []
        for prod in products:
            summaries.append(self.process_product(db, prod))
        return summaries
