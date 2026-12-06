"""
Phase 3 Database Integration & Product Catalog Intelligence Service (`catalog_intelligence_service.py`).

Transforms Phase 2 `ProductObservation` records into persistent, deduplicated,
evidence-grounded `Product` records with:
- Real EasyOCR text extraction & `OCRResultRecord` persistence.
- 512-D ResNet34 visual embeddings & 144-D foreground color histograms.
- Multi-modal track clustering & cross-product duplicate candidate detection (`DuplicateCandidate`).
- Grounded `ProductAttributeRecord` persistence with explicit `"unknown"` handling.
- `QualityAndReliabilityEngine` evaluation & human-review routing with diagnostic reasons.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models.entities import (
    DuplicateCandidate,
    OCRResultRecord,
    Product,
    ProductAsset,
    ProductAttributeRecord,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.catalog_eligibility import (
    MerchandiseClassificationRole,
    classify_merchandise_evidence,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.identity_engine import (
    IdentityMatchingConfig,
    ObservationIdentityFeatures,
    PairwiseMatchEvaluation,
    ProductIdentityCluster,
    ProductIdentityEngine,
    TrackIdentityDescriptor,
)
from backend.app.services.quality_engine import (
    ObservationDecisionReport,
    QualityAndReliabilityEngine,
)
from backend.app.services.understanding_engine import (
    OCRDetectionItem,
    ProductUnderstandingEngine,
)
from backend.app.services.video_pipeline_service import (
    JobCancelledError,
    check_job_cancelled,
    update_job_progress_monotonic,
)
from backend.app.services.video_service import BoundedFrameCache
from backend.app.services.visual_recognizer import (
    HIGH_CONFUSION_PROXY_CLASSES,
    VisualProductRecognizer,
    VisualRecognitionResult,
    get_visual_product_recognizer,
)

logger = logging.getLogger(__name__)


@dataclass
class CatalogIntelligenceSummary:
    video_job_id: int
    tracks_evaluated: int
    products_created: int
    auto_merged_track_pairs: int
    ambiguous_duplicate_candidates: int
    distinct_track_pairs: int
    ocr_detections_persisted: int
    attributes_persisted: int
    products_flagged_for_review: int
    processing_time_sec: float
    product_ids: List[int] = field(default_factory=list)


class CatalogIntelligenceService:
    """
    Integrates `ProductIdentityEngine`, `ProductUnderstandingEngine`, and
    `QualityAndReliabilityEngine` with SQLAlchemy database persistence.
    """

    def __init__(
        self,
        identity_engine: Optional[ProductIdentityEngine] = None,
        understanding_engine: Optional[ProductUnderstandingEngine] = None,
        quality_engine: Optional[QualityAndReliabilityEngine] = None,
        visual_recognizer: Optional[VisualProductRecognizer] = None,
    ):
        self.identity_engine = identity_engine or ProductIdentityEngine()
        self.understanding_engine = understanding_engine or ProductUnderstandingEngine()
        self.quality_engine = quality_engine or QualityAndReliabilityEngine()
        self._visual_recognizer = visual_recognizer

    def build_products_for_video_job(
        self,
        db: Session,
        video_job_id: int,
        frame_cache: Optional[BoundedFrameCache] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> CatalogIntelligenceSummary:
        """
        Process all persisted observations for `video_job_id`, execute OCR, visual embedding
        extraction, track identity clustering, attribute grounding, quality evaluation,
        and persist `Product`, `OCRResultRecord`, `ProductAttributeRecord`, and `DuplicateCandidate` rows.
        """
        start_t = time.perf_counter()

        job = db.get(VideoJob, video_job_id)
        if job is None:
            raise ValueError(f"VideoJob {video_job_id} does not exist.")

        # Idempotency safeguard: remove previously generated products and duplicate candidates for this job
        existing_prods = list(
            db.scalars(
                select(Product).where(Product.primary_video_job_id == video_job_id)
            ).all()
        )
        for ep in existing_prods:
            db.delete(ep)
        existing_dups = list(
            db.scalars(
                select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == video_job_id)
            ).all()
        )
        for ed in existing_dups:
            db.delete(ed)
        db.flush()

        all_obs = list(
            db.scalars(
                select(ProductObservation)
                .where(ProductObservation.video_job_id == video_job_id)
                .order_by(ProductObservation.frame_index.asc())
            ).all()
        )
        for obs in all_obs:
            for old_ocr in list(obs.ocr_records):
                db.delete(old_ocr)
        db.flush()
        if not all_obs:
            return CatalogIntelligenceSummary(
                video_job_id=video_job_id,
                tracks_evaluated=0,
                products_created=0,
                auto_merged_track_pairs=0,
                ambiguous_duplicate_candidates=0,
                distinct_track_pairs=0,
                ocr_detections_persisted=0,
                attributes_persisted=0,
                products_flagged_for_review=0,
                processing_time_sec=round(time.perf_counter() - start_t, 4),
            )

        frame_diag = float(np.hypot(job.width or 640, job.height or 480))

        # Group observations by track_id
        obs_by_track: Dict[int, List[ProductObservation]] = {}
        for obs in all_obs:
            tid = obs.track_id if obs.track_id is not None else obs.id
            obs_by_track.setdefault(tid, []).append(obs)

        # Step 1: Extract embeddings, color histograms, and OCR on representative observations
        obs_ocr_cache: Dict[int, List[OCRDetectionItem]] = {}
        obs_prelim_cache: Dict[int, Any] = {}
        track_descriptors: List[TrackIdentityDescriptor] = []
        total_ocr_persisted = 0
        sorted_tracks = sorted(obs_by_track.items())
        total_track_count = max(1, len(sorted_tracks))

        for track_step, (tid, track_obs_list) in enumerate(sorted_tracks, start=1):
            if check_job_cancelled(db, video_job_id, cancel_check):
                db.rollback()
                raise JobCancelledError(f"VideoJob {video_job_id} cancelled during OCR and embedding extraction.")
            # Preserve context/background observations in DB without creating catalog products
            if not any(o.is_coco_product_candidate for o in track_obs_list):
                continue

            rep_obs_list = [o for o in track_obs_list if o.is_representative_frame]
            if not rep_obs_list:
                rep_obs_list = [max(track_obs_list, key=lambda o: o.quality_score)]

            obs_feat_list: List[ObservationIdentityFeatures] = []

            for rep_obs in rep_obs_list:
                img_path = rep_obs.rgba_asset_path or rep_obs.original_crop_path
                crop_path = rep_obs.original_crop_path or rep_obs.rgba_asset_path

                if img_path and Path(img_path).exists():
                    emb = self.identity_engine.extract_visual_embedding(img_path)
                    col_hist = self.identity_engine.extract_color_histogram(img_path)
                else:
                    emb = np.zeros(512, dtype=np.float32)
                    col_hist = np.zeros(144, dtype=np.float32)

                rep_obs.embedding_vector_json = emb.round(5).tolist()
                rep_obs.color_histogram_json = col_hist.round(5).tolist()

                # Run real EasyOCR on original crop
                ocr_items: List[OCRDetectionItem] = []
                if crop_path and Path(crop_path).exists():
                    ocr_items = self.understanding_engine.run_ocr_on_crop(
                        crop_path,
                        source_observation_id=rep_obs.id,
                        source_timestamp_sec=rep_obs.timestamp_sec,
                    )
                obs_ocr_cache[rep_obs.id] = ocr_items

                if ocr_items:
                    rep_obs.ocr_raw_text = " | ".join(i.raw_text for i in ocr_items)
                    rep_obs.ocr_confidence = round(
                        float(np.mean([i.confidence for i in ocr_items])), 4
                    )
                    for item in ocr_items:
                        ocr_row = OCRResultRecord(
                            observation_id=rep_obs.id,
                            raw_text=item.raw_text,
                            normalized_text=item.normalized_text,
                            confidence=item.confidence,
                            bbox_polygon_json=item.bbox_polygon,
                            is_barcode=item.is_barcode,
                            source_timestamp_sec=rep_obs.timestamp_sec,
                        )
                        db.add(ocr_row)
                        rep_obs.ocr_records.append(ocr_row)
                        total_ocr_persisted += 1
                else:
                    # Explicitly mark observation as OCR-evaluated with zero text so Stage 4 agent
                    # does not re-run EasyOCR on the exact same crop.
                    rep_obs.ocr_raw_text = ""
                    rep_obs.ocr_confidence = 0.0

                # Preliminary single-observation understanding for track descriptor metadata
                prelim = self.understanding_engine.extract_product_understanding(
                    detected_category=rep_obs.coco_class_name,
                    observation_inputs=[
                        {
                            "observation_id": rep_obs.id,
                            "timestamp_sec": rep_obs.timestamp_sec,
                            "crop_image": crop_path,
                            "rgba_image": img_path,
                            "detection_confidence": rep_obs.detection_confidence,
                            "precomputed_ocr": ocr_items,
                        }
                    ],
                )
                obs_prelim_cache[rep_obs.id] = prelim

                obs_feat_list.append(
                    ObservationIdentityFeatures(
                        observation_id=rep_obs.id,
                        video_job_id=video_job_id,
                        track_id=tid,
                        frame_index=rep_obs.frame_index,
                        timestamp_sec=rep_obs.timestamp_sec,
                        bbox_xyxy=(
                            rep_obs.bbox_x1,
                            rep_obs.bbox_y1,
                            rep_obs.bbox_x2,
                            rep_obs.bbox_y2,
                        ),
                        coco_class_name=rep_obs.coco_class_name,
                        detection_confidence=rep_obs.detection_confidence,
                        quality_score=rep_obs.quality_score,
                        visual_embedding=emb,
                        color_histogram=col_hist,
                        ocr_tokens=[i.normalized_text for i in ocr_items],
                        brand_candidate=prelim.brand_candidate,
                        quantity_candidate=prelim.quantity_or_weight,
                        barcode_value=prelim.barcode_or_qr,
                        dominant_color=prelim.dominant_color,
                        rgba_or_crop_path=img_path,
                    )
                )

            # V3 Multi-Frame OCR Fallback: if representative crops yielded zero OCR tokens,
            # probe up to 2 additional sharpest track observations (reusing BoundedFrameCache first,
            # falling back to source video only on cache miss).
            if (
                settings.enable_v3_reconciliation
                and rep_obs_list
                and sum(len(obs_ocr_cache.get(ro.id, [])) for ro in rep_obs_list) == 0
                and len(track_obs_list) > len(rep_obs_list)
                and (frame_cache is not None or (job.file_path and Path(job.file_path).exists()))
            ):
                rep_id_set = {ro.id for ro in rep_obs_list}
                extra_candidates = sorted(
                    [o for o in track_obs_list if o.id not in rep_id_set],
                    key=lambda o: o.quality_score,
                    reverse=True,
                )[: max(1, 3 - len(rep_obs_list))]
                cap: Optional[cv2.VideoCapture] = None
                try:
                    recovered_extra_ocr: List[OCRDetectionItem] = []
                    for extra_obs in extra_candidates:
                        frame_bgr: Optional[np.ndarray] = (
                            frame_cache.get(int(extra_obs.frame_index))
                            if frame_cache is not None
                            else None
                        )
                        if frame_bgr is None and job.file_path and Path(job.file_path).exists():
                            if cap is None:
                                cap = cv2.VideoCapture(str(job.file_path))
                            if cap.isOpened():
                                cap.set(cv2.CAP_PROP_POS_FRAMES, int(extra_obs.frame_index))
                                ok, read_bgr = cap.read()
                                if ok and read_bgr is not None:
                                    frame_bgr = read_bgr
                                    if frame_cache is not None:
                                        frame_cache.put(
                                            frame_index=int(extra_obs.frame_index),
                                            frame_bgr=frame_bgr,
                                            timestamp_sec=float(extra_obs.timestamp_sec or 0.0),
                                        )
                        if frame_bgr is None:
                            continue
                        fh, fw = frame_bgr.shape[:2]
                        bw = max(1.0, extra_obs.bbox_x2 - extra_obs.bbox_x1)
                        bh = max(1.0, extra_obs.bbox_y2 - extra_obs.bbox_y1)
                        pad_x, pad_y = bw * 0.12, bh * 0.12
                        rx1 = max(0, int(np.floor(extra_obs.bbox_x1 - pad_x)))
                        ry1 = max(0, int(np.floor(extra_obs.bbox_y1 - pad_y)))
                        rx2 = min(fw, max(rx1 + 1, int(np.ceil(extra_obs.bbox_x2 + pad_x))))
                        ry2 = min(fh, max(ry1 + 1, int(np.ceil(extra_obs.bbox_y2 + pad_y))))
                        roi_bgr = frame_bgr[ry1:ry2, rx1:rx2]
                        if roi_bgr.size == 0:
                            continue
                        extra_items = self.understanding_engine.run_ocr_on_crop(
                            roi_bgr,
                            source_observation_id=extra_obs.id,
                            source_timestamp_sec=extra_obs.timestamp_sec,
                        )
                        if extra_items:
                            recovered_extra_ocr.extend(extra_items)
                            extra_obs.ocr_raw_text = " | ".join(i.raw_text for i in extra_items)
                            extra_obs.ocr_confidence = round(
                                float(np.mean([i.confidence for i in extra_items])), 4
                            )
                            for item in extra_items:
                                ocr_row = OCRResultRecord(
                                    observation_id=extra_obs.id,
                                    raw_text=item.raw_text,
                                    normalized_text=item.normalized_text,
                                    confidence=item.confidence,
                                    bbox_polygon_json=item.bbox_polygon,
                                    is_barcode=item.is_barcode,
                                    source_timestamp_sec=extra_obs.timestamp_sec,
                                )
                                db.add(ocr_row)
                                extra_obs.ocr_records.append(ocr_row)
                                total_ocr_persisted += 1
                            break
                        else:
                            extra_obs.ocr_raw_text = ""
                            extra_obs.ocr_confidence = 0.0
                    if recovered_extra_ocr:
                        anchor_rep = rep_obs_list[0]
                        obs_ocr_cache[anchor_rep.id] = recovered_extra_ocr
                        anchor_feat = obs_feat_list[0]
                        anchor_feat.ocr_tokens = [i.normalized_text for i in recovered_extra_ocr]
                        prelim_extra = self.understanding_engine.extract_product_understanding(
                            detected_category=anchor_rep.coco_class_name,
                            observation_inputs=[
                                {
                                    "observation_id": anchor_rep.id,
                                    "timestamp_sec": anchor_rep.timestamp_sec,
                                    "crop_image": anchor_rep.original_crop_path or anchor_rep.rgba_asset_path,
                                    "rgba_image": anchor_rep.rgba_asset_path or anchor_rep.original_crop_path,
                                    "detection_confidence": anchor_rep.detection_confidence,
                                    "precomputed_ocr": recovered_extra_ocr,
                                }
                            ],
                        )
                        anchor_feat.brand_candidate = prelim_extra.brand_candidate
                        anchor_feat.quantity_candidate = prelim_extra.quantity_or_weight
                        anchor_feat.barcode_value = prelim_extra.barcode_or_qr
                        obs_prelim_cache[anchor_rep.id] = prelim_extra
                finally:
                    if cap is not None:
                        cap.release()

            track_desc = self.identity_engine.build_track_descriptor(
                track_id=tid, obs_features=obs_feat_list
            )
            # Include all observation IDs and frame indices from the full track
            track_desc.observation_ids = [o.id for o in track_obs_list]
            track_desc.frame_indices = [o.frame_index for o in track_obs_list]
            track_desc.first_timestamp_sec = track_obs_list[0].timestamp_sec
            track_desc.last_timestamp_sec = track_obs_list[-1].timestamp_sec
            track_desc.first_bbox_xyxy = (
                track_obs_list[0].bbox_x1,
                track_obs_list[0].bbox_y1,
                track_obs_list[0].bbox_x2,
                track_obs_list[0].bbox_y2,
            )
            track_desc.last_bbox_xyxy = (
                track_obs_list[-1].bbox_x1,
                track_obs_list[-1].bbox_y1,
                track_obs_list[-1].bbox_x2,
                track_obs_list[-1].bbox_y2,
            )
            track_desc.frame_bboxes = {
                o.frame_index: (o.bbox_x1, o.bbox_y1, o.bbox_x2, o.bbox_y2)
                for o in track_obs_list
            }
            track_descriptors.append(track_desc)
            if float(job.progress_percent or 0.0) < 85.0:
                track_pct = 70.0 + (float(track_step) / float(total_track_count)) * 7.0
                update_job_progress_monotonic(db, job, track_pct, commit=False)

        db.commit()

        # Step 2: Resolve product identities across tracks
        clusters, pairwise_evals = self.identity_engine.resolve_product_identities(
            track_descriptors, frame_diag_px=frame_diag
        )

        # Map track_id -> created Product
        track_to_product: Dict[int, Product] = {}
        created_products: List[Product] = []
        total_attributes_persisted = 0
        flagged_products_count = 0

        obs_lookup = {o.id: o for o in all_obs}
        total_clusters = max(1, len(clusters))

        for cluster_idx, cluster in enumerate(clusters, start=1):
            if check_job_cancelled(db, video_job_id, cancel_check):
                db.rollback()
                raise JobCancelledError(f"VideoJob {video_job_id} cancelled during catalog synthesis.")
            cluster_obs = [obs_lookup[oid] for oid in cluster.observation_ids if oid in obs_lookup]
            rep_obs_in_cluster = [o for o in cluster_obs if o.is_representative_frame]
            if not rep_obs_in_cluster:
                rep_obs_in_cluster = [max(cluster_obs, key=lambda o: o.quality_score)]

            # Step 2.5: Visual Product Recognition (OpenAI CLIP ViT-B/32) on uncertain or
            # high-confusion proxy clusters only — never degrades strong non-proxy detections.
            raw_det_cls = str(
                (cluster.evidence or {}).get("raw_detector_class") or cluster.primary_category
            )
            raw_det_conf = float(
                (cluster.evidence or {}).get(
                    "raw_detector_confidence",
                    max((float(o.detection_confidence) for o in cluster_obs), default=0.0),
                )
            )
            is_openvocab_src = any((o.coco_class_id or 0) >= 9000 for o in cluster_obs)
            detector_source_label = "yoloe_openvocab" if is_openvocab_src else "yolo11s_seg_coco80"

            effective_category = cluster.primary_category
            visual_rec_result: Optional[VisualRecognitionResult] = None
            visual_rec_upgraded = False
            cluster_ocr_tokens = [
                item.normalized_text
                for ro in rep_obs_in_cluster
                for item in obs_ocr_cache.get(ro.id, [])
            ]
            should_run_visual_rec = settings.enable_clip_visual_recognition and (
                cluster.primary_category == "unidentified_product"
                or raw_det_cls.strip().lower() in HIGH_CONFUSION_PROXY_CLASSES
            )
            if should_run_visual_rec:
                recognizer = self._visual_recognizer or get_visual_product_recognizer()
                rep_img_paths = [
                    str(ro.rgba_asset_path or ro.original_crop_path)
                    for ro in rep_obs_in_cluster
                    if (ro.rgba_asset_path or ro.original_crop_path)
                ]
                if rep_img_paths:
                    visual_rec_result = recognizer.recognize_product_crops(
                        image_paths=rep_img_paths,
                        raw_detector_class=raw_det_cls,
                        raw_detector_confidence=raw_det_conf,
                        ocr_tokens=cluster_ocr_tokens,
                    )
                    if visual_rec_result.available and visual_rec_result.accepted_category:
                        if cluster.primary_category == "unidentified_product":
                            effective_category = visual_rec_result.accepted_category
                            visual_rec_upgraded = True
                        elif (
                            not cluster_ocr_tokens
                            and visual_rec_result.margin_vs_detector_class is not None
                            and visual_rec_result.margin_vs_detector_class >= 0.03
                            and visual_rec_result.accepted_category != cluster.primary_category
                        ):
                            effective_category = visual_rec_result.accepted_category
                            visual_rec_upgraded = True

            # Step 3: Run ProductUnderstandingEngine across all representative observations of this product
            # Reuse cached single-observation understanding when cluster has 1 matching representative
            # observation to avoid redundant disk image reads and color-histogram recomputation.
            if (
                len(rep_obs_in_cluster) == 1
                and rep_obs_in_cluster[0].id in obs_prelim_cache
                and rep_obs_in_cluster[0].coco_class_name == effective_category
            ):
                understanding = obs_prelim_cache[rep_obs_in_cluster[0].id]
            else:
                obs_inputs = [
                    {
                        "observation_id": ro.id,
                        "timestamp_sec": ro.timestamp_sec,
                        "crop_image": ro.original_crop_path or ro.rgba_asset_path,
                        "rgba_image": ro.rgba_asset_path or ro.original_crop_path,
                        "detection_confidence": ro.detection_confidence,
                        "precomputed_ocr": obs_ocr_cache.get(ro.id, []),
                    }
                    for ro in rep_obs_in_cluster
                ]
                understanding = self.understanding_engine.extract_product_understanding(
                    detected_category=effective_category,
                    observation_inputs=obs_inputs,
                )

            # Step 4: Evaluate Quality & Review Routing
            obs_decision_reports: List[ObservationDecisionReport] = []
            for ro in rep_obs_in_cluster:
                od_report = self.quality_engine.evaluate_observation_decision(
                    observation_id=ro.id,
                    detection_confidence=ro.detection_confidence,
                    sharpness_score=ro.sharpness_score,
                    exposure_score=ro.exposure_score,
                    truncation_score=ro.truncation_score,
                    visibility_score=ro.visibility_score,
                    segmentation_agreement_iou=ro.segmentation_iou_agreement,
                    mask_is_valid=ro.mask_is_valid,
                )
                obs_decision_reports.append(od_report)
                if od_report.needs_review and not ro.review_reason:
                    ro.needs_review = True
                    ro.review_reason = "; ".join(od_report.reasons)

            gate_obs = next(
                (o for o in rep_obs_in_cluster if o.id == cluster.representative_observation_id),
                rep_obs_in_cluster[0],
            )
            border_leak = 0.0
            if gate_obs.segmentation_mask_path and Path(gate_obs.segmentation_mask_path).exists():
                m_img = cv2.imread(gate_obs.segmentation_mask_path, cv2.IMREAD_GRAYSCALE)
                if m_img is not None and m_img.size > 0:
                    border_leak = HybridSegmentationService.evaluate_mask_validity(
                        m_img.astype(np.float32) / 255.0
                    ).border_leakage_ratio
            crop_w = int(round(max(0.0, gate_obs.bbox_x2 - gate_obs.bbox_x1)))
            crop_h = int(round(max(0.0, gate_obs.bbox_y2 - gate_obs.bbox_y1)))
            min_crop_dim = min(crop_w, crop_h) if crop_w > 0 and crop_h > 0 else None

            seg_gate = self.quality_engine.evaluate_segmentation_quality_gate(
                mask_is_valid=gate_obs.mask_is_valid,
                mask_coverage_ratio=gate_obs.mask_coverage_ratio,
                border_leakage_ratio=border_leak,
                truncation_score=gate_obs.truncation_score,
                sharpness_score=gate_obs.sharpness_score,
                exposure_score=gate_obs.exposure_score,
                visibility_score=gate_obs.visibility_score,
                agreement_iou=gate_obs.segmentation_iou_agreement,
                visible_area_ratio=gate_obs.visible_area_ratio,
                min_crop_dim_px=min_crop_dim,
            )

            quality_report = self.quality_engine.evaluate_product_record(
                observation_reports=obs_decision_reports,
                identity_confidence=cluster.identity_confidence,
                needs_identity_review=cluster.needs_identity_review or visual_rec_upgraded,
                identity_review_reasons=cluster.review_reasons,
                mean_ocr_confidence=understanding.mean_ocr_confidence,
                is_verified_identity=understanding.is_verified_identity,
                has_attribute_conflicts=understanding.has_attribute_conflicts,
                attribute_conflict_reasons=understanding.conflict_reasons,
                track_observation_count=len(cluster_obs),
                segmentation_gate=seg_gate,
            )

            if quality_report.needs_human_review:
                flagged_products_count += 1

            job_params = dict(job.processing_params_json or {})
            job_catalog_mode = str(job_params.get("catalog_mode", "packaged_products"))
            has_pkg_signal = any(
                v != "unknown"
                for v in (
                    understanding.brand_candidate,
                    understanding.barcode_or_qr,
                    understanding.quantity_or_weight,
                    understanding.variant_candidate,
                )
            )
            merch_cls = classify_merchandise_evidence(
                class_name=understanding.detected_category,
                catalog_mode=job_catalog_mode,
                has_verified_identity=understanding.is_verified_identity,
                has_brand_or_barcode_or_quantity=has_pkg_signal,
                observation_count=len(cluster_obs),
                max_detection_confidence=max((o.detection_confidence for o in cluster_obs), default=0.80),
            )
            if (
                merch_cls.role == MerchandiseClassificationRole.UNCERTAIN.value
                and merch_cls.reason not in quality_report.review_reasons
            ):
                quality_report.review_reasons.append(merch_cls.reason)

            # Structured attributes dictionary for JSON field
            attrs_summary_dict = {
                k: {
                    "value": v.attribute_value,
                    "is_known": v.is_known,
                    "is_verified_identity": v.is_verified_identity,
                    "confidence": v.confidence_score,
                    "method": v.extraction_method,
                    "source_observation_id": v.source_observation_id,
                    "source_timestamp_sec": v.source_timestamp_sec,
                    "evidence": v.evidence_text,
                    "has_conflict": v.has_conflict,
                }
                for k, v in understanding.attributes.items()
            }
            attrs_summary_dict["merchandise_classification"] = {
                "value": merch_cls.role,
                "is_known": True,
                "is_verified_identity": False,
                "confidence": merch_cls.confidence,
                "method": "evidence_merchandise_classifier",
                "source_observation_id": cluster.representative_observation_id,
                "source_timestamp_sec": gate_obs.timestamp_sec,
                "evidence": merch_cls.reason,
                "has_conflict": False,
            }

            if visual_rec_result is not None and visual_rec_result.available:
                attrs_summary_dict["visual_category_recognition"] = {
                    "value": visual_rec_result.accepted_category or "uncertain",
                    "is_known": bool(visual_rec_result.accepted_category),
                    "is_verified_identity": False,
                    "confidence": round(float(visual_rec_result.top1_similarity), 4),
                    "method": visual_rec_result.model_name,
                    "source_observation_id": cluster.representative_observation_id,
                    "source_timestamp_sec": gate_obs.timestamp_sec,
                    "evidence": (
                        f"top1={visual_rec_result.top1_label} ({visual_rec_result.top1_similarity:.3f}), "
                        f"margin={visual_rec_result.effective_margin:.4f}, "
                        f"frames={visual_rec_result.frames_evaluated}, "
                        f"consistency={visual_rec_result.frame_consistency:.2f}"
                        + (
                            f"; {visual_rec_result.uncertainty_reason}"
                            if visual_rec_result.uncertainty_reason
                            else ""
                        )
                    ),
                    "has_conflict": bool(
                        visual_rec_upgraded and raw_det_cls.lower() != effective_category.lower()
                    ),
                }

            product_identity_status = (
                "VERIFIED"
                if understanding.is_verified_identity
                else (
                    "UNCERTAIN_PROXY"
                    if understanding.detected_category == "unidentified_product"
                    else (
                        "VISUALLY_RECOGNIZED_UNVERIFIED"
                        if visual_rec_upgraded
                        else "UNVERIFIED_CANDIDATE"
                    )
                )
            )

            product_row = Product(
                sku_code=None,  # Never fabricate SKU codes
                canonical_name=understanding.product_name_candidate,
                category=understanding.detected_category,
                subcategory="unknown",
                brand=understanding.brand_candidate,
                description=understanding.grounded_description,
                primary_color=understanding.dominant_color,
                secondary_color=understanding.secondary_color,
                size_or_weight=understanding.quantity_or_weight,
                variant=understanding.variant_candidate,
                barcode_value=understanding.barcode_or_qr,
                is_verified_identity=understanding.is_verified_identity,
                detected_text_summary=(
                    understanding.packaging_text
                    if understanding.packaging_text != "unknown"
                    else ""
                ),
                attributes_json=attrs_summary_dict,
                ai_initial_attributes_json={
                    "canonical_name": understanding.product_name_candidate,
                    "category": understanding.detected_category,
                    "brand": understanding.brand_candidate,
                    "primary_color": understanding.dominant_color,
                    "secondary_color": understanding.secondary_color,
                    "size_or_weight": understanding.quantity_or_weight,
                    "variant": understanding.variant_candidate,
                    "barcode_value": understanding.barcode_or_qr,
                    "description": understanding.grounded_description,
                },
                approval_source="NONE",
                source_track_ids_json=cluster.track_ids,
                representative_observation_id=cluster.representative_observation_id,
                representative_image_path=cluster.representative_image_path,
                visual_embedding_json=cluster.centroid_embedding,
                color_histogram_json=cluster.centroid_color_histogram,
                identity_evidence_json={
                    **cluster.evidence,
                    "catalog_role": "CATALOG_CANDIDATE",
                    "raw_detector_class": raw_det_cls,
                    "raw_detector_confidence": round(raw_det_conf, 4),
                    "detector_source": detector_source_label,
                    "object_category": understanding.detected_category,
                    "product_identity_status": product_identity_status,
                    "product_model": "unknown",
                    "sku": "unknown",
                    "merchandise_classification": merch_cls.role,
                    "merchandise_reason": merch_cls.reason,
                    "ocr_recognition_confidence": understanding.ocr_recognition_confidence,
                    "brand_identification_confidence": understanding.brand_identification_confidence,
                    "product_identity_confidence": understanding.product_identity_confidence,
                    "visual_recognition": (
                        visual_rec_result.to_evidence_dict()
                        if visual_rec_result is not None
                        else None
                    ),
                },
                quality_summary_json=quality_report.telemetry_summary,
                review_status=quality_report.review_status,
                review_reason=(
                    "; ".join(quality_report.review_reasons)
                    if quality_report.review_reasons
                    else None
                ),
                overall_confidence=quality_report.overall_quality_index,
                identity_confidence=quality_report.identity_confidence,
                ocr_confidence=quality_report.ocr_confidence,
                segmentation_quality_score=quality_report.segmentation_quality_score,
                primary_video_job_id=video_job_id,
                observation_count=len(cluster_obs),
            )
            db.add(product_row)
            db.flush()

            # Link observations, assets, and OCR records to this Product
            cluster_obs_ids = [obs.id for obs in cluster_obs]
            for obs in cluster_obs:
                obs.product_id = product_row.id
                for asset in obs.assets:
                    asset.product_id = product_row.id
            if cluster_obs_ids:
                obs_ocr_rows = list(
                    db.scalars(
                        select(OCRResultRecord).where(
                            OCRResultRecord.observation_id.in_(cluster_obs_ids)
                        )
                    ).all()
                )
                for ocr_rec in obs_ocr_rows:
                    ocr_rec.product_id = product_row.id

            # Persist ProductAttributeRecord rows
            for attr in understanding.attributes.values():
                attr_row = ProductAttributeRecord(
                    product_id=product_row.id,
                    source_observation_id=attr.source_observation_id,
                    attribute_name=attr.attribute_name,
                    attribute_value=attr.attribute_value,
                    is_known=attr.is_known,
                    is_verified_identity=attr.is_verified_identity,
                    confidence_score=attr.confidence_score,
                    extraction_method=attr.extraction_method,
                    evidence_text=attr.evidence_text,
                    source_timestamp_sec=attr.source_timestamp_sec,
                    has_conflict=attr.has_conflict,
                    conflict_details_json=attr.conflict_details,
                )
                db.add(attr_row)
                total_attributes_persisted += 1

            for tid in cluster.track_ids:
                track_to_product[tid] = product_row
            created_products.append(product_row)
            if float(job.progress_percent or 0.0) < 85.0:
                cluster_pct = 78.0 + (float(cluster_idx) / float(total_clusters)) * 6.0
                update_job_progress_monotonic(db, job, cluster_pct, commit=False)

        # Step 5: Persist DuplicateCandidate records for AUTO_MERGED and AMBIGUOUS_NEEDS_REVIEW pairs
        auto_merged_count = 0
        ambiguous_count = 0
        distinct_count = 0

        for ev in pairwise_evals:
            prod_a = track_to_product.get(ev.track_a_id)
            prod_b = track_to_product.get(ev.track_b_id)
            a_failed = bool(prod_a and (prod_a.quality_summary_json or {}).get("quality_gate_status") == "EXTRACTION_FAILED")
            b_failed = bool(prod_b and (prod_b.quality_summary_json or {}).get("quality_gate_status") == "EXTRACTION_FAILED")

            if ev.decision == "AUTO_MERGED":
                auto_merged_count += 1
                dup_row = DuplicateCandidate(
                    product_a_id=prod_a.id if prod_a else None,
                    product_b_id=prod_b.id if prod_b else None,
                    video_job_id=video_job_id,
                    track_a_id=ev.track_a_id,
                    track_b_id=ev.track_b_id,
                    embedding_similarity=ev.embedding_similarity,
                    color_similarity=ev.color_similarity,
                    ocr_similarity=ev.ocr_similarity,
                    spatial_temporal_score=ev.spatial_temporal_score,
                    composite_similarity=ev.composite_similarity,
                    decision="AUTO_MERGED",
                    review_status=ReviewStatus.APPROVED,
                    reason="Passed conservative multi-modal identity thresholds and all anti-merge safeguards",
                    evidence_json=ev.evidence,
                )
                db.add(dup_row)
            elif ev.decision == "AMBIGUOUS_NEEDS_REVIEW" and not (a_failed or b_failed):
                ambiguous_count += 1
                dup_row = DuplicateCandidate(
                    product_a_id=prod_a.id if prod_a else None,
                    product_b_id=prod_b.id if prod_b else None,
                    video_job_id=video_job_id,
                    track_a_id=ev.track_a_id,
                    track_b_id=ev.track_b_id,
                    embedding_similarity=ev.embedding_similarity,
                    color_similarity=ev.color_similarity,
                    ocr_similarity=ev.ocr_similarity,
                    spatial_temporal_score=ev.spatial_temporal_score,
                    composite_similarity=ev.composite_similarity,
                    decision="AMBIGUOUS_NEEDS_REVIEW",
                    review_status=ReviewStatus.NEEDS_REVIEW,
                    reason="; ".join(ev.veto_reasons)
                    if ev.veto_reasons
                    else "Similarity in ambiguous review band",
                    evidence_json=ev.evidence,
                )
                db.add(dup_row)
            else:
                distinct_count += 1

        db.commit()
        elapsed = round(time.perf_counter() - start_t, 4)

        return CatalogIntelligenceSummary(
            video_job_id=video_job_id,
            tracks_evaluated=len(track_descriptors),
            products_created=len(created_products),
            auto_merged_track_pairs=auto_merged_count,
            ambiguous_duplicate_candidates=ambiguous_count,
            distinct_track_pairs=distinct_count,
            ocr_detections_persisted=total_ocr_persisted,
            attributes_persisted=total_attributes_persisted,
            products_flagged_for_review=flagged_products_count,
            processing_time_sec=elapsed,
            product_ids=[p.id for p in created_products],
        )
