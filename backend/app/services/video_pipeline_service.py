"""
End-to-End Phase 2 Video Intelligence & Product Extraction Pipeline Service.

Workflow:
1. Validate video file, extract container/stream metadata, and compute SHA-256 hash.
2. Create or update persistent `VideoJob` record in SQLite.
3. Stream sampled frames (`VideoProcessingService.iter_sampled_frames`) without buffering
   the full video in RAM.
4. Run real YOLOv8 instance segmentation + ByteTrack tracking on each sampled frame.
5. Evaluate `FrameQualityEngine` metrics (Laplacian sharpness, exposure, truncation,
   visible area, overlap occlusion, detection confidence) on every observation immediately.
6. Select top-K representative observations per track.
7. Run expensive `HybridSegmentationService` (ROI crop + ResNet34-UNet + YOLOv8-seg
   agreement IoU + Guided Filter RGBA extraction) ONLY on the selected representative observations.
8. Persist all `ProductObservation` and `ProductAsset` records in SQLite with full provenance.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models.entities import (
    AssetType,
    JobStatus,
    ProductAsset,
    ProductObservation,
    VideoJob,
)
from backend.app.services.catalog_eligibility import (
    CatalogMode,
    classify_coco_eligibility,
    normalize_catalog_mode,
)
from backend.app.services.frame_quality_service import (
    FrameQualityEngine,
    ObservationQualityMetrics,
)
from backend.app.services.hybrid_segmentation_service import (
    HybridSegmentationOutput,
    HybridSegmentationService,
)
from backend.app.services.video_service import (
    VideoMetadata,
    VideoProcessingService,
)
from backend.app.services.yolo_service import (
    DetectionInstance,
    TrackLifecycleState,
    YOLOSegmentationService,
)

logger = logging.getLogger(__name__)


@dataclass
class TrackSummary:
    track_id: int
    class_id: int
    class_name: str
    observation_count: int
    representative_count: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    best_quality_score: float


@dataclass
class VideoPipelineRunSummary:
    video_job_id: int
    video_metadata: VideoMetadata
    frames_processed: int
    total_detections: int
    total_tracks: int
    representative_observations_count: int
    extracted_rgba_assets_count: int
    flagged_for_review_count: int
    processing_time_sec: float
    track_summaries: List[TrackSummary] = field(default_factory=list)


class VideoExtractionPipelineService:
    """
    Coordinates VideoProcessingService, YOLOSegmentationService (with ByteTrack),
    FrameQualityEngine, and HybridSegmentationService with database persistence.
    Models are loaded once and reused across frames and video jobs.
    """

    def __init__(
        self,
        video_service: Optional[VideoProcessingService] = None,
        yolo_service: Optional[YOLOSegmentationService] = None,
        quality_engine: Optional[FrameQualityEngine] = None,
        segmentation_service: Optional[HybridSegmentationService] = None,
    ):
        self.video_service = video_service or VideoProcessingService()
        self.yolo_service = yolo_service or YOLOSegmentationService()
        self.quality_engine = quality_engine or FrameQualityEngine()
        self.segmentation_service = segmentation_service or HybridSegmentationService()

    def process_video(
        self,
        db: Session,
        video_path: Union[str, Path],
        sample_every_n_frames: Optional[int] = None,
        target_fps: Optional[float] = 5.0,
        max_sampled_frames: Optional[int] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        only_product_candidates: bool = True,
        allowed_class_ids: Optional[Set[int]] = None,
        top_k_per_track: int = 2,
        min_frame_gap: int = 3,
        output_base_dir: Optional[Path] = None,
        existing_job_id: Optional[int] = None,
        finalize_job_status: bool = True,
        catalog_mode: Optional[Union[str, CatalogMode]] = None,
        uniform_coverage: bool = False,
    ) -> VideoPipelineRunSummary:
        """
        Execute the complete Phase 2 pipeline on a video file and persist all records.
        If `existing_job_id` is supplied (e.g. from the background job worker), updates that
        persisted VideoJob in place and cleans any stale non-human observations on retry.
        """
        start_time = time.perf_counter()
        conf_threshold = float(settings.yolo_default_conf if conf_threshold is None else conf_threshold)
        iou_threshold = float(settings.yolo_default_iou if iou_threshold is None else iou_threshold)

        # 1. Validate video & extract metadata (raises VideoValidationError on corrupt/unsupported files)
        meta = self.video_service.validate_and_extract_metadata(video_path)

        if existing_job_id is not None:
            job = db.get(VideoJob, existing_job_id)
            if job is None:
                raise ValueError(f"VideoJob {existing_job_id} not found.")
            # Idempotent cleanup of prior observations/assets/products from an interrupted run on this job
            from sqlalchemy import select
            from backend.app.models.entities import DuplicateCandidate, Product

            for p in list(
                db.scalars(select(Product).where(Product.primary_video_job_id == job.id)).all()
            ):
                db.delete(p)
            for dc in list(
                db.scalars(
                    select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == job.id)
                ).all()
            ):
                db.delete(dc)
            for obs in list(
                db.scalars(
                    select(ProductObservation).where(ProductObservation.video_job_id == job.id)
                ).all()
            ):
                db.delete(obs)
            db.flush()

            job.duration_sec = meta.duration_sec
            job.fps = meta.fps
            job.width = meta.width
            job.height = meta.height
            job.total_frames = meta.total_frames
            job.sampled_frames = 0
            job.detections_count = 0
            job.tracks_count = 0
            job.status = JobStatus.PROCESSING
            job.current_stage = "TRACKING_AND_QUALITY_SCORING"
            job.progress_percent = 15.0
            job.error_message = None
            job.started_at = job.started_at or datetime.now(timezone.utc)
            db.commit()
            db.refresh(job)
        else:
            # Clean up any prior job with identical sha256_hash so direct CLI/test runs remain idempotent
            if meta.sha256_hash:
                from sqlalchemy import select
                from backend.app.models.entities import DuplicateCandidate, Product

                prior_jobs = list(
                    db.scalars(
                        select(VideoJob).where(VideoJob.sha256_hash == meta.sha256_hash)
                    ).all()
                )
                for pj in prior_jobs:
                    for p in list(
                        db.scalars(
                            select(Product).where(Product.primary_video_job_id == pj.id)
                        ).all()
                    ):
                        db.delete(p)
                    for dc in list(
                        db.scalars(
                            select(DuplicateCandidate).where(
                                DuplicateCandidate.video_job_id == pj.id
                            )
                        ).all()
                    ):
                        db.delete(dc)
                    db.delete(pj)
                if prior_jobs:
                    db.commit()

            # 2. Create VideoJob record
            job = VideoJob(
                filename=meta.filename,
                original_filename=meta.original_filename,
                file_path=meta.file_path,
                file_size_bytes=meta.file_size_bytes,
                sha256_hash=meta.sha256_hash,
                mime_type=meta.mime_type,
                duration_sec=meta.duration_sec,
                fps=meta.fps,
                width=meta.width,
                height=meta.height,
                total_frames=meta.total_frames,
                sampled_frames=0,
                status=JobStatus.PROCESSING,
                current_stage="TRACKING_AND_QUALITY_SCORING",
                progress_percent=5.0,
                started_at=datetime.now(timezone.utc),
            )
            db.add(job)
            db.commit()
            db.refresh(job)

        try:
            self.yolo_service.reset_tracker_state()

            # Per-track observation & quality lists
            track_detections: Dict[int, List[DetectionInstance]] = {}
            track_qualities: Dict[int, List[ObservationQualityMetrics]] = {}
            frames_processed = 0
            total_detections = 0

            effective_mode = normalize_catalog_mode(catalog_mode) if catalog_mode is not None else None
            parse_only_candidates = False if effective_mode is not None else only_product_candidates

            frame_stream = self.video_service.iter_sampled_frames(
                file_path=meta.file_path,
                sample_every_n_frames=sample_every_n_frames,
                target_fps=target_fps,
                max_sampled_frames=max_sampled_frames,
                uniform_coverage=uniform_coverage,
            )

            # Pass 1: Stream frames, run YOLO + tracker, and compute quality metrics immediately.
            # Always clear prior predictor trackers so stale tracks/GMC optical flow buffers from
            # earlier videos never leak into the next job on reused workers.
            predictor = getattr(self.yolo_service.model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []
            fallback_counter = {"next_id": 10000}
            target_device = self.yolo_service.device

            use_sparse_predict = bool(sample_every_n_frames is not None and sample_every_n_frames >= 30)
            ov_active_boxes: Dict[int, Tuple[str, Tuple[float, float, float, float]]] = {}
            ov_track_detections: Dict[int, List[DetectionInstance]] = {}
            ov_track_qualities: Dict[int, List[ObservationQualityMetrics]] = {}
            for sample_idx, sample in enumerate(frame_stream):
                frame_bgr = sample.frame_bgr
                h_orig, w_orig = frame_bgr.shape[:2]

                if use_sparse_predict:
                    results = self.yolo_service.model.predict(
                        source=frame_bgr,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        agnostic_nms=True,
                        device=target_device,
                        verbose=False,
                        retina_masks=True,
                    )
                else:
                    results = self.yolo_service.model.track(
                        source=frame_bgr,
                        persist=True,
                        tracker=self.yolo_service.tracker_config,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        agnostic_nms=True,
                        device=target_device,
                        verbose=False,
                        retina_masks=True,
                    )
                res = results[0] if results and len(results) > 0 else None
                detections = self.yolo_service._parse_ultralytics_result(
                    res=res,
                    h_orig=h_orig,
                    w_orig=w_orig,
                    only_product_candidates=parse_only_candidates,
                    allowed_class_ids=allowed_class_ids,
                    frame_index=sample.frame_index,
                    timestamp_sec=sample.timestamp_sec,
                    fallback_track_counter=fallback_counter,
                )

                for det in detections:
                    if effective_mode is not None:
                        elig = classify_coco_eligibility(det.class_name, effective_mode)
                        det.is_coco_product_candidate = (
                            True if not only_product_candidates else elig.is_catalog_candidate
                        )
                    q_metrics = self.quality_engine.evaluate_observation(
                        frame_bgr=frame_bgr,
                        detection=det,
                        peer_detections_in_frame=detections,
                    )
                    tid = det.track_id if det.track_id is not None else -1
                    track_detections.setdefault(tid, []).append(det)
                    track_qualities.setdefault(tid, []).append(q_metrics)

                # Selective V3 open-vocab probe fallback on every 2nd sampled frame for non-COCO products
                if (
                    settings.enable_openvocab_fallback
                    and self.yolo_service.detector_mode == "coco_seg"
                    and not use_sparse_predict
                    and (sample_idx % 2 == 0)
                ):
                    ov_dets = self.yolo_service.detect_openvocab_fallback(
                        frame_bgr=frame_bgr,
                        existing_detections=detections,
                        frame_index=sample.frame_index,
                        timestamp_sec=sample.timestamp_sec,
                    )
                    for ov_det in ov_dets:
                        if effective_mode is not None:
                            elig_ov = classify_coco_eligibility(ov_det.class_name, effective_mode)
                            ov_det.is_coco_product_candidate = (
                                True if not only_product_candidates else elig_ov.is_catalog_candidate
                            )
                        matched_ov_tid: Optional[int] = None
                        best_ov_iou = 0.0
                        for cand_tid, (cand_cls, cand_box) in ov_active_boxes.items():
                            iou_v = self.yolo_service._compute_box_iou(ov_det.bbox_xyxy, cand_box)
                            if iou_v >= 0.30 and iou_v > best_ov_iou:
                                best_ov_iou = iou_v
                                matched_ov_tid = cand_tid
                        if matched_ov_tid is None:
                            fallback_counter["next_id"] += 1
                            matched_ov_tid = fallback_counter["next_id"]
                        ov_det.track_id = matched_ov_tid
                        ov_active_boxes[matched_ov_tid] = (ov_det.class_name, ov_det.bbox_xyxy)
                        ov_q = self.quality_engine.evaluate_observation(
                            frame_bgr=frame_bgr,
                            detection=ov_det,
                            peer_detections_in_frame=detections + ov_dets,
                        )
                        ov_track_detections.setdefault(matched_ov_tid, []).append(ov_det)
                        ov_track_qualities.setdefault(matched_ov_tid, []).append(ov_q)

                frames_processed += 1
                total_detections += len(detections)

            # Accept only multi-frame confirmed (>= 2 probe hits) open-vocab tracks
            for ov_tid, ov_det_list in ov_track_detections.items():
                if len(ov_det_list) >= 2:
                    track_detections[ov_tid] = ov_det_list
                    track_qualities[ov_tid] = ov_track_qualities[ov_tid]
                    total_detections += len(ov_det_list)

            # Split any tracker ID that mixed product candidates with excluded context classes
            # (e.g., shaken bottle in front of laptop/couch backdrop) so context frames cannot
            # outweigh and discard genuine high-confidence product detections in majority voting.
            for tid in list(track_detections.keys()):
                det_list = track_detections[tid]
                qual_list = track_qualities[tid]
                has_prod = any(d.is_coco_product_candidate for d in det_list)
                has_ctx = any(not d.is_coco_product_candidate for d in det_list)
                if has_prod and has_ctx:
                    prod_pairs = [(d, q) for d, q in zip(det_list, qual_list) if d.is_coco_product_candidate]
                    ctx_pairs = [(d, q) for d, q in zip(det_list, qual_list) if not d.is_coco_product_candidate]
                    fallback_counter["next_id"] += 1
                    ctx_tid = fallback_counter["next_id"]
                    track_detections[tid] = [d for d, _ in prod_pairs]
                    track_qualities[tid] = [q for _, q in prod_pairs]
                    for d, _ in ctx_pairs:
                        d.track_id = ctx_tid
                    track_detections[ctx_tid] = [d for d, _ in ctx_pairs]
                    track_qualities[ctx_tid] = [q for _, q in ctx_pairs]

            # 6. Select representative observations for each catalog-eligible track
            job.current_stage = "SELECTING_REPRESENTATIVE_FRAMES"
            job.sampled_frames = frames_processed
            job.detections_count = total_detections
            job.tracks_count = len(track_detections)
            job.progress_percent = 50.0
            db.commit()

            # Map: (track_id, obs_idx_in_track) -> ProductObservation DB entity
            db_observations: Dict[Tuple[int, int], ProductObservation] = {}
            representative_keys: Set[Tuple[int, int]] = set()
            needed_frame_indices: Set[int] = set()
            track_summaries: List[TrackSummary] = []

            for tid, det_list in track_detections.items():
                qual_list = track_qualities[tid]
                eligible_votes = sum(1 for d in det_list if d.is_coco_product_candidate)
                track_is_eligible = (
                    (eligible_votes * 2 >= len(det_list))
                    if effective_mode is not None
                    else True
                )
                maj_class = max(
                    {d.class_name for d in det_list},
                    key=lambda cn: sum(1 for d in det_list if d.class_name == cn),
                )
                elig_info = (
                    classify_coco_eligibility(maj_class, effective_mode)
                    if effective_mode is not None
                    else None
                )
                noise_filtered_reason: Optional[str] = None
                if (
                    track_is_eligible
                    and effective_mode == CatalogMode.PACKAGED_PRODUCTS
                    and only_product_candidates
                ):
                    max_min_dim = max(
                        min(d.bbox_xyxy[2] - d.bbox_xyxy[0], d.bbox_xyxy[3] - d.bbox_xyxy[1])
                        for d in det_list
                    )
                    max_conf = max(d.confidence for d in det_list)
                    if max_min_dim < 44.0:
                        track_is_eligible = False
                        noise_filtered_reason = (
                            f"Filtered narrow sliver detection (min_dim={max_min_dim:.1f}px < 44px)."
                        )
                    elif frames_processed >= 6 and len(det_list) == 1:
                        single_conf_thresh = 0.72 if (frames_processed >= 12 and not use_sparse_predict) else 0.42
                        if max_conf < single_conf_thresh:
                            track_is_eligible = False
                            noise_filtered_reason = (
                                f"Filtered single-frame low-confidence track "
                                f"(conf={max_conf:.2f} < {single_conf_thresh:.2f} across {frames_processed} frames)."
                            )

                rep_indices: Set[int] = set()
                if track_is_eligible:
                    rep_indices = set(
                        self.quality_engine.select_representative_indices(
                            observations=det_list,
                            quality_metrics=qual_list,
                            top_k=top_k_per_track,
                            min_frame_gap=min_frame_gap,
                        )
                    )

                for idx, (det, qm) in enumerate(zip(det_list, qual_list)):
                    is_rep = track_is_eligible and (idx in rep_indices)
                    if is_rep:
                        representative_keys.add((tid, idx))
                        needed_frame_indices.add(det.frame_index)

                    obs_status = (
                        "SELECTED_REPRESENTATIVE"
                        if is_rep
                        else (
                            "DETECTED"
                            if track_is_eligible
                            else ("NOISE_EXCLUDED" if noise_filtered_reason else "CONTEXT_EXCLUDED")
                        )
                    )
                    obs_reason = (
                        noise_filtered_reason
                        if noise_filtered_reason
                        else (
                            elig_info.reason
                            if (not track_is_eligible and elig_info is not None)
                            else None
                        )
                    )

                    obs_row = ProductObservation(
                        video_job_id=job.id,
                        track_id=tid,
                        frame_index=det.frame_index,
                        timestamp_sec=det.timestamp_sec,
                        bbox_x1=round(det.bbox_xyxy[0], 2),
                        bbox_y1=round(det.bbox_xyxy[1], 2),
                        bbox_x2=round(det.bbox_xyxy[2], 2),
                        bbox_y2=round(det.bbox_xyxy[3], 2),
                        coco_class_id=det.class_id,
                        coco_class_name=det.class_name,
                        is_coco_product_candidate=bool(track_is_eligible),
                        detection_confidence=qm.detection_confidence,
                        sharpness_score=qm.sharpness_score,
                        exposure_score=qm.exposure_score,
                        truncation_score=qm.truncation_score,
                        visible_area_ratio=qm.visible_area_ratio,
                        visibility_score=qm.visibility_score,
                        occlusion_score=qm.occlusion_score,
                        quality_score=qm.heuristic_quality_score,
                        is_representative_frame=is_rep,
                        processing_status=obs_status,
                        review_reason=obs_reason,
                        needs_review=False,
                    )
                    db.add(obs_row)
                    db_observations[(tid, idx)] = obs_row

                track_summaries.append(
                    TrackSummary(
                        track_id=tid,
                        class_id=det_list[0].class_id,
                        class_name=det_list[0].class_name,
                        observation_count=len(det_list),
                        representative_count=len(rep_indices),
                        first_timestamp_sec=det_list[0].timestamp_sec,
                        last_timestamp_sec=det_list[-1].timestamp_sec,
                        best_quality_score=max(q.heuristic_quality_score for q in qual_list),
                    )
                )

            db.commit()
            for obs_row in db_observations.values():
                db.refresh(obs_row)

            # 7. Retrieve ONLY the frames needed for representative observations and run Hybrid Segmentation
            job.current_stage = "HYBRID_SEGMENTATION_AND_RGBA_EXTRACTION"
            job.progress_percent = 70.0
            db.commit()

            selected_frames_map: Dict[int, np.ndarray] = {}
            if needed_frame_indices:
                for sample in self.video_service.iter_sampled_frames(
                    file_path=meta.file_path,
                    sample_every_n_frames=sample_every_n_frames,
                    target_fps=target_fps,
                    max_sampled_frames=max_sampled_frames,
                    uniform_coverage=uniform_coverage,
                ):
                    if sample.frame_index in needed_frame_indices:
                        selected_frames_map[sample.frame_index] = sample.frame_bgr
                        if len(selected_frames_map) == len(needed_frame_indices):
                            break

            extracted_rgba_count = 0
            flagged_review_count = 0

            for tid, idx in sorted(representative_keys):
                det = track_detections[tid][idx]
                qm = track_qualities[tid][idx]
                obs_row = db_observations[(tid, idx)]
                frame_bgr = selected_frames_map.get(det.frame_index)
                if frame_bgr is None:
                    continue

                seg_out: HybridSegmentationOutput = (
                    self.segmentation_service.extract_and_segment_observation(
                        frame_bgr=frame_bgr,
                        detection=det,
                        job_id=job.id,
                        observation_id=obs_row.id,
                        output_base_dir=output_base_dir,
                    )
                )

                obs_row.segmentation_iou_agreement = seg_out.agreement_iou
                obs_row.mask_coverage_ratio = seg_out.selected_mask_coverage
                obs_row.mask_is_valid = seg_out.mask_is_valid
                obs_row.segmentation_model_used = seg_out.segmentation_model_used
                obs_row.source_frame_path = seg_out.source_frame_path
                obs_row.original_crop_path = seg_out.original_crop_path
                obs_row.segmentation_mask_path = seg_out.segmentation_mask_path
                obs_row.rgba_asset_path = seg_out.rgba_asset_path
                obs_row.needs_review = seg_out.needs_review
                obs_row.review_reason = seg_out.review_reason
                obs_row.processing_status = (
                    "FLAGGED_FOR_REVIEW" if seg_out.needs_review else "SEGMENTED"
                )

                if seg_out.needs_review:
                    flagged_review_count += 1

                # Create persistent ProductAsset records for SOURCE_FRAME, ORIGINAL_CROP, SEGMENTATION_MASK, RGBA_CUTOUT
                h_frame, w_frame = frame_bgr.shape[:2]
                assets_to_add = [
                    ProductAsset(
                        observation_id=obs_row.id,
                        video_job_id=job.id,
                        asset_type=AssetType.SOURCE_FRAME,
                        file_path=seg_out.source_frame_path,
                        width=w_frame,
                        height=h_frame,
                        channels=3,
                        has_alpha_channel=False,
                        file_size_bytes=Path(seg_out.source_frame_path).stat().st_size,
                        quality_score=qm.heuristic_quality_score,
                        is_primary=False,
                        source_timestamp_sec=det.timestamp_sec,
                    ),
                    ProductAsset(
                        observation_id=obs_row.id,
                        video_job_id=job.id,
                        asset_type=AssetType.ORIGINAL_CROP,
                        file_path=seg_out.original_crop_path,
                        width=seg_out.width,
                        height=seg_out.height,
                        channels=3,
                        has_alpha_channel=False,
                        file_size_bytes=Path(seg_out.original_crop_path).stat().st_size,
                        quality_score=qm.heuristic_quality_score,
                        is_primary=False,
                        source_timestamp_sec=det.timestamp_sec,
                    ),
                    ProductAsset(
                        observation_id=obs_row.id,
                        video_job_id=job.id,
                        asset_type=AssetType.SEGMENTATION_MASK,
                        file_path=seg_out.segmentation_mask_path,
                        width=seg_out.width,
                        height=seg_out.height,
                        channels=1,
                        has_alpha_channel=False,
                        file_size_bytes=Path(seg_out.segmentation_mask_path).stat().st_size,
                        quality_score=qm.heuristic_quality_score,
                        is_primary=False,
                        source_timestamp_sec=det.timestamp_sec,
                    ),
                    ProductAsset(
                        observation_id=obs_row.id,
                        video_job_id=job.id,
                        asset_type=AssetType.RGBA_CUTOUT,
                        file_path=seg_out.rgba_asset_path,
                        width=seg_out.width,
                        height=seg_out.height,
                        channels=4,
                        has_alpha_channel=True,
                        file_size_bytes=seg_out.rgba_file_size_bytes,
                        sha256_hash=seg_out.rgba_sha256,
                        quality_score=qm.heuristic_quality_score,
                        is_primary=True,
                        source_timestamp_sec=det.timestamp_sec,
                    ),
                ]
                db.add_all(assets_to_add)
                extracted_rgba_count += 1

            elapsed_sec = round(time.perf_counter() - start_time, 4)
            job.processing_time_sec = elapsed_sec
            if finalize_job_status:
                job.status = JobStatus.COMPLETED
                job.current_stage = "COMPLETED"
                job.progress_percent = 100.0
                job.completed_at = datetime.now(timezone.utc)
            else:
                job.current_stage = "EXTRACTION_COMPLETE"
                job.progress_percent = 65.0
            db.commit()

            return VideoPipelineRunSummary(
                video_job_id=job.id,
                video_metadata=meta,
                frames_processed=frames_processed,
                total_detections=total_detections,
                total_tracks=len(track_detections),
                representative_observations_count=len(representative_keys),
                extracted_rgba_assets_count=extracted_rgba_count,
                flagged_for_review_count=flagged_review_count,
                processing_time_sec=elapsed_sec,
                track_summaries=track_summaries,
            )
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.current_stage = "FAILED"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
            raise
