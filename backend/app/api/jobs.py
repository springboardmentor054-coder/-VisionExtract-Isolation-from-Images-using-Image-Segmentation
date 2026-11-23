"""
Video Upload, Job Lifecycle, Progress & Retry Endpoints (`backend/app/api/jobs.py`).
"""

import hashlib
import os
from pathlib import Path
import shutil
from typing import Annotated, Any, Dict, List, Optional

import cv2
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.security import (
    require_api_auth,
    require_asset_or_export_auth,
    require_review_auth,
    resolve_safe_asset_path,
    sanitize_filename,
    validate_video_magic_bytes,
)
from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models.entities import (
    AgentExecutionLog,
    AssetType,
    CorrectionHistory,
    DuplicateCandidate,
    JobStatus,
    Product,
    ProductAsset,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.schemas.catalog import (
    DuplicateCandidateResponse,
    JobProgressResponse,
    ProductAssetResponse,
    ProductObservationResponse,
    VideoJobCreate,
    VideoJobResponse,
    VideoUploadResponse,
)
from backend.app.services.catalog_eligibility import (
    CATALOG_MODE_DESCRIPTIONS,
    normalize_catalog_mode,
)
from backend.app.services.job_worker import (
    JobConflictError,
    PersistentVideoWorker,
    default_worker,
)
from backend.app.services.video_service import (
    EXTENSION_MIME_MAP,
    VideoProcessingService,
    VideoValidationError,
)

router = APIRouter(prefix="/api/v1", tags=["Video Jobs"])

_active_worker: PersistentVideoWorker = default_worker


def get_worker() -> PersistentVideoWorker:
    return _active_worker


def set_worker(worker: PersistentVideoWorker) -> None:
    global _active_worker
    _active_worker = worker


@router.post(
    "/videos/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_video(
    file: UploadFile = File(...),
    target_fps: float = Form(default=4.0, gt=0.1, le=60.0),
    max_sampled_frames: int = Form(default=24, ge=1, le=500),
    conf_threshold: float = Form(default=0.20, ge=0.05, le=0.95),
    only_product_candidates: bool = Form(default=True),
    catalog_mode: str = Form(default="packaged_products"),
    detector_mode: Optional[str] = Form(default=None),
    allow_duplicate: bool = Form(default=False),
    db: Session = Depends(get_db),
    worker: PersistentVideoWorker = Depends(get_worker),
    _auth: str = Depends(require_api_auth),
) -> VideoUploadResponse:
    """
    Validate and store an uploaded product video, create a persistent VideoJob,
    prevent duplicate concurrent processing, and enqueue background execution.
    """
    original_name = file.filename or "uploaded_video.mp4"
    safe_name = sanitize_filename(original_name)
    ext = Path(safe_name).suffix.lower()

    if int(max_sampled_frames) > int(settings.max_allowed_sampled_frames):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Requested max_sampled_frames ({max_sampled_frames}) exceeds configured cap "
                f"({settings.max_allowed_sampled_frames})."
            ),
        )

    if settings.max_active_queued_jobs > 0:
        active_count = db.scalars(
            select(VideoJob.id).where(
                VideoJob.status.in_(
                    [JobStatus.PENDING, JobStatus.VALIDATING, JobStatus.PROCESSING]
                )
            )
        ).all()
        if len(active_count) >= settings.max_active_queued_jobs:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Processing queue is at public-demo capacity ({settings.max_active_queued_jobs} active jobs). "
                    "Please retry once a queued job completes."
                ),
            )

    upload_dir = settings.storage_dir / "videos"
    upload_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(upload_dir).free < 256 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail="Insufficient disk space available for video ingestion.",
        )
    dest_path = (upload_dir / safe_name).resolve()

    hasher = hashlib.sha256()
    total_bytes = 0
    header_buf = bytearray()

    try:
        with open(dest_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_size_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded video exceeds max limit of {settings.max_upload_size_bytes // (1024*1024)} MB.",
                    )
                if len(header_buf) < 64:
                    header_buf.extend(chunk[: 64 - len(header_buf)])
                hasher.update(chunk)
                out_f.write(chunk)

        validate_video_magic_bytes(bytes(header_buf), ext)
        sha256_hex = hasher.hexdigest()

        # Validate OpenCV video decodability before accepting into the queue
        vid_svc = VideoProcessingService()
        try:
            meta = vid_svc.validate_and_extract_metadata(
                dest_path, original_filename=Path(original_name).name, compute_hash=False
            )
        except VideoValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        # Duplicate-job prevention by SHA-256 hash
        if not allow_duplicate:
            existing_job = db.scalar(
                select(VideoJob)
                .where(
                    VideoJob.sha256_hash == sha256_hex,
                    VideoJob.status.in_(
                        [
                            JobStatus.PENDING,
                            JobStatus.VALIDATING,
                            JobStatus.PROCESSING,
                            JobStatus.COMPLETED,
                        ]
                    ),
                )
                .order_by(VideoJob.id.desc())
                .limit(1)
            )
            if existing_job is not None:
                if dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                return VideoUploadResponse(
                    job=VideoJobResponse.model_validate(existing_job),
                    is_duplicate=True,
                    duplicate_of_job_id=existing_job.id,
                    message=(
                        f"Duplicate video detected (sha256={sha256_hex[:12]}...); "
                        f"returning existing VideoJob {existing_job.id} ({existing_job.status.value}) "
                        "to prevent redundant concurrent/duplicate processing."
                    ),
                )

        resolved_det_mode = (detector_mode or settings.detector_mode or "coco_seg").strip().lower()
        from backend.app.services.yolo_service import YOLOSegmentationService
        if resolved_det_mode not in YOLOSegmentationService.VALID_DETECTOR_MODES:
            resolved_det_mode = settings.detector_mode

        job = VideoJob(
            filename=safe_name,
            original_filename=Path(original_name).name,
            file_path=str(dest_path),
            file_size_bytes=total_bytes,
            sha256_hash=sha256_hex,
            mime_type=EXTENSION_MIME_MAP.get(ext, file.content_type or "video/mp4"),
            duration_sec=meta.duration_sec,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
            total_frames=meta.total_frames,
            sampled_frames=0,
            status=JobStatus.PENDING,
            current_stage="QUEUED",
            progress_percent=0.0,
            processing_params_json={
                "target_fps": float(target_fps),
                "max_sampled_frames": int(max_sampled_frames),
                "conf_threshold": float(conf_threshold),
                "only_product_candidates": bool(only_product_candidates),
                "catalog_mode": normalize_catalog_mode(catalog_mode).value,
                "detector_mode": resolved_det_mode,
            },
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        worker.notify()

        return VideoUploadResponse(
            job=VideoJobResponse.model_validate(job),
            is_duplicate=False,
            duplicate_of_job_id=None,
            message=f"Video accepted and queued as VideoJob {job.id}.",
        )
    except HTTPException:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest uploaded video: {exc}",
        ) from exc


@router.post(
    "/jobs",
    response_model=VideoJobResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_video_job(
    payload: VideoJobCreate,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_api_auth),
) -> VideoJob:
    job = VideoJob(**payload.model_dump())
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


@router.get("/jobs", response_model=List[VideoJobResponse])
def list_video_jobs(
    status_filter: Annotated[Optional[JobStatus], Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    db: Session = Depends(get_db),
) -> List[VideoJob]:
    stmt = (
        select(VideoJob)
        .order_by(VideoJob.created_at.desc(), VideoJob.id.desc())
        .offset(offset)
        .limit(limit)
    )
    if status_filter is not None:
        stmt = stmt.where(VideoJob.status == status_filter)
    return list(db.scalars(stmt).all())


@router.get("/jobs/{job_id}", response_model=VideoJobResponse)
def get_video_job(job_id: int, db: Session = Depends(get_db)) -> VideoJob:
    job = db.get(VideoJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    return job


@router.get("/jobs/{job_id}/progress", response_model=JobProgressResponse)
def get_video_job_progress(
    job_id: int, db: Session = Depends(get_db)
) -> JobProgressResponse:
    job = db.get(VideoJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    return JobProgressResponse(
        job_id=job.id,
        status=job.status,
        current_stage=job.current_stage,
        progress_percent=job.progress_percent,
        retry_count=job.retry_count,
        max_retries=job.max_retries,
        worker_lock_id=job.worker_lock_id,
        sampled_frames=job.sampled_frames,
        detections_count=job.detections_count,
        tracks_count=job.tracks_count,
        processing_time_sec=job.processing_time_sec,
        error_message=job.error_message,
        updated_at=job.updated_at,
    )


@router.post("/jobs/{job_id}/retry", response_model=VideoJobResponse)
def retry_video_job(
    job_id: int,
    db: Session = Depends(get_db),
    worker: PersistentVideoWorker = Depends(get_worker),
    _auth: str = Depends(require_api_auth),
) -> VideoJob:
    try:
        return worker.retry_job(db, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=VideoJobResponse)
def cancel_video_job(
    job_id: int,
    db: Session = Depends(get_db),
    worker: PersistentVideoWorker = Depends(get_worker),
    _auth: str = Depends(require_api_auth),
) -> VideoJob:
    try:
        return worker.cancel_job(db, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/observations",
    response_model=List[ProductObservationResponse],
)
def list_job_observations(
    job_id: int,
    representative_only: bool = False,
    limit: int = Query(default=500, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[ProductObservation]:
    if db.get(VideoJob, job_id) is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    stmt = (
        select(ProductObservation)
        .where(ProductObservation.video_job_id == job_id)
        .order_by(ProductObservation.frame_index.asc(), ProductObservation.id.asc())
        .offset(offset)
        .limit(limit)
    )
    if representative_only:
        stmt = stmt.where(ProductObservation.is_representative_frame.is_(True))
    return list(db.scalars(stmt).all())


@router.get(
    "/jobs/{job_id}/assets",
    response_model=List[ProductAssetResponse],
)
def list_job_assets(
    job_id: int,
    limit: int = Query(default=500, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[ProductAsset]:
    if db.get(VideoJob, job_id) is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    stmt = (
        select(ProductAsset)
        .where(ProductAsset.video_job_id == job_id)
        .order_by(ProductAsset.id.asc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


@router.get("/catalog-modes")
def list_catalog_modes() -> Dict[str, Any]:
    return {"modes": CATALOG_MODE_DESCRIPTIONS}


@router.get("/jobs/{job_id}/video")
def stream_job_video(
    job_id: int,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_asset_or_export_auth),
) -> FileResponse:
    job = db.get(VideoJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    safe_path = resolve_safe_asset_path(job.file_path)
    return FileResponse(
        path=str(safe_path),
        media_type=job.mime_type or "video/mp4",
        filename=job.original_filename or safe_path.name,
    )


@router.get("/jobs/{job_id}/summary")
def get_job_processing_summary(
    job_id: int,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Compute complete job-level processing, catalog eligibility, segmentation quality-gate,
    track, duplicate, and agent execution summary directly from persisted SQLite records.
    """
    job = db.get(VideoJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")

    obs_rows = list(
        db.scalars(
            select(ProductObservation)
            .where(ProductObservation.video_job_id == job_id)
            .order_by(ProductObservation.frame_index.asc(), ProductObservation.id.asc())
        ).all()
    )
    all_prods = list(
        db.scalars(
            select(Product)
            .where(Product.primary_video_job_id == job_id)
            .order_by(Product.id.asc())
        ).all()
    )
    active_prods = [p for p in all_prods if not p.is_archived]
    dup_rows = list(
        db.scalars(
            select(DuplicateCandidate)
            .where(DuplicateCandidate.video_job_id == job_id)
            .order_by(DuplicateCandidate.composite_similarity.desc())
        ).all()
    )
    agent_logs = list(
        db.scalars(
            select(AgentExecutionLog)
            .where(AgentExecutionLog.video_job_id == job_id)
            .order_by(AgentExecutionLog.id.asc())
        ).all()
    )

    obs_by_track: Dict[int, List[ProductObservation]] = {}
    timeline_map: Dict[int, Dict[str, Any]] = {}
    for o in obs_rows:
        tid = o.track_id if o.track_id is not None else o.id
        obs_by_track.setdefault(tid, []).append(o)
        entry = timeline_map.setdefault(
            o.frame_index,
            {
                "frame_index": o.frame_index,
                "timestamp_sec": o.timestamp_sec,
                "detections": 0,
                "catalog_detections": 0,
                "context_detections": 0,
            },
        )
        entry["detections"] += 1
        if o.is_coco_product_candidate:
            entry["catalog_detections"] += 1
        else:
            entry["context_detections"] += 1

    prod_by_id = {p.id: p for p in active_prods}
    tracks_summary: List[Dict[str, Any]] = []
    catalog_candidate_tracks = 0
    context_tracks = 0

    for tid, items in sorted(obs_by_track.items()):
        is_candidate = any(i.is_coco_product_candidate for i in items)
        if is_candidate:
            catalog_candidate_tracks += 1
        else:
            context_tracks += 1
        linked_prod_id = next((i.product_id for i in items if i.product_id in prod_by_id), None)
        linked_prod = prod_by_id.get(linked_prod_id) if linked_prod_id else None
        rep_obs = next((i for i in items if i.is_representative_frame), max(items, key=lambda i: i.quality_score))
        maj_class = max(
            {i.coco_class_name for i in items},
            key=lambda cn: sum(1 for i in items if i.coco_class_name == cn),
        )
        q_summary = (linked_prod.quality_summary_json or {}) if linked_prod else {}
        tracks_summary.append(
            {
                "track_id": tid,
                "category": maj_class,
                "is_catalog_candidate": is_candidate,
                "role": "CATALOG_CANDIDATE" if is_candidate else "CONTEXT_OBJECT",
                "observation_count": len(items),
                "first_frame_index": items[0].frame_index,
                "last_frame_index": items[-1].frame_index,
                "first_timestamp_sec": items[0].timestamp_sec,
                "last_timestamp_sec": items[-1].timestamp_sec,
                "mean_confidence": round(sum(i.detection_confidence for i in items) / max(1, len(items)), 4),
                "representative_observation_id": rep_obs.id,
                "product_id": linked_prod.id if linked_prod else None,
                "review_status": linked_prod.review_status.value if linked_prod else None,
                "quality_gate_status": q_summary.get("quality_gate_status"),
            }
        )

    catalog_ready_count = sum(
        1 for p in active_prods if (p.quality_summary_json or {}).get("quality_gate_status") == "CATALOG_READY"
    )
    extraction_failed_count = sum(
        1 for p in active_prods if (p.quality_summary_json or {}).get("quality_gate_status") == "EXTRACTION_FAILED"
    )
    needs_review_prods = sum(
        1
        for p in active_prods
        if p.review_status in (ReviewStatus.NEEDS_REVIEW, ReviewStatus.PENDING_REVIEW)
    )
    approved_prods = sum(1 for p in active_prods if p.review_status == ReviewStatus.APPROVED)
    rejected_prods = sum(1 for p in active_prods if p.review_status == ReviewStatus.REJECTED)

    agent_retries = sum(
        1
        for log in agent_logs
        if log.retry_number > 0
        or log.selected_action in ("retry_segmentation", "rerun_ocr", "select_alternative_frame")
    )
    agent_escalations = sum(
        1 for log in agent_logs if log.state_after in ("ESCALATED_TO_HUMAN_REVIEW", "FAILED_ESCALATED")
    )

    params = dict(job.processing_params_json or {})
    return {
        "job": VideoJobResponse.model_validate(job),
        "catalog_mode": params.get("catalog_mode", "packaged_products"),
        "total_frames": job.total_frames or 0,
        "sampled_frames": job.sampled_frames,
        "detection_count": len(obs_rows),
        "unique_tracks": len(obs_by_track),
        "catalog_candidates": catalog_candidate_tracks,
        "context_objects": context_tracks,
        "quality_gated_products": len(active_prods),
        "catalog_ready_products": catalog_ready_count,
        "extraction_failed_products": extraction_failed_count,
        "review_required_products": needs_review_prods,
        "approved_products": approved_prods,
        "rejected_products": rejected_prods,
        "agent_steps": len(agent_logs),
        "agent_retries": agent_retries,
        "agent_escalations": agent_escalations,
        "processing_time_sec": job.processing_time_sec,
        "sampled_timeline": sorted(timeline_map.values(), key=lambda x: x["frame_index"]),
        "tracks": tracks_summary,
        "duplicate_candidates": [DuplicateCandidateResponse.model_validate(d) for d in dup_rows],
    }


class TrackEligibilityOverrideRequest(BaseModel):
    is_catalog_candidate: bool
    reviewer: str = Field(default="human_reviewer", min_length=1, max_length=128)
    reason: str = Field(default="Manual catalog eligibility override", min_length=1, max_length=500)


@router.post("/jobs/{job_id}/tracks/{track_id}/eligibility")
def override_track_eligibility(
    job_id: int,
    track_id: int,
    payload: TrackEligibilityOverrideRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> Dict[str, Any]:
    """
    Allow human reviewers to override catalog eligibility for any tracked object:
    - Promote a `CONTEXT_OBJECT` track into the catalog (extracting assets/attributes on demand if missing).
    - Move a `CATALOG_CANDIDATE` track to `CONTEXT_OBJECT` (archiving linked Product while preserving all observations/assets).
    """
    job = db.get(VideoJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")

    track_obs = list(
        db.scalars(
            select(ProductObservation)
            .where(
                ProductObservation.video_job_id == job_id,
                ProductObservation.track_id == track_id,
            )
            .order_by(ProductObservation.quality_score.desc())
        ).all()
    )
    if not track_obs:
        raise HTTPException(
            status_code=404,
            detail=f"Track #{track_id} not found on VideoJob {job_id}",
        )

    # Locate any existing Product linked to this track
    existing_prod: Optional[Product] = None
    linked_pid = next((o.product_id for o in track_obs if o.product_id is not None), None)
    if linked_pid is not None:
        existing_prod = db.get(Product, linked_pid)

    if not payload.is_catalog_candidate:
        for o in track_obs:
            o.is_coco_product_candidate = False
            if o.processing_status != "CONTEXT_EXCLUDED":
                o.processing_status = "CONTEXT_EXCLUDED"
            o.review_reason = f"Excluded to context by {payload.reviewer}: {payload.reason}"
        if existing_prod is not None:
            prev_status = existing_prod.review_status.value
            existing_prod.is_archived = True
            existing_prod.review_status = ReviewStatus.REJECTED
            existing_prod.review_reason = f"Excluded to context by {payload.reviewer}: {payload.reason}"
            existing_prod.version += 1
            ev_meta = dict(existing_prod.identity_evidence_json or {})
            ev_meta["catalog_role"] = "CONTEXT_OBJECT"
            ev_meta["eligibility_overridden"] = True
            existing_prod.identity_evidence_json = ev_meta
            db.add(
                CorrectionHistory(
                    product_id=existing_prod.id,
                    field_name="catalog_eligibility",
                    previous_value="CATALOG_CANDIDATE",
                    new_value="CONTEXT_OBJECT",
                    correction_reason=payload.reason,
                    corrected_by=payload.reviewer,
                    previous_review_status=prev_status,
                    new_review_status=ReviewStatus.REJECTED.value,
                )
            )
        db.commit()
        return {
            "job_id": job_id,
            "track_id": track_id,
            "is_catalog_candidate": False,
            "role": "CONTEXT_OBJECT",
            "product_id": existing_prod.id if existing_prod else None,
        }

    # Promoting track to CATALOG_CANDIDATE
    best_obs = next((o for o in track_obs if o.is_representative_frame), track_obs[0])

    if existing_prod is not None:
        for o in track_obs:
            o.is_coco_product_candidate = True
            if o.processing_status == "CONTEXT_EXCLUDED":
                o.processing_status = "SELECTED_REPRESENTATIVE" if o.is_representative_frame else "DETECTED"
        best_obs.is_representative_frame = True
        prev_status = existing_prod.review_status.value
        existing_prod.is_archived = False
        existing_prod.review_status = ReviewStatus.NEEDS_REVIEW
        existing_prod.review_reason = f"Promoted from context by {payload.reviewer}: {payload.reason}"
        existing_prod.version += 1
        ev_meta = dict(existing_prod.identity_evidence_json or {})
        ev_meta["catalog_role"] = "CATALOG_CANDIDATE"
        ev_meta["eligibility_overridden"] = True
        existing_prod.identity_evidence_json = ev_meta
        db.add(
            CorrectionHistory(
                product_id=existing_prod.id,
                field_name="catalog_eligibility",
                previous_value="CONTEXT_OBJECT",
                new_value="CATALOG_CANDIDATE",
                correction_reason=payload.reason,
                corrected_by=payload.reviewer,
                previous_review_status=prev_status,
                new_review_status=ReviewStatus.NEEDS_REVIEW.value,
            )
        )
        db.commit()
        return {
            "job_id": job_id,
            "track_id": track_id,
            "is_catalog_candidate": True,
            "role": "CATALOG_CANDIDATE",
            "product_id": existing_prod.id,
        }

    # Snapshot scalar metadata before closing the read transaction so we NEVER hold
    # an open SQLite transaction while waiting for or executing GPU segmentation.
    best_obs_id = int(best_obs.id)
    best_frame_index = int(best_obs.frame_index)
    best_class_id = int(best_obs.coco_class_id or 0)
    best_class_name = str(best_obs.coco_class_name)
    best_det_conf = float(best_obs.detection_confidence or 0.0)
    best_bbox_xyxy = (
        float(best_obs.bbox_x1),
        float(best_obs.bbox_y1),
        float(best_obs.bbox_x2),
        float(best_obs.bbox_y2),
    )
    best_area_ratio = float(best_obs.visible_area_ratio or 0.0)
    best_timestamp_sec = float(best_obs.timestamp_sec or 0.0)
    job_file_path = str(job.file_path)
    needs_on_demand_seg = (
        (not best_obs.rgba_asset_path or not Path(best_obs.rgba_asset_path).exists())
        and Path(job_file_path).exists()
    )

    seg_out = None
    frame_dims: Optional[tuple[int, int]] = None
    if needs_on_demand_seg:
        from backend.app.services.gpu_coordinator import (
            GPUExecutionBusyError,
            get_shared_segmentation_service,
            gpu_execution_lock,
        )
        from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
        from backend.app.services.yolo_service import DetectionInstance

        # Release the read transaction before video I/O and GPU serialization wait
        db.rollback()

        cap = cv2.VideoCapture(job_file_path)
        frame_bgr = None
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, best_frame_index)
            ok, frame_bgr = cap.read()
            if not ok:
                frame_bgr = None
        finally:
            cap.release()

        if frame_bgr is not None:
            h_f, w_f = frame_bgr.shape[:2]
            frame_dims = (h_f, w_f)
            bbox_mask = HybridSegmentationService.build_bbox_fallback_mask(
                best_bbox_xyxy, frame_h=h_f, frame_w=w_f
            )
            det = DetectionInstance(
                detection_index=0,
                class_id=best_class_id,
                class_name=best_class_name,
                is_coco_product_candidate=True,
                confidence=best_det_conf,
                bbox_xyxy=best_bbox_xyxy,
                bbox_xywh=(
                    best_bbox_xyxy[0],
                    best_bbox_xyxy[1],
                    max(0.0, best_bbox_xyxy[2] - best_bbox_xyxy[0]),
                    max(0.0, best_bbox_xyxy[3] - best_bbox_xyxy[1]),
                ),
                area_ratio=best_area_ratio,
                instance_mask=bbox_mask,
                has_instance_mask=False,
                track_id=track_id,
                frame_index=best_frame_index,
                timestamp_sec=best_timestamp_sec,
            )
            try:
                with gpu_execution_lock("track_promotion_segmentation", timeout_sec=30.0):
                    seg_svc = get_shared_segmentation_service()
                    seg_out = seg_svc.extract_and_segment_observation(
                        frame_bgr=frame_bgr,
                        detection=det,
                        job_id=job_id,
                        observation_id=best_obs_id,
                    )
            except GPUExecutionBusyError as busy_err:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(busy_err),
                    headers={"Retry-After": "5"},
                ) from busy_err
            except Exception as seg_err:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="On-demand track segmentation failed; please retry.",
                ) from seg_err

        # Re-fetch fresh ORM instances for the short atomic write transaction
        job = db.get(VideoJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
        track_obs = list(
            db.scalars(
                select(ProductObservation)
                .where(
                    ProductObservation.video_job_id == job_id,
                    ProductObservation.track_id == track_id,
                )
                .order_by(ProductObservation.quality_score.desc())
            ).all()
        )
        best_obs = next((o for o in track_obs if o.id == best_obs_id), track_obs[0])

    for o in track_obs:
        o.is_coco_product_candidate = True
        if o.processing_status == "CONTEXT_EXCLUDED":
            o.processing_status = "SELECTED_REPRESENTATIVE" if o.is_representative_frame else "DETECTED"
    best_obs.is_representative_frame = True

    mask_source_label = "existing_asset"
    if seg_out is not None and frame_dims is not None:
        h_f, w_f = frame_dims
        mask_source_label = getattr(seg_out, "mask_source", "estimated_bbox_fallback")
        best_obs.source_frame_path = seg_out.source_frame_path
        best_obs.original_crop_path = seg_out.original_crop_path
        best_obs.segmentation_mask_path = seg_out.segmentation_mask_path
        best_obs.rgba_asset_path = seg_out.rgba_asset_path
        best_obs.segmentation_iou_agreement = seg_out.agreement_iou
        best_obs.mask_coverage_ratio = seg_out.selected_mask_coverage
        best_obs.mask_is_valid = seg_out.mask_is_valid
        best_obs.segmentation_model_used = seg_out.segmentation_model_used
        best_obs.processing_status = "SEGMENTED"

        db.add_all(
            [
                ProductAsset(
                    observation_id=best_obs.id,
                    video_job_id=job.id,
                    asset_type=AssetType.SOURCE_FRAME,
                    file_path=seg_out.source_frame_path,
                    width=w_f,
                    height=h_f,
                    channels=3,
                    has_alpha_channel=False,
                    file_size_bytes=Path(seg_out.source_frame_path).stat().st_size,
                    quality_score=best_obs.quality_score,
                    is_primary=False,
                    source_timestamp_sec=best_obs.timestamp_sec,
                ),
                ProductAsset(
                    observation_id=best_obs.id,
                    video_job_id=job.id,
                    asset_type=AssetType.ORIGINAL_CROP,
                    file_path=seg_out.original_crop_path,
                    width=seg_out.width,
                    height=seg_out.height,
                    channels=3,
                    has_alpha_channel=False,
                    file_size_bytes=Path(seg_out.original_crop_path).stat().st_size,
                    quality_score=best_obs.quality_score,
                    is_primary=False,
                    source_timestamp_sec=best_obs.timestamp_sec,
                ),
                ProductAsset(
                    observation_id=best_obs.id,
                    video_job_id=job.id,
                    asset_type=AssetType.SEGMENTATION_MASK,
                    file_path=seg_out.segmentation_mask_path,
                    width=seg_out.width,
                    height=seg_out.height,
                    channels=1,
                    has_alpha_channel=False,
                    file_size_bytes=Path(seg_out.segmentation_mask_path).stat().st_size,
                    quality_score=best_obs.quality_score,
                    is_primary=False,
                    source_timestamp_sec=best_obs.timestamp_sec,
                ),
                ProductAsset(
                    observation_id=best_obs.id,
                    video_job_id=job.id,
                    asset_type=AssetType.RGBA_CUTOUT,
                    file_path=seg_out.rgba_asset_path,
                    width=seg_out.width,
                    height=seg_out.height,
                    channels=4,
                    has_alpha_channel=True,
                    file_size_bytes=seg_out.rgba_file_size_bytes,
                    sha256_hash=seg_out.rgba_sha256,
                    quality_score=best_obs.quality_score,
                    is_primary=True,
                    source_timestamp_sec=best_obs.timestamp_sec,
                ),
            ]
        )
        db.flush()

    from backend.app.services.quality_engine import QualityAndReliabilityEngine

    qe = QualityAndReliabilityEngine()
    crop_w = int(round(max(0.0, best_obs.bbox_x2 - best_obs.bbox_x1)))
    crop_h = int(round(max(0.0, best_obs.bbox_y2 - best_obs.bbox_y1)))
    seg_gate = qe.evaluate_segmentation_quality_gate(
        mask_is_valid=best_obs.mask_is_valid,
        mask_coverage_ratio=best_obs.mask_coverage_ratio,
        border_leakage_ratio=seg_out.border_leakage_ratio if seg_out is not None else 0.0,
        truncation_score=best_obs.truncation_score,
        sharpness_score=best_obs.sharpness_score,
        exposure_score=best_obs.exposure_score,
        visibility_score=best_obs.visibility_score,
        agreement_iou=best_obs.segmentation_iou_agreement,
        visible_area_ratio=best_obs.visible_area_ratio,
        min_crop_dim_px=min(crop_w, crop_h) if crop_w > 0 and crop_h > 0 else None,
    )

    # Conservative identity confidence for unverified promoted tracks:
    # detection confidence != verified product identity confidence.
    unverified_identity_conf = round(
        min(0.35, max(0.0, float(best_obs.detection_confidence or 0.0) * 0.35)),
        4,
    )

    new_prod = Product(
        canonical_name=f"{best_obs.coco_class_name.title()} (Promoted Track #{track_id})",
        category=best_obs.coco_class_name,
        brand="unknown",
        description=f"Promoted from context track #{track_id} on VideoJob #{job.id}: {payload.reason}",
        is_verified_identity=False,
        source_track_ids_json=[track_id],
        representative_observation_id=best_obs.id,
        representative_image_path=best_obs.rgba_asset_path or best_obs.original_crop_path,
        identity_evidence_json={
            "catalog_role": "CATALOG_CANDIDATE",
            "eligibility_overridden": True,
            "promoted_by": payload.reviewer,
            "detection_confidence": round(float(best_obs.detection_confidence or 0.0), 4),
            "product_identity_confidence": unverified_identity_conf,
            "mask_source": mask_source_label,
        },
        quality_summary_json={
            "quality_gate_status": seg_gate.status.value,
            "quality_gate": seg_gate.to_dict(),
            "mask_source": mask_source_label,
        },
        review_status=ReviewStatus.NEEDS_REVIEW,
        review_reason=f"Promoted from context by {payload.reviewer}: {payload.reason}",
        overall_confidence=best_obs.quality_score,
        identity_confidence=unverified_identity_conf,
        ocr_confidence=best_obs.ocr_confidence,
        segmentation_quality_score=best_obs.segmentation_iou_agreement or 0.0,
        primary_video_job_id=job.id,
        observation_count=len(track_obs),
    )
    db.add(new_prod)
    db.flush()
    for o in track_obs:
        o.product_id = new_prod.id
        for a in o.assets:
            a.product_id = new_prod.id
    db.add(
        CorrectionHistory(
            product_id=new_prod.id,
            field_name="catalog_eligibility",
            previous_value="CONTEXT_OBJECT",
            new_value="CATALOG_CANDIDATE",
            correction_reason=payload.reason,
            corrected_by=payload.reviewer,
            previous_review_status=ReviewStatus.NEEDS_REVIEW.value,
            new_review_status=ReviewStatus.NEEDS_REVIEW.value,
        )
    )
    db.commit()
    return {
        "job_id": job_id,
        "track_id": track_id,
        "is_catalog_candidate": True,
        "role": "CATALOG_CANDIDATE",
        "product_id": new_prod.id,
    }
