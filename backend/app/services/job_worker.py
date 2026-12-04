"""
Durable SQLite-Backed Background Job Worker (`backend/app/services/job_worker.py`).

Why FastAPI BackgroundTasks Alone Is Insufficient:
`fastapi.BackgroundTasks` holds tasks purely in-memory on the active HTTP request's ASGI
event loop. If the server restarts or crashes mid-job, queued/in-flight tasks vanish with no
persistent recovery mechanism, and multiple worker threads/processes have no database-level
mutual exclusion lock.

Architecture Implemented Here:
- Persistent job queue backed by the `video_jobs` table in SQLite (WAL mode).
- Atomic conditional SQL lock acquisition (`claim_job`) using `worker_lock_id` and `locked_at`
  so two workers can never claim or process the same `job_id` simultaneously.
- Dedicated single-GPU-safe daemon worker thread (`ThreadPoolExecutor(max_workers=1)`) that
  runs all CV/OCR/Agent stages completely outside the HTTP request lifecycle.
- Startup crash/restart recovery (`recover_stale_jobs`) that detects orphaned `VALIDATING` or
  `PROCESSING` jobs from an unclean shutdown, releases stale locks, and safely re-queues
  them (or marks `FAILED` if `retry_count >= max_retries`).
- Explicit safe retry support (`retry_job`) that cleans partial prior outputs and re-enqueues
  failed jobs idempotently.
"""

from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional
import uuid

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from backend.app.agents.extraction_agent import ProductExtractionAgent
from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models.entities import JobStatus, VideoJob
from backend.app.services.catalog_intelligence_service import CatalogIntelligenceService
from backend.app.services.gpu_coordinator import (
    gpu_execution_lock,
    register_shared_segmentation_service,
    release_cuda_cache_safely,
)
from backend.app.services.video_pipeline_service import (
    JobCancelledError,
    VideoExtractionPipelineService,
    update_job_progress_monotonic,
)
from backend.app.services.video_service import BoundedFrameCache

logger = logging.getLogger(__name__)


class DuplicateJobError(ValueError):
    """Raised when attempting to create or start a duplicate job."""

    def __init__(self, message: str, existing_job_id: int):
        super().__init__(message)
        self.existing_job_id = existing_job_id


class JobConflictError(RuntimeError):
    """Raised when a job is already locked or currently processing."""


class PersistentVideoWorker:
    """
    Persistent SQLite-backed background video worker with atomic locking,
    crash recovery, safe retry, and full pipeline + agentic orchestration.
    """

    def __init__(
        self,
        session_factory: sessionmaker = SessionLocal,
        poll_interval_sec: float = settings.worker_poll_interval_sec,
        pipeline_factory: Optional[Callable[[], VideoExtractionPipelineService]] = None,
        catalog_factory: Optional[Callable[[], CatalogIntelligenceService]] = None,
        agent_factory: Optional[Callable[[], ProductExtractionAgent]] = None,
    ):
        self.session_factory = session_factory
        self.poll_interval_sec = float(poll_interval_sec)
        self.worker_id = f"worker-{uuid.uuid4().hex[:8]}"

        self._pipeline_factory = pipeline_factory or (lambda: VideoExtractionPipelineService())
        self._catalog_factory = catalog_factory
        self._agent_factory = agent_factory

        self._pipeline_svc: Optional[VideoExtractionPipelineService] = None
        self._catalog_svc: Optional[CatalogIntelligenceService] = None
        self._agent: Optional[ProductExtractionAgent] = None

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def _ensure_services(self) -> None:
        if self._pipeline_svc is None:
            self._pipeline_svc = self._pipeline_factory()
            seg_svc = getattr(self._pipeline_svc, "segmentation_service", None)
            if seg_svc is not None:
                register_shared_segmentation_service(seg_svc)
        if self._catalog_svc is None:
            if self._catalog_factory is not None:
                self._catalog_svc = self._catalog_factory()
            else:
                from backend.app.services.identity_engine import ProductIdentityEngine

                id_eng = ProductIdentityEngine(
                    unet_pipeline=self._pipeline_svc.segmentation_service.unet_pipeline
                )
                self._catalog_svc = CatalogIntelligenceService(identity_engine=id_eng)
        if self._agent is None:
            if self._agent_factory is not None:
                self._agent = self._agent_factory()
            else:
                self._agent = ProductExtractionAgent(
                    segmentation_service=self._pipeline_svc.segmentation_service,
                    understanding_engine=self._catalog_svc.understanding_engine,
                    identity_engine=self._catalog_svc.identity_engine,
                )

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            recovered = self.recover_stale_jobs()
            if recovered > 0:
                logger.warning(
                    f"Recovered {recovered} interrupted video job(s) on worker startup."
                )
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"visionextract-{self.worker_id}",
                daemon=True,
            )
            self._thread.start()
            logger.info(f"Started PersistentVideoWorker ({self.worker_id})")

    def stop(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            self._stop_event.set()
            self._wake_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
            logger.info(f"Stopped PersistentVideoWorker ({self.worker_id})")

    def notify(self) -> None:
        """Wake the background worker immediately when a new job is queued."""
        self._wake_event.set()

    def recover_stale_jobs(self) -> int:
        """
        Crash / restart recovery: any job left in VALIDATING or PROCESSING when a worker
        terminated unexpectedly is unlocked and re-queued if retries remain, else marked FAILED.
        """
        db = self.session_factory()
        recovered = 0
        try:
            stale_jobs = list(
                db.scalars(
                    select(VideoJob).where(
                        VideoJob.status.in_([JobStatus.VALIDATING, JobStatus.PROCESSING])
                    )
                ).all()
            )
            for job in stale_jobs:
                job.worker_lock_id = None
                job.locked_at = None
                if job.retry_count < job.max_retries:
                    job.retry_count += 1
                    job.status = JobStatus.PENDING
                    job.current_stage = "RECOVERED_AFTER_RESTART"
                    job.progress_percent = 0.0
                    job.error_message = (
                        "Job interrupted by worker restart; automatically re-queued for recovery."
                    )
                else:
                    job.status = JobStatus.FAILED
                    job.current_stage = "FAILED"
                    job.error_message = (
                        "Job interrupted by worker restart and exceeded max_retries."
                    )
                    job.completed_at = datetime.now(timezone.utc)
                recovered += 1
            if recovered > 0:
                db.commit()
            return recovered
        finally:
            db.close()

    def claim_job(self, db: Session, job_id: int, lock_owner: Optional[str] = None) -> bool:
        """
        Atomically claim a PENDING job using conditional SQL UPDATE.
        Returns True ONLY if this caller acquired the exclusive lock.
        Guarantees two concurrent workers cannot execute the same job.
        """
        owner = lock_owner or self.worker_id
        now = datetime.now(timezone.utc)
        stmt = (
            update(VideoJob)
            .where(
                VideoJob.id == job_id,
                VideoJob.status == JobStatus.PENDING,
                VideoJob.worker_lock_id.is_(None),
            )
            .values(
                status=JobStatus.VALIDATING,
                current_stage="CLAIMED_BY_WORKER",
                worker_lock_id=owner,
                locked_at=now,
                started_at=now,
                updated_at=now,
            )
        )
        res = db.execute(stmt)
        db.commit()
        return (res.rowcount or 0) == 1

    def claim_next_pending_job(self, db: Session) -> Optional[int]:
        """Find the oldest PENDING unlocked job and atomically claim it."""
        candidate_id = db.scalar(
            select(VideoJob.id)
            .where(
                VideoJob.status == JobStatus.PENDING,
                VideoJob.worker_lock_id.is_(None),
            )
            .order_by(VideoJob.created_at.asc(), VideoJob.id.asc())
            .limit(1)
        )
        if candidate_id is None:
            return None
        if self.claim_job(db, int(candidate_id)):
            return int(candidate_id)
        return None

    def retry_job(self, db: Session, job_id: int) -> VideoJob:
        """
        Safely re-queue a FAILED job (or reject if already running/locked or max retries exceeded).
        """
        job = db.get(VideoJob, job_id)
        if job is None:
            raise ValueError(f"VideoJob {job_id} not found")
        if job.status in (JobStatus.VALIDATING, JobStatus.PROCESSING) or job.worker_lock_id is not None:
            raise JobConflictError(
                f"VideoJob {job_id} is currently locked/processing (lock={job.worker_lock_id})."
            )
        if job.status == JobStatus.COMPLETED:
            raise JobConflictError(
                f"VideoJob {job_id} is already COMPLETED; duplicate reprocessing blocked."
            )
        if job.retry_count >= job.max_retries:
            raise JobConflictError(
                f"VideoJob {job_id} reached max_retries ({job.max_retries})."
            )

        job.retry_count += 1
        job.status = JobStatus.PENDING
        job.current_stage = "QUEUED_RETRY"
        job.progress_percent = 0.0
        job.error_message = None
        job.completed_at = None
        job.worker_lock_id = None
        job.locked_at = None
        db.commit()
        db.refresh(job)
        self.notify()
        return job

    def cancel_job(self, db: Session, job_id: int) -> VideoJob:
        """
        Safely cancel a PENDING, VALIDATING, or PROCESSING job.
        Pending unlocked jobs transition directly to CANCELLED; active jobs transition
        to CANCELLING stage so the running worker stops cleanly at the next checkpoint.
        """
        job = db.get(VideoJob, job_id)
        if job is None:
            raise ValueError(f"VideoJob {job_id} not found")
        if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            raise JobConflictError(
                f"VideoJob {job_id} is already in terminal state {job.status.value}."
            )

        now = datetime.now(timezone.utc)
        if job.status == JobStatus.PENDING and job.worker_lock_id is None:
            job.status = JobStatus.CANCELLED
            job.current_stage = "CANCELLED"
            job.completed_at = now
        else:
            job.current_stage = "CANCELLING"
            job.error_message = "Cancellation requested by operator."
        job.updated_at = now
        db.commit()
        db.refresh(job)
        logger.info(f"[job_id={job_id} worker={self.worker_id}] Cancellation requested (status={job.status.value}, stage={job.current_stage})")
        return job

    @staticmethod
    def _is_job_cancelled(db: Session, job_id: int) -> bool:
        """
        Check cancellation via a lightweight scalar query WITHOUT calling `db.expire_all()`,
        so in-flight uncommitted ORM attribute updates on `ProductObservation` / `Product`
        are never discarded mid-stage.
        """
        row = db.execute(
            select(VideoJob.status, VideoJob.current_stage).where(VideoJob.id == job_id)
        ).first()
        if row is None:
            return True
        return row[0] == JobStatus.CANCELLED or row[1] == "CANCELLING"

    def _finalize_cancelled_job(self, db: Session, job_id: int, job_start: float) -> None:
        job = db.get(VideoJob, job_id)
        if job is None:
            return
        job.status = JobStatus.CANCELLED
        job.current_stage = "CANCELLED"
        job.processing_time_sec = round(time.perf_counter() - job_start, 4)
        job.completed_at = datetime.now(timezone.utc)
        job.worker_lock_id = None
        job.locked_at = None
        db.commit()
        logger.info(f"[job_id={job_id} worker={self.worker_id}] Cancelled cleanly in {job.processing_time_sec}s")

    def _get_yolo_service_for_mode(self, requested_det_mode: str) -> Any:
        """
        Return a `YOLOSegmentationService` for `requested_det_mode` using a bounded
        single-entry cache so switching detector modes never accumulates multiple
        YOLO models on a 6 GB GPU. Serialized with `gpu_execution_lock`.
        """
        from backend.app.services.yolo_service import YOLOSegmentationService

        mode = str(requested_det_mode or "").strip().lower()
        current_svc = getattr(self._pipeline_svc, "yolo_service", None)
        if not mode or mode not in YOLOSegmentationService.VALID_DETECTOR_MODES:
            return current_svc

        if current_svc is not None and getattr(current_svc, "detector_mode", None) == mode:
            self._yolo_mode_cache = {mode: current_svc}
            return current_svc

        with gpu_execution_lock(f"yolo_model_switch:{mode}"):
            cache = getattr(self, "_yolo_mode_cache", None)
            if cache is not None and mode in cache and len(cache) == 1:
                self._pipeline_svc.yolo_service = cache[mode]
                return cache[mode]

            # Evict inactive cached YOLO model(s) before allocating the new detector mode
            if cache is not None:
                cache.clear()
            if self._pipeline_svc is not None and hasattr(self._pipeline_svc, "yolo_service"):
                self._pipeline_svc.yolo_service = None
            current_svc = None
            release_cuda_cache_safely()

            new_svc = YOLOSegmentationService(detector_mode=mode)
            self._yolo_mode_cache = {mode: new_svc}
            if self._pipeline_svc is not None:
                self._pipeline_svc.yolo_service = new_svc
            logger.info(
                "[worker=%s] Switched active YOLO detector mode to '%s' (bounded cache size=1).",
                self.worker_id,
                mode,
            )
            return new_svc

    def execute_claimed_job(self, job_id: int) -> None:
        """Run the full Extraction -> Identity/OCR -> Agentic Orchestration pipeline for a claimed job."""
        self._ensure_services()
        db = self.session_factory()
        job_start = time.perf_counter()

        try:
            job = db.get(VideoJob, job_id)
            if job is None:
                return

            params: Dict[str, Any] = dict(job.processing_params_json or {})
            sample_every_n = params.get("sample_every_n_frames")
            target_fps = params.get("target_fps", 4.0)
            max_sampled_frames = params.get("max_sampled_frames", settings.default_max_sampled_frames)
            conf_threshold = float(params.get("conf_threshold", settings.yolo_default_conf))
            iou_threshold = float(params.get("iou_threshold", settings.yolo_default_iou))
            only_product_candidates = bool(params.get("only_product_candidates", True))
            catalog_mode = str(params.get("catalog_mode", "packaged_products"))
            top_k_per_track = int(params.get("top_k_per_track", 2))
            requested_det_mode = str(params.get("detector_mode") or "").strip().lower()
            if requested_det_mode and hasattr(self._pipeline_svc, "yolo_service"):
                self._get_yolo_service_for_mode(requested_det_mode)

            # Stage 1 & 2: Video validation, YOLO + ByteTrack, Frame Quality, Hybrid Segmentation
            if self._is_job_cancelled(db, job_id):
                self._finalize_cancelled_job(db, job_id, job_start)
                return

            job.status = JobStatus.PROCESSING
            update_job_progress_monotonic(
                db,
                job,
                15.0,
                stage="VIDEO_DETECTION_TRACKING_AND_SEGMENTATION",
                commit=True,
            )
            logger.info(f"[job_id={job_id} worker={self.worker_id}] Stage=VIDEO_DETECTION_TRACKING_AND_SEGMENTATION")

            job_frame_cache = BoundedFrameCache(max_memory_mb=settings.frame_cache_max_mb)
            cancel_cb = lambda: self._is_job_cancelled(db, job_id)
            try:
                t_stage1 = time.perf_counter()
                self._pipeline_svc.process_video(
                    db=db,
                    video_path=job.file_path,
                    sample_every_n_frames=sample_every_n,
                    target_fps=target_fps,
                    max_sampled_frames=max_sampled_frames,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    only_product_candidates=only_product_candidates,
                    top_k_per_track=top_k_per_track,
                    existing_job_id=job.id,
                    finalize_job_status=False,
                    catalog_mode=catalog_mode,
                    uniform_coverage=True,
                    frame_cache=job_frame_cache,
                    cancel_check=cancel_cb,
                )
                seg_ms = round((time.perf_counter() - t_stage1) * 1000.0, 1)

                if self._is_job_cancelled(db, job_id):
                    self._finalize_cancelled_job(db, job_id, job_start)
                    return

                # Stage 3: Identity Resolution, EasyOCR, Grounded Attributes & Quality Routing
                job = db.get(VideoJob, job_id)
                update_job_progress_monotonic(
                    db,
                    job,
                    70.0,
                    stage="IDENTITY_OCR_AND_UNDERSTANDING",
                    commit=True,
                )
                logger.info(f"[job_id={job_id} worker={self.worker_id}] Stage=IDENTITY_OCR_AND_UNDERSTANDING (pipeline_ms={seg_ms})")

                t_stage2 = time.perf_counter()
                self._catalog_svc.build_products_for_video_job(
                    db=db,
                    video_job_id=job.id,
                    frame_cache=job_frame_cache,
                    cancel_check=cancel_cb,
                )
                cat_ms = round((time.perf_counter() - t_stage2) * 1000.0, 1)
            finally:
                job_frame_cache.clear()
                if self._pipeline_svc is not None:
                    self._pipeline_svc.last_frame_cache = None
                release_cuda_cache_safely()

            if self._is_job_cancelled(db, job_id):
                self._finalize_cancelled_job(db, job_id, job_start)
                return

            # Stage 4: Stateful Autonomous Product Extraction Agent
            job = db.get(VideoJob, job_id)
            update_job_progress_monotonic(
                db,
                job,
                85.0,
                stage="AGENTIC_ORCHESTRATION",
                commit=True,
            )
            logger.info(f"[job_id={job_id} worker={self.worker_id}] Stage=AGENTIC_ORCHESTRATION (catalog_ms={cat_ms})")

            t_stage3 = time.perf_counter()
            self._agent.run_for_video_job(db=db, video_job_id=job.id, cancel_check=cancel_cb)
            agent_ms = round((time.perf_counter() - t_stage3) * 1000.0, 1)

            if self._is_job_cancelled(db, job_id):
                self._finalize_cancelled_job(db, job_id, job_start)
                return

            # Finalize
            job = db.get(VideoJob, job_id)
            job.status = JobStatus.COMPLETED
            update_job_progress_monotonic(db, job, 100.0, stage="COMPLETED", commit=False)
            job.processing_time_sec = round(time.perf_counter() - job_start, 4)
            job.completed_at = datetime.now(timezone.utc)
            job.worker_lock_id = None
            job.locked_at = None
            db.commit()
            logger.info(
                f"[job_id={job_id} worker={self.worker_id}] Completed in {job.processing_time_sec}s "
                f"(vision_ms={seg_ms}, catalog_ms={cat_ms}, agent_ms={agent_ms})"
            )
        except JobCancelledError:
            db.rollback()
            self._finalize_cancelled_job(db, job_id, job_start)
        except Exception as exc:
            logger.exception(f"Worker {self.worker_id} failed VideoJob {job_id}: {exc}")
            db.rollback()
            job = db.get(VideoJob, job_id)
            if job is not None:
                job.status = JobStatus.FAILED
                job.current_stage = "FAILED"
                job.error_message = str(exc)
                job.processing_time_sec = round(time.perf_counter() - job_start, 4)
                job.completed_at = datetime.now(timezone.utc)
                job.worker_lock_id = None
                job.locked_at = None
                db.commit()
        finally:
            db.close()

    def process_one_pending_job(self) -> Optional[int]:
        """Claim and execute at most one pending job synchronously (useful for deterministic tests)."""
        db = self.session_factory()
        try:
            job_id = self.claim_next_pending_job(db)
        finally:
            db.close()

        if job_id is not None:
            self.execute_claimed_job(job_id)
        return job_id

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                processed_id = self.process_one_pending_job()
                if processed_id is not None:
                    continue
            except Exception as exc:
                logger.error(f"Worker loop error: {exc}")

            self._wake_event.wait(timeout=self.poll_interval_sec)
            self._wake_event.clear()


# Module-level default worker instance bound to the FastAPI app lifespan
default_worker = PersistentVideoWorker()
