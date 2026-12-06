"""
VisionExtract V4 — Phase 5B Regression Tests:
- GPU resource serialization & shared segmentation service reuse (AI-02)
- Clipped bounding-box fallback mask & provenance (Task 2)
- Conservative unverified identity confidence on promoted tracks (Task 3)
- Bounded single-entry YOLO detector-mode cache (AI-01)
- Database exception rollback without PendingRollbackError (REL-04)
- Human decision & correction immutability across policy/ollama/openai_compat modes (AGT-01, AGT-02)
"""

from pathlib import Path
import threading
import time
from typing import Any, Dict, List

import cv2
from fastapi import HTTPException
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.agents.extraction_agent import AgentPolicyConfig, ProductExtractionAgent
from backend.app.api.jobs import TrackEligibilityOverrideRequest, override_track_eligibility
from backend.app.database import Base
from backend.app.models.entities import (
    CorrectionHistory,
    JobStatus,
    Product,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services import gpu_coordinator
from backend.app.services.gpu_coordinator import (
    GPUExecutionBusyError,
    gpu_execution_lock,
    register_shared_segmentation_service,
)
from backend.app.services.hybrid_segmentation_service import (
    HybridSegmentationOutput,
    HybridSegmentationService,
)
from backend.app.services.job_worker import PersistentVideoWorker
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService
from backend.app.services.yolo_service import DetectionInstance


def _make_sqlite_session(tmp_path: Path):
    db_path = tmp_path / "phase5b_test.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return engine, SessionFactory


def _create_tiny_video(path: Path, frames: int = 3, w: int = 160, h: int = 120) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    for i in range(frames):
        frame = np.full((h, w, 3), 40 + i * 20, dtype=np.uint8)
        cv2.rectangle(frame, (40, 30), (120, 95), (30, 180, 220), -1)
        writer.write(frame)
    writer.release()
    return path


class _DummyUNetPipeline:
    """Lightweight deterministic U-Net double for fast unit tests without loading checkpoints."""

    def __init__(self, mode: str = "valid_center"):
        self.mode = mode
        self.device = "cpu"
        self.model = None
        self.image_size = 256

    def segment_array(self, roi_rgb: np.ndarray, **kwargs: Any):
        h, w = roi_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        if self.mode == "valid_center":
            mask[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = 0.95
        elif self.mode == "empty":
            pass
        return roi_rgb, mask

    def clean_mask(self, mask: np.ndarray, **kwargs: Any) -> np.ndarray:
        return np.clip(mask.astype(np.float32), 0.0, 1.0)

    def create_rgba_cutout(self, roi_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        alpha = np.clip(np.round(mask * 255.0), 0, 255).astype(np.uint8)
        return np.dstack([roi_rgb, alpha])


# ---------------------------------------------------------------------------
# 1. GPU Resource Serialization & Non-Deadlocking Re-Entrancy (AI-02)
# ---------------------------------------------------------------------------
def test_gpu_execution_lock_serializes_threads_reenters_and_times_out():
    events: List[str] = []
    started = threading.Event()
    release = threading.Event()

    def _holder():
        with gpu_execution_lock("worker_op"):
            # Re-entrant acquisition on same thread must NOT deadlock
            with gpu_execution_lock("nested_op", timeout_sec=0.1):
                events.append("holder_acquired")
                started.set()
                release.wait(timeout=2.0)
                events.append("holder_releasing")

    t = threading.Thread(target=_holder)
    t.start()
    assert started.wait(timeout=2.0)

    # Another thread with short timeout must fail fast with GPUExecutionBusyError
    with pytest.raises(GPUExecutionBusyError):
        with gpu_execution_lock("api_op", timeout_sec=0.05):
            pass

    # Release holder and verify waiter can then acquire cleanly
    waiter_acquired = threading.Event()

    def _waiter():
        with gpu_execution_lock("api_waiter", timeout_sec=2.0):
            events.append("waiter_acquired")
            waiter_acquired.set()

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.05)
    release.set()
    t.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert waiter_acquired.is_set()
    assert events == ["holder_acquired", "holder_releasing", "waiter_acquired"]


# ---------------------------------------------------------------------------
# 2. Clipped Bounding-Box Fallback Mask & Provenance (Task 2)
# ---------------------------------------------------------------------------
def test_bbox_fallback_mask_clips_coordinates_excludes_background_and_tracks_provenance(tmp_path: Path):
    # Out-of-bounds coordinates must be safely clipped to [0, W] x [0, H]
    mask = HybridSegmentationService.build_bbox_fallback_mask(
        bbox_xyxy=(-25.4, -10.2, 60.7, 50.3), frame_h=100, frame_w=120
    )
    assert mask.shape == (100, 120)
    assert mask.dtype == np.uint8
    assert int(mask[0:51, 0:61].min()) == 1
    # Background pixels strictly outside the clipped box must remain 0
    assert int(mask[51:, :].max()) == 0
    assert int(mask[:, 61:].max()) == 0

    # Degenerate inverted box yields all zeros safely
    empty_mask = HybridSegmentationService.build_bbox_fallback_mask(
        bbox_xyxy=(80.0, 80.0, 20.0, 20.0), frame_h=100, frame_w=120
    )
    assert int(empty_mask.sum()) == 0

    # When has_instance_mask=False and U-Net fails validity, fallback must be marked estimated_bbox_fallback
    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    bbox = (30.0, 25.0, 110.0, 95.0)
    bbox_mask = HybridSegmentationService.build_bbox_fallback_mask(bbox, frame_h=120, frame_w=160)
    det = DetectionInstance(
        detection_index=0,
        class_id=39,
        class_name="bottle",
        is_coco_product_candidate=True,
        confidence=0.88,
        bbox_xyxy=bbox,
        bbox_xywh=(30.0, 25.0, 80.0, 70.0),
        area_ratio=0.29,
        instance_mask=bbox_mask,
        has_instance_mask=False,
        track_id=7,
        frame_index=0,
        timestamp_sec=0.0,
    )

    seg_empty_unet = HybridSegmentationService(
        unet_pipeline=_DummyUNetPipeline(mode="empty"),
        enable_sam2=False,
    )
    out_est = seg_empty_unet.extract_and_segment_observation(
        frame_bgr=frame, detection=det, job_id=1, observation_id=11, output_base_dir=tmp_path
    )
    assert out_est.segmentation_model_used == "fallback_bbox_estimated"
    assert out_est.mask_source == "estimated_bbox_fallback"
    assert out_est.needs_review is True

    # When has_instance_mask=False and U-Net succeeds, it must NOT masquerade as yolov8_seg_guided
    seg_valid_unet = HybridSegmentationService(
        unet_pipeline=_DummyUNetPipeline(mode="valid_center"),
        enable_sam2=False,
    )
    out_ref = seg_valid_unet.extract_and_segment_observation(
        frame_bgr=frame, detection=det, job_id=1, observation_id=12, output_base_dir=tmp_path
    )
    assert out_ref.segmentation_model_used != "yolov8_seg_guided"
    assert out_ref.mask_source == "estimated_bbox_prior_neural_refined"


# ---------------------------------------------------------------------------
# 3. Track Promotion Reuses Shared Service, Uses Clipped Mask & Honest Identity Confidence
# ---------------------------------------------------------------------------
def test_track_promotion_reuses_shared_service_and_sets_conservative_identity_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, SessionFactory = _make_sqlite_session(tmp_path)
    video_path = _create_tiny_video(tmp_path / "sample.mp4")

    db = SessionFactory()
    job = VideoJob(
        filename="sample.mp4",
        original_filename="sample.mp4",
        file_path=str(video_path),
        file_size_bytes=video_path.stat().st_size,
        status=JobStatus.COMPLETED,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    obs = ProductObservation(
        video_job_id=job.id,
        track_id=42,
        frame_index=1,
        timestamp_sec=0.1,
        bbox_x1=40.0,
        bbox_y1=30.0,
        bbox_x2=120.0,
        bbox_y2=95.0,
        coco_class_id=41,
        coco_class_name="cup",
        is_coco_product_candidate=False,
        detection_confidence=0.92,
        sharpness_score=0.8,
        exposure_score=0.8,
        truncation_score=0.9,
        visible_area_ratio=0.25,
        visibility_score=0.9,
        occlusion_score=0.0,
        quality_score=0.82,
        is_representative_frame=True,
        processing_status="CONTEXT_EXCLUDED",
    )
    db.add(obs)
    db.commit()
    db.refresh(obs)
    db.close()

    # Spy shared segmentation service to verify zero duplicate instantiation & real bbox mask input
    captured_detections: List[DetectionInstance] = []
    shared_seg = HybridSegmentationService(
        unet_pipeline=_DummyUNetPipeline(mode="valid_center"),
        enable_sam2=False,
    )
    orig_extract = shared_seg.extract_and_segment_observation

    def _spy_extract(*args: Any, **kwargs: Any) -> HybridSegmentationOutput:
        det = kwargs.get("detection") or args[1]
        captured_detections.append(det)
        kwargs["output_base_dir"] = tmp_path / "seg_out"
        return orig_extract(*args, **kwargs)

    shared_seg.extract_and_segment_observation = _spy_extract  # type: ignore[method-assign]
    register_shared_segmentation_service(shared_seg)

    try:
        req_db = SessionFactory()
        try:
            body = override_track_eligibility(
                job_id=job.id,
                track_id=42,
                payload=TrackEligibilityOverrideRequest(
                    is_catalog_candidate=True,
                    reviewer="qa_engineer",
                    reason="Valid mug SKU",
                ),
                db=req_db,
                _auth=None,
            )
        finally:
            req_db.close()

        assert body["is_catalog_candidate"] is True
        prod_id = body["product_id"]
        assert prod_id is not None

        # Verify shared service was reused with bounded non-all-ones fallback mask
        assert len(captured_detections) == 1
        det_used = captured_detections[0]
        assert det_used.has_instance_mask is False
        assert det_used.instance_mask.shape == (120, 160)
        assert int(det_used.instance_mask[0, 0]) == 0
        assert int(det_used.instance_mask[60, 80]) == 1

        # Verify unverified promoted product has conservative identity_confidence (< 0.50, never 1.0)
        check_db = SessionFactory()
        try:
            prod = check_db.get(Product, prod_id)
            assert prod is not None
            assert prod.is_verified_identity is False
            assert prod.brand == "unknown"
            assert 0.0 < prod.identity_confidence <= 0.35
            assert prod.identity_confidence < 1.0
            assert prod.identity_evidence_json.get("detection_confidence") == pytest.approx(0.92, abs=1e-3)
            assert prod.identity_evidence_json.get("mask_source") in (
                "estimated_bbox_prior_neural_refined",
                "estimated_bbox_fallback",
            )
        finally:
            check_db.close()
    finally:
        register_shared_segmentation_service(None)


def test_track_promotion_returns_503_when_gpu_lock_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, SessionFactory = _make_sqlite_session(tmp_path)
    video_path = _create_tiny_video(tmp_path / "busy.mp4")

    db = SessionFactory()
    job = VideoJob(
        filename="busy.mp4",
        original_filename="busy.mp4",
        file_path=str(video_path),
        file_size_bytes=video_path.stat().st_size,
        status=JobStatus.COMPLETED,
    )
    db.add(job)
    db.flush()
    obs = ProductObservation(
        video_job_id=job.id,
        track_id=9,
        frame_index=0,
        timestamp_sec=0.0,
        bbox_x1=20.0,
        bbox_y1=20.0,
        bbox_x2=100.0,
        bbox_y2=90.0,
        coco_class_id=39,
        coco_class_name="bottle",
        is_coco_product_candidate=False,
        detection_confidence=0.85,
        sharpness_score=0.8,
        exposure_score=0.8,
        truncation_score=0.9,
        visible_area_ratio=0.25,
        visibility_score=0.9,
        occlusion_score=0.0,
        quality_score=0.8,
        is_representative_frame=True,
        processing_status="CONTEXT_EXCLUDED",
    )
    db.add(obs)
    db.commit()
    job_id = job.id
    db.close()

    # Force immediate GPUExecutionBusyError without waiting 30s in unit tests
    orig_lock = gpu_coordinator.gpu_execution_lock

    def _fast_busy_lock(operation: str = "gpu_inference", timeout_sec: float | None = None):
        return orig_lock(operation=operation, timeout_sec=0.05)

    monkeypatch.setattr(gpu_coordinator, "gpu_execution_lock", _fast_busy_lock)

    held = threading.Event()
    release = threading.Event()

    def _hold_gpu():
        with orig_lock("simulated_worker_job"):
            held.set()
            release.wait(timeout=3.0)

    t = threading.Thread(target=_hold_gpu)
    t.start()
    assert held.wait(timeout=2.0)

    req_db = SessionFactory()
    try:
        with pytest.raises(HTTPException) as exc_info:
            override_track_eligibility(
                job_id=job_id,
                track_id=9,
                payload=TrackEligibilityOverrideRequest(
                    is_catalog_candidate=True,
                    reviewer="qa_engineer",
                    reason="Promote while GPU busy",
                ),
                db=req_db,
                _auth=None,
            )
        assert exc_info.value.status_code == 503
    finally:
        req_db.close()
        release.set()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 4. Bounded Single-Entry YOLO Detector-Mode Cache (AI-01)
# ---------------------------------------------------------------------------
def test_worker_yolo_mode_cache_is_bounded_to_one_active_service(monkeypatch: pytest.MonkeyPatch):
    created_modes: List[str] = []

    class _FakeYOLO:
        VALID_DETECTOR_MODES = {
            "coco_seg",
            "retail_detector",
            "retail_seg",
            "hybrid_detector_segmenter",
        }

        def __init__(self, detector_mode: str = "coco_seg"):
            self.detector_mode = detector_mode
            created_modes.append(detector_mode)

    monkeypatch.setattr("backend.app.services.yolo_service.YOLOSegmentationService", _FakeYOLO)

    class _FakePipeline:
        def __init__(self):
            self.yolo_service = _FakeYOLO("coco_seg")
            self.segmentation_service = None

    worker = PersistentVideoWorker(pipeline_factory=lambda: _FakePipeline())
    worker._pipeline_svc = _FakePipeline()
    created_modes.clear()

    # Repeated same mode must NOT reload
    s1 = worker._get_yolo_service_for_mode("coco_seg")
    s1_again = worker._get_yolo_service_for_mode("coco_seg")
    assert s1 is s1_again
    assert created_modes == []
    assert len(worker._yolo_mode_cache) == 1

    # Switch across multiple detector modes -> cache never exceeds size 1
    s2 = worker._get_yolo_service_for_mode("retail_detector")
    assert s2.detector_mode == "retail_detector"
    assert list(worker._yolo_mode_cache.keys()) == ["retail_detector"]

    s3 = worker._get_yolo_service_for_mode("retail_seg")
    assert s3.detector_mode == "retail_seg"
    assert list(worker._yolo_mode_cache.keys()) == ["retail_seg"]

    s4 = worker._get_yolo_service_for_mode("coco_seg")
    assert s4.detector_mode == "coco_seg"
    assert list(worker._yolo_mode_cache.keys()) == ["coco_seg"]
    assert created_modes == ["retail_detector", "retail_seg", "coco_seg"]


# ---------------------------------------------------------------------------
# 5. Database Exception Rollback Without PendingRollbackError (REL-04)
# ---------------------------------------------------------------------------
def test_pipeline_db_exception_rolls_back_and_preserves_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    engine, SessionFactory = _make_sqlite_session(tmp_path)
    video_path = _create_tiny_video(tmp_path / "rollback_test.mp4")

    db = SessionFactory()
    job = VideoJob(
        filename="rollback_test.mp4",
        original_filename="rollback_test.mp4",
        file_path=str(video_path),
        file_size_bytes=video_path.stat().st_size,
        status=JobStatus.PENDING,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    class _BrokenYolo:
        detector_mode = "coco_seg"
        device = "cpu"
        tracker_config = "bytetrack.yaml"
        model = type("_M", (), {"predictor": None})()

        def reset_tracker_state(self):
            # Force a real SQLAlchemy broken transaction state by raising OperationalError on commit
            raise OperationalError("UPDATE video_jobs", {}, Exception("database is locked"))

    pipeline = VideoExtractionPipelineService(
        yolo_service=_BrokenYolo(),  # type: ignore[arg-type]
        segmentation_service=HybridSegmentationService(
            unet_pipeline=_DummyUNetPipeline(), enable_sam2=False
        ),
    )

    # Also test broken session state before exception propagates
    orig_reset = pipeline.yolo_service.reset_tracker_state

    def _corrupt_and_fail():
        # Simulate failed flush leaving session needing rollback
        db.execute(Product.__table__.select().limit(1))
        orig_reset()

    pipeline.yolo_service.reset_tracker_state = _corrupt_and_fail  # type: ignore[method-assign]

    with pytest.raises(OperationalError, match="database is locked"):
        pipeline.process_video(db=db, video_path=video_path, existing_job_id=job.id)

    # Original OperationalError was NOT masked by PendingRollbackError and FAILED status was persisted
    db.expire_all()
    refreshed = db.get(VideoJob, job.id)
    assert refreshed is not None
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.current_stage == "FAILED"
    assert "database is locked" in (refreshed.error_message or "")
    db.close()


# ---------------------------------------------------------------------------
# 6. Human Decision & Correction Immutability Across All Agent Modes (AGT-01, AGT-02)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("agent_mode", ["policy", "ollama", "openai_compat"])
def test_human_approved_product_is_immutable_across_all_agent_modes_and_timeouts(
    tmp_path: Path, agent_mode: str
):
    engine, SessionFactory = _make_sqlite_session(tmp_path)
    db = SessionFactory()
    try:
        job = VideoJob(
            filename="human_guard.mp4",
            original_filename="human_guard.mp4",
            file_path=str(tmp_path / "human_guard.mp4"),
            file_size_bytes=1024,
            status=JobStatus.COMPLETED,
        )
        db.add(job)
        db.flush()

        prod = Product(
            canonical_name="Human Verified Espresso",
            category="bottle",
            brand="Lavazza",
            is_verified_identity=True,
            review_status=ReviewStatus.APPROVED,
            approval_source="HUMAN_REVIEWER",
            approved_by="senior_reviewer",
            review_reason="Approved after manual label check",
            representative_image_path="/safe/human_selected.png",
            overall_confidence=0.9,
            identity_confidence=0.95,
            ocr_confidence=0.2,
            segmentation_quality_score=0.2,
            primary_video_job_id=job.id,
            observation_count=2,
        )
        db.add(prod)
        db.flush()

        # Deliberately poor primary observation + sharp alternative to try to trigger Steps 1-3
        obs_bad = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            track_id=1,
            frame_index=0,
            timestamp_sec=0.0,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=90,
            bbox_y2=90,
            coco_class_id=39,
            coco_class_name="bottle",
            detection_confidence=0.9,
            sharpness_score=0.05,
            exposure_score=0.1,
            truncation_score=0.1,
            visible_area_ratio=0.1,
            visibility_score=0.1,
            occlusion_score=0.5,
            quality_score=0.1,
            is_representative_frame=True,
            segmentation_iou_agreement=0.15,
            mask_is_valid=False,
        )
        obs_good = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            track_id=1,
            frame_index=5,
            timestamp_sec=0.5,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=90,
            bbox_y2=90,
            coco_class_id=39,
            coco_class_name="bottle",
            detection_confidence=0.95,
            sharpness_score=0.95,
            exposure_score=0.95,
            truncation_score=0.95,
            visible_area_ratio=0.4,
            visibility_score=0.95,
            occlusion_score=0.0,
            quality_score=0.95,
            is_representative_frame=False,
            segmentation_iou_agreement=0.9,
            mask_is_valid=True,
        )
        db.add_all([obs_bad, obs_good])
        db.flush()
        prod.representative_observation_id = obs_bad.id
        db.add(
            CorrectionHistory(
                product_id=prod.id,
                field_name="brand",
                previous_value="unknown",
                new_value="Lavazza",
                correction_reason="Human brand verification",
                corrected_by="senior_reviewer",
                previous_review_status="NEEDS_REVIEW",
                new_review_status="APPROVED",
            )
        )
        db.commit()

        llm_called = {"count": 0}

        def _failing_llm(messages, tools):
            llm_called["count"] += 1
            raise RuntimeError("Provider down")

        # Force immediate timeout (0.0s) as well to verify timeouts never overwrite human decisions
        agent = ProductExtractionAgent(
            agent_mode=agent_mode,
            policy=AgentPolicyConfig(timeout_sec=0.0),
            llm_client=_failing_llm if agent_mode != "policy" else None,
        )
        summary = agent.process_product(db, prod)

        assert summary.actions_taken == ["preserve_human_decision"]
        assert llm_called["count"] == 0
        db.refresh(prod)
        assert prod.review_status == ReviewStatus.APPROVED
        assert prod.approval_source == "HUMAN_REVIEWER"
        assert prod.brand == "Lavazza"
        assert prod.representative_image_path == "/safe/human_selected.png"
        assert prod.review_reason == "Approved after manual label check"

        # Read-only inspection tool must still work; mutating tools must NOT overwrite review_reason
        ev = agent._inspect_product_evidence(db, prod)
        _, inspect_out, _ = agent.execute_validated_tool(
            db, ev, "inspect_product_evidence", {"product_id": prod.id}
        )
        assert inspect_out["brand"] == "Lavazza"
        assert inspect_out["has_human_corrections"] is True

        _, esc_out, _ = agent.execute_validated_tool(
            db, ev, "escalate_to_human_review", {"product_id": prod.id, "reasons": ["Attempted overwrite"]}
        )
        assert esc_out.get("protected_human_corrections") is True
        db.refresh(prod)
        assert prod.review_status == ReviewStatus.APPROVED
        assert prod.approval_source == "HUMAN_REVIEWER"
        assert prod.review_reason == "Approved after manual label check"
    finally:
        db.close()


def test_sanitize_llm_escalation_reasons_and_agent_cancellation(tmp_path: Path):
    from backend.app.agents.extraction_agent import _sanitize_llm_escalation_reasons
    from backend.app.services.video_pipeline_service import JobCancelledError

    engine, SessionFactory = _make_sqlite_session(tmp_path)
    db = SessionFactory()
    try:
        job = VideoJob(
            filename="cancel_agent.mp4",
            original_filename="cancel_agent.mp4",
            file_path=str(tmp_path / "cancel_agent.mp4"),
            file_size_bytes=512,
            status=JobStatus.PROCESSING,
        )
        db.add(job)
        db.flush()
        prod = Product(
            canonical_name="Unverified Bottle",
            category="bottle",
            brand="unknown",
            is_verified_identity=False,
            review_status=ReviewStatus.PENDING_REVIEW,
            identity_confidence=0.92,
            primary_video_job_id=job.id,
        )
        db.add(prod)
        db.commit()

        ev = {
            "product": prod,
            "adversarial_alert": None,
            "ambiguous_dups": [],
            "conflicting_attrs": [],
            "has_ocr": True,
            "frame_quality_ok": True,
            "seg_ok": True,
        }
        cleaned = _sanitize_llm_escalation_reasons(
            [
                "adversarial_ocr_detected",
                "adversarial_ocr_detected is false",
                "ambiguous_duplicates",
                "No OCR data available",
                "Identity confidence is not 1.0",
            ],
            ev,
        )
        assert cleaned == ["Product identity unverified (requires human review)"]

        agent = ProductExtractionAgent(agent_mode="policy")
        with pytest.raises(JobCancelledError):
            agent.run_for_video_job(db=db, video_job_id=job.id, cancel_check=lambda: True)
    finally:
        db.close()


def test_coco_proxy_uncertainty_gate_and_ocr_contradiction_withhold_remote_mislabel():
    from backend.app.services.identity_engine import (
        ObservationIdentityFeatures,
        ProductIdentityEngine,
    )
    from backend.app.services.understanding_engine import (
        OCRDetectionItem,
        ProductUnderstandingEngine,
    )

    id_eng = ProductIdentityEngine(unet_pipeline=_DummyUNetPipeline())
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    hist = np.ones(144, dtype=np.float32) / 144.0

    # Mirrors Track #10 optics box in WhatsApp video: YOLO11s-seg 'remote' at 0.54/0.78/0.50/0.49, no OCR
    obs = [
        ObservationIdentityFeatures(
            observation_id=100 + i,
            video_job_id=1,
            track_id=10,
            frame_index=54 + i * 18,
            timestamp_sec=1.8 + i * 0.6,
            bbox_xyxy=(220.0, 410.0, 410.0, 565.0),
            coco_class_name="remote",
            detection_confidence=cf,
            quality_score=0.72,
            visual_embedding=emb,
            color_histogram=hist,
            ocr_tokens=[],
            dominant_color="gray",
        )
        for i, cf in enumerate((0.54, 0.78, 0.50, 0.489))
    ]
    desc = id_eng.build_track_descriptor(track_id=10, obs_features=obs)
    assert desc.coco_class_name == "unidentified_product"
    assert desc.raw_detector_class == "remote"
    assert desc.raw_detector_confidence == pytest.approx(0.78, abs=1e-4)

    # OCR-vs-detector domain contradiction: 'OPTICALS' cue contradicts COCO 'remote'
    u_eng = ProductUnderstandingEngine()
    res = u_eng.extract_product_understanding(
        detected_category="remote",
        observation_inputs=[
            {
                "observation_id": 101,
                "timestamp_sec": 2.4,
                "crop_image": None,
                "rgba_image": None,
                "detection_confidence": 0.78,
                "precomputed_ocr": [
                    OCRDetectionItem(
                        raw_text="OPTICALS",
                        normalized_text="opticals",
                        confidence=0.82,
                        bbox_polygon=[[0, 0], [10, 0], [10, 10], [0, 10]],
                        source_observation_id=101,
                        source_timestamp_sec=2.4,
                    )
                ],
            }
        ],
    )
    assert res.detected_category == "unidentified_product"
    assert "Remote" not in res.product_name_candidate
    assert res.has_attribute_conflicts is True
    assert res.attributes["detected_category"].has_conflict is True
