"""
Focused VisionExtract 2.1 Verification Tests (`test_visionextract_2_1_quality.py`).

Covers:
1. Configurable catalog eligibility modes (`packaged_products`, `general_objects`,
   `furniture_and_electronics`) & non-destructive track eligibility overrides.
2. Three-tier Segmentation Quality Gate (`CATALOG_READY`, `NEEDS_REVIEW`,
   `EXTRACTION_FAILED`) & retry safeguard preventing overwriting fallback assets
   with degenerate 0%-coverage masks.
3. Uniform full-video sampled-frame coverage when capped by `max_sampled_frames`.
4. Job processing summary (`/jobs/{id}/summary`), video streaming (`/jobs/{id}/video`),
   path-traversal safety on video files, and job-specific catalog filtering.
"""

from pathlib import Path
import sys

from fastapi import HTTPException
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.agents.extraction_agent import ProductExtractionAgent
from backend.app.api.jobs import (
    TrackEligibilityOverrideRequest,
    get_job_processing_summary,
    override_track_eligibility,
    stream_job_video,
)
from backend.app.api.products import list_products_paginated
from backend.app.config import settings
from backend.app.database import Base, create_db_engine
from backend.app.models.entities import (
    AgentExecutionLog,
    CorrectionHistory,
    JobStatus,
    Product,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.catalog_eligibility import (
    CatalogMode,
    classify_coco_eligibility,
)
from backend.app.services.hybrid_segmentation_service import MaskValidityReport
from backend.app.services.quality_engine import (
    QualityAndReliabilityEngine,
    SegmentationQualityGateStatus,
)
from backend.app.services.video_service import VideoProcessingService


@pytest.fixture()
def isolated_db_session(tmp_path: Path):
    db_file = tmp_path / "v21_test.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        yield SessionLocal
    finally:
        engine.dispose()


def test_catalog_eligibility_modes_and_override(isolated_db_session):
    assert not classify_coco_eligibility("dining table", CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate
    assert not classify_coco_eligibility("bed", CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate
    assert not classify_coco_eligibility("laptop", CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate
    assert not classify_coco_eligibility("person", CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate
    assert classify_coco_eligibility("bottle", CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate

    assert classify_coco_eligibility("dining table", CatalogMode.GENERAL_OBJECTS).is_catalog_candidate
    assert classify_coco_eligibility("laptop", CatalogMode.GENERAL_OBJECTS).is_catalog_candidate
    assert not classify_coco_eligibility("person", CatalogMode.GENERAL_OBJECTS).is_catalog_candidate

    assert classify_coco_eligibility("bed", CatalogMode.FURNITURE_AND_ELECTRONICS).is_catalog_candidate
    assert classify_coco_eligibility("dining table", CatalogMode.FURNITURE_AND_ELECTRONICS).is_catalog_candidate
    assert classify_coco_eligibility("laptop", CatalogMode.FURNITURE_AND_ELECTRONICS).is_catalog_candidate
    assert not classify_coco_eligibility("bottle", CatalogMode.FURNITURE_AND_ELECTRONICS).is_catalog_candidate

    SessionLocal = isolated_db_session
    storage_video = settings.storage_dir / "videos" / "test_elig_dummy.mp4"
    storage_crop = settings.storage_dir / "crops" / "test_elig_crop.png"
    storage_rgba = settings.storage_dir / "cutouts_rgba" / "test_elig_rgba.png"
    storage_video.parent.mkdir(parents=True, exist_ok=True)
    storage_crop.parent.mkdir(parents=True, exist_ok=True)
    storage_rgba.parent.mkdir(parents=True, exist_ok=True)
    storage_video.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42")
    Image.new("RGB", (64, 64), (120, 120, 120)).save(storage_crop)
    Image.new("RGBA", (64, 64), (120, 120, 120, 220)).save(storage_rgba)

    try:
        with SessionLocal() as db:
            job = VideoJob(
                filename=storage_video.name,
                original_filename="elig_test.mp4",
                file_path=str(storage_video),
                file_size_bytes=storage_video.stat().st_size,
                sha256_hash="b" * 64,
                mime_type="video/mp4",
                width=1280,
                height=576,
                total_frames=120,
                sampled_frames=2,
                detections_count=1,
                tracks_count=1,
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
                processing_params_json={"catalog_mode": "packaged_products"},
            )
            db.add(job)
            db.flush()
            obs = ProductObservation(
                video_job_id=job.id,
                track_id=7,
                frame_index=0,
                timestamp_sec=0.0,
                bbox_x1=100.0,
                bbox_y1=100.0,
                bbox_x2=420.0,
                bbox_y2=360.0,
                coco_class_id=60,
                coco_class_name="dining table",
                is_coco_product_candidate=False,
                detection_confidence=0.62,
                sharpness_score=0.5,
                exposure_score=0.7,
                truncation_score=0.8,
                visible_area_ratio=0.11,
                visibility_score=0.9,
                occlusion_score=0.1,
                quality_score=0.72,
                original_crop_path=str(storage_crop),
                rgba_asset_path=str(storage_rgba),
                segmentation_iou_agreement=0.72,
                mask_coverage_ratio=0.45,
                mask_is_valid=True,
                processing_status="CONTEXT_EXCLUDED",
            )
            db.add(obs)
            db.commit()
            job_id = job.id

            # Promote dining table context track -> CATALOG_CANDIDATE
            prom_data = override_track_eligibility(
                job_id=job_id,
                track_id=7,
                payload=TrackEligibilityOverrideRequest(
                    is_catalog_candidate=True,
                    reviewer="faculty_reviewer",
                    reason="Want dining table in furniture catalog",
                ),
                db=db,
            )
            assert prom_data["role"] == "CATALOG_CANDIDATE"
            created_pid = prom_data["product_id"]
            assert created_pid is not None

            prod = db.get(Product, created_pid)
            assert prod is not None and not prod.is_archived
            hist = list(db.scalars(select(CorrectionHistory).where(CorrectionHistory.product_id == created_pid)).all())
            assert any(h.field_name == "catalog_eligibility" and h.new_value == "CATALOG_CANDIDATE" for h in hist)

            # Exclude back to CONTEXT_OBJECT without deleting observations
            excl_data = override_track_eligibility(
                job_id=job_id,
                track_id=7,
                payload=TrackEligibilityOverrideRequest(
                    is_catalog_candidate=False,
                    reviewer="faculty_reviewer",
                    reason="Exclude background furniture",
                ),
                db=db,
            )
            assert excl_data["role"] == "CONTEXT_OBJECT"
            db.refresh(prod)
            assert prod.is_archived is True
            obs_count = len(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == job_id)).all())
            assert obs_count == 1
    finally:
        storage_video.unlink(missing_ok=True)
        storage_crop.unlink(missing_ok=True)
        storage_rgba.unlink(missing_ok=True)


def test_segmentation_quality_gate_classification_and_retry_preservation(isolated_db_session, tmp_path: Path):
    qe = QualityAndReliabilityEngine()

    ready = qe.evaluate_segmentation_quality_gate(
        mask_is_valid=True,
        mask_coverage_ratio=0.58,
        border_leakage_ratio=0.12,
        truncation_score=0.92,
        sharpness_score=0.65,
        exposure_score=0.80,
        visibility_score=0.95,
        agreement_iou=0.84,
        visible_area_ratio=0.14,
        min_crop_dim_px=120,
    )
    assert ready.status == SegmentationQualityGateStatus.CATALOG_READY

    needs_rev = qe.evaluate_segmentation_quality_gate(
        mask_is_valid=True,
        mask_coverage_ratio=0.42,
        border_leakage_ratio=0.58,
        truncation_score=0.85,
        sharpness_score=0.60,
        exposure_score=0.75,
        visibility_score=0.90,
        agreement_iou=0.68,
        visible_area_ratio=0.09,
        min_crop_dim_px=96,
    )
    assert needs_rev.status == SegmentationQualityGateStatus.NEEDS_REVIEW

    failed_empty = qe.evaluate_segmentation_quality_gate(
        mask_is_valid=False,
        mask_coverage_ratio=0.0,
        border_leakage_ratio=0.0,
        truncation_score=0.10,
        sharpness_score=0.08,
        exposure_score=0.80,
        visibility_score=0.95,
        agreement_iou=0.04,
        visible_area_ratio=0.12,
        min_crop_dim_px=200,
    )
    assert failed_empty.status == SegmentationQualityGateStatus.EXTRACTION_FAILED

    failed_tiny = qe.evaluate_segmentation_quality_gate(
        mask_is_valid=True,
        mask_coverage_ratio=0.50,
        border_leakage_ratio=0.10,
        agreement_iou=0.65,
        visible_area_ratio=0.0012,
        min_crop_dim_px=20,
    )
    assert failed_tiny.status == SegmentationQualityGateStatus.EXTRACTION_FAILED

    crop_p = tmp_path / "crop.png"
    rgba_p = tmp_path / "fallback_rgba.png"
    Image.new("RGB", (64, 64), (180, 90, 40)).save(crop_p)
    Image.new("RGBA", (64, 64), (180, 90, 40, 200)).save(rgba_p)
    original_rgba_bytes = rgba_p.read_bytes()

    class _DegenerateRetrySeg:
        def retry_roi_segmentation(self, **_kwargs):
            return {
                "unet_mask": np.zeros((64, 64), dtype=np.float32),
                "val_report": MaskValidityReport(0.0, 0.0, 0.0, False),
                "recomputed_iou": 0.0,
                "usable_retry": False,
                "target_size": 384,
            }

    SessionLocal = isolated_db_session
    with SessionLocal() as db:
        job = VideoJob(
            filename="v.mp4",
            original_filename="v.mp4",
            file_path=str(tmp_path / "v.mp4"),
            file_size_bytes=100,
            status=JobStatus.PROCESSING,
        )
        db.add(job)
        db.flush()
        prod = Product(primary_video_job_id=job.id, canonical_name="Retry Guard Item", category="bed")
        db.add(prod)
        db.flush()
        obs = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            track_id=28,
            frame_index=0,
            timestamp_sec=0.0,
            bbox_x1=0,
            bbox_y1=0,
            bbox_x2=64,
            bbox_y2=64,
            coco_class_name="bed",
            original_crop_path=str(crop_p),
            rgba_asset_path=str(rgba_p),
            segmentation_iou_agreement=0.04,
            mask_is_valid=True,
        )
        db.add(obs)
        db.flush()
        prod.representative_observation_id = obs.id
        db.commit()

        agent = ProductExtractionAgent(segmentation_service=_DegenerateRetrySeg())  # type: ignore[arg-type]
        res = agent._tool_retry_segmentation(db, {"product": prod, "rep_obs": obs}, retry_idx=0)
        assert res["preserved_prior_asset"] is True
        assert rgba_p.read_bytes() == original_rgba_bytes


def test_uniform_sampled_frame_coverage_spans_full_video():
    demo_video = PROJECT_ROOT / "outputs" / "VisionExtract_LinkedIn_Demo.mp4"
    if not demo_video.exists():
        pytest.skip("Demo video not present")
    vs = VideoProcessingService()
    sampled = list(
        vs.iter_sampled_frames(
            demo_video,
            target_fps=2.0,
            max_sampled_frames=4,
            uniform_coverage=True,
        )
    )
    assert len(sampled) <= 4
    assert sampled[0].frame_index == 0
    assert sampled[-1].frame_index >= 1400, f"Expected full-duration spread, stopped at {sampled[-1].frame_index}"


def test_job_summary_video_stream_and_job_filtering(isolated_db_session):
    SessionLocal = isolated_db_session
    storage_video = settings.storage_dir / "videos" / "test_stream_dummy.mp4"
    storage_video.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42DATA"
    storage_video.write_bytes(payload_bytes)

    try:
        with SessionLocal() as db:
            job1 = VideoJob(
                filename=storage_video.name,
                original_filename="stream_test.mp4",
                file_path=str(storage_video),
                file_size_bytes=len(payload_bytes),
                sha256_hash="c" * 64,
                mime_type="video/mp4",
                width=1280,
                height=576,
                total_frames=200,
                sampled_frames=4,
                detections_count=3,
                tracks_count=2,
                processing_time_sec=3.45,
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
                processing_params_json={"catalog_mode": "packaged_products"},
            )
            job2 = VideoJob(
                filename="other.mp4",
                original_filename="other.mp4",
                file_path="F:/outside_forbidden/evil.mp4",
                file_size_bytes=10,
                mime_type="video/mp4",
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
            )
            db.add_all([job1, job2])
            db.flush()

            p1 = Product(
                primary_video_job_id=job1.id,
                canonical_name="Job1 Bottle",
                category="bottle",
                review_status=ReviewStatus.NEEDS_REVIEW,
                quality_summary_json={"quality_gate_status": "CATALOG_READY"},
            )
            p2 = Product(
                primary_video_job_id=job2.id,
                canonical_name="Job2 Cup",
                category="cup",
                review_status=ReviewStatus.APPROVED,
            )
            db.add_all([p1, p2])
            db.flush()

            db.add_all(
                [
                    ProductObservation(
                        video_job_id=job1.id,
                        product_id=p1.id,
                        track_id=1,
                        frame_index=0,
                        timestamp_sec=0.0,
                        bbox_x1=10,
                        bbox_y1=10,
                        bbox_x2=100,
                        bbox_y2=200,
                        coco_class_name="bottle",
                        is_coco_product_candidate=True,
                        detection_confidence=0.9,
                        is_representative_frame=True,
                    ),
                    ProductObservation(
                        video_job_id=job1.id,
                        product_id=None,
                        track_id=2,
                        frame_index=0,
                        timestamp_sec=0.0,
                        bbox_x1=300,
                        bbox_y1=100,
                        bbox_x2=800,
                        bbox_y2=500,
                        coco_class_name="bed",
                        is_coco_product_candidate=False,
                        detection_confidence=0.5,
                        processing_status="CONTEXT_EXCLUDED",
                    ),
                ]
            )
            db.add(
                AgentExecutionLog(
                    video_job_id=job1.id,
                    product_id=p1.id,
                    step_index=1,
                    state_before="INSPECTING",
                    state_after="ESCALATED_TO_HUMAN_REVIEW",
                    selected_action="escalate_for_review",
                    tool_name="ReviewEscalationPolicy",
                    decision_reason="Escalated for identity check",
                    retry_number=0,
                    succeeded=True,
                    duration_ms=2.5,
                )
            )
            db.commit()
            j1_id, j2_id = job1.id, job2.id

            s = get_job_processing_summary(job_id=j1_id, db=db)
            assert s["total_frames"] == 200
            assert s["sampled_frames"] == 4
            assert s["detection_count"] == 2
            assert s["unique_tracks"] == 2
            assert s["catalog_candidates"] == 1
            assert s["context_objects"] == 1
            assert s["catalog_ready_products"] == 1
            assert s["agent_escalations"] == 1
            assert s["catalog_mode"] == "packaged_products"

            vid_resp = stream_job_video(job_id=j1_id, db=db)
            assert Path(vid_resp.path).read_bytes() == payload_bytes

            with pytest.raises(HTTPException) as exc_info:
                stream_job_video(job_id=j2_id, db=db)
            assert exc_info.value.status_code == 403

            paged = list_products_paginated(
                video_job_id=j1_id,
                sort_by="created_at",
                sort_dir="desc",
                limit=20,
                offset=0,
                db=db,
            )
            assert [p.canonical_name for p in paged.items] == ["Job1 Bottle"]
    finally:
        storage_video.unlink(missing_ok=True)
