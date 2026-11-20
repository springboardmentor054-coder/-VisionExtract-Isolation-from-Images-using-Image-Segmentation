"""
Phase 4 Agentic Orchestration Scenarios (`backend/tests/test_phase4_agent_scenarios.py`).

Tests the stateful `ProductExtractionAgent` decision loop across genuine CV/OCR/Identity
scenarios, safety bounds (max_steps, max_retries_per_tool, timeout), and audit logging.
"""

from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.agents.extraction_agent import (
    AgentPolicyConfig,
    AgentState,
    ProductExtractionAgent,
)
from backend.app.database import Base, create_db_engine
from backend.app.models.entities import (
    AgentExecutionLog,
    AssetType,
    DuplicateCandidate,
    JobStatus,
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
from backend.app.services.understanding_engine import ProductUnderstandingEngine


REAL_VIDEO_PATH = PROJECT_ROOT / "outputs" / "verification" / "real_coco_product_sequence.mp4"


@pytest.fixture(scope="module")
def shared_engines():
    seg_svc = HybridSegmentationService()
    und_eng = ProductUnderstandingEngine()
    id_eng = ProductIdentityEngine(unet_pipeline=seg_svc.unet_pipeline)
    return seg_svc, und_eng, id_eng


@pytest.fixture()
def isolated_db(tmp_path: Path) -> sessionmaker:
    db_file = tmp_path / "phase4_agent_scenarios.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _find_sample_crop_path() -> Path:
    crops_dir = PROJECT_ROOT / "outputs" / "verification" / "phase2_assets" / "crops"
    candidates = sorted(crops_dir.glob("*.png")) + sorted(crops_dir.glob("*.jpg"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"Expected existing crop image under {crops_dir}")


def _create_labeled_product_crop(dest_path: Path, label_text: str = "VERDE ORGANIC 750ml") -> Path:
    """Create a realistic product crop by stamping readable packaging text onto a real COCO crop."""
    src_crop = _find_sample_crop_path()
    img = Image.open(src_crop).convert("RGB").resize((320, 320))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 120, 300, 195], fill=(248, 248, 248), outline=(25, 25, 25), width=2)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((34, 146), label_text, fill=(10, 10, 10), font=font)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path)
    return dest_path


def _seed_base_job(db: Session, video_path: Path) -> VideoJob:
    job = VideoJob(
        filename=video_path.name,
        original_filename=video_path.name,
        file_path=str(video_path),
        file_size_bytes=video_path.stat().st_size if video_path.exists() else 1024,
        sha256_hash=f"agent-test-{video_path.name}",
        duration_sec=1.0,
        fps=10.0,
        width=640,
        height=480,
        total_frames=10,
        sampled_frames=2,
        status=JobStatus.PROCESSING,
        current_stage="AGENT_ORCHESTRATION",
        progress_percent=85.0,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def test_scenario_a_high_quality_verified_auto_accept(isolated_db, shared_engines, tmp_path: Path):
    """Scenario A: Verified identity + good frame quality + valid segmentation -> ACCEPTED_BY_AGENT."""
    seg_svc, und_eng, id_eng = shared_engines
    crop_path = _create_labeled_product_crop(tmp_path / "good_crop.png")

    with isolated_db() as db:
        job = _seed_base_job(db, REAL_VIDEO_PATH)
        prod = Product(
            primary_video_job_id=job.id,
            canonical_name="Verde Organic Bottle",
            category="bottle",
            brand="VERDE",
            size_or_weight="750ml",
            primary_color="green",
            ocr_confidence=0.92,
            is_verified_identity=True,
            identity_confidence=0.91,
            overall_confidence=0.88,
            segmentation_quality_score=0.79,
            observation_count=1,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add(prod)
        db.flush()

        obs = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=0,
            timestamp_sec=0.0,
            track_id=1,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.92,
            bbox_x1=50,
            bbox_y1=40,
            bbox_x2=250,
            bbox_y2=320,
            visible_area_ratio=0.18,
            sharpness_score=0.82,
            exposure_score=0.84,
            truncation_score=0.96,
            visibility_score=0.90,
            quality_score=0.88,
            is_representative_frame=True,
            original_crop_path=str(crop_path),
            rgba_asset_path=str(crop_path),
            segmentation_iou_agreement=0.78,
            mask_is_valid=True,
            mask_coverage_ratio=0.52,
        )
        db.add(obs)
        db.flush()
        prod.representative_observation_id = obs.id
        db.add(
            OCRResultRecord(
                observation_id=obs.id,
                product_id=prod.id,
                raw_text="VERDE ORGANIC 750ml",
                normalized_text="verde organic 750ml",
                confidence=0.92,
                bbox_polygon_json=[],
            )
        )
        db.commit()

        agent = ProductExtractionAgent(seg_svc, und_eng, id_eng)
        summary = agent.process_product(db, prod)

        assert summary.terminal_state == AgentState.ACCEPTED_BY_AGENT.value
        assert summary.review_status == ReviewStatus.APPROVED.value
        assert summary.approval_source == "AUTO_AGENT"
        assert "accept_catalog_record" in summary.actions_taken

        logs = list(
            db.scalars(
                select(AgentExecutionLog).where(AgentExecutionLog.product_id == prod.id)
            ).all()
        )
        assert len(logs) >= 1
        assert logs[-1].state_after == AgentState.ACCEPTED_BY_AGENT.value
        assert logs[-1].succeeded is True


def test_scenario_b_blurry_frame_selects_alternative_frame(isolated_db, shared_engines, tmp_path: Path):
    """Scenario B: Blurry representative frame triggers `select_alternative_frame` onto sharper observation."""
    seg_svc, und_eng, id_eng = shared_engines
    video_copy = tmp_path / "coco_seq.mp4"
    shutil.copy2(REAL_VIDEO_PATH, video_copy)

    with isolated_db() as db:
        job = _seed_base_job(db, video_copy)
        prod = Product(
            primary_video_job_id=job.id,
            canonical_name="Cup Product",
            category="cup",
            brand="ACME",
            ocr_confidence=0.85,
            is_verified_identity=True,
            identity_confidence=0.88,
            overall_confidence=0.20,
            observation_count=2,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add(prod)
        db.flush()

        # Blurry primary observation
        obs_blurry = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=0,
            timestamp_sec=0.0,
            track_id=5,
            coco_class_id=41,
            coco_class_name="cup",
            is_coco_product_candidate=True,
            detection_confidence=0.85,
            bbox_x1=120,
            bbox_y1=90,
            bbox_x2=340,
            bbox_y2=360,
            visible_area_ratio=0.19,
            sharpness_score=0.08,  # below min_sharpness 0.25
            exposure_score=0.75,
            truncation_score=0.90,
            visibility_score=0.88,
            quality_score=0.20,
            is_representative_frame=True,
            mask_is_valid=True,
            segmentation_iou_agreement=0.72,
        )
        # Sharp alternative observation (no rgba yet -> forces real extraction from video frame!)
        obs_sharp = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=5,
            timestamp_sec=0.5,
            track_id=5,
            coco_class_id=41,
            coco_class_name="cup",
            is_coco_product_candidate=True,
            detection_confidence=0.91,
            bbox_x1=120,
            bbox_y1=90,
            bbox_x2=340,
            bbox_y2=360,
            visible_area_ratio=0.19,
            sharpness_score=0.85,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.92,
            quality_score=0.89,
            is_representative_frame=False,
        )
        db.add_all([obs_blurry, obs_sharp])
        db.flush()
        prod.representative_observation_id = obs_blurry.id
        db.commit()

        agent = ProductExtractionAgent(seg_svc, und_eng, id_eng)
        summary = agent.process_product(db, prod)

        db.refresh(prod)
        db.refresh(obs_sharp)
        assert "select_alternative_frame" in summary.actions_taken
        assert prod.representative_observation_id == obs_sharp.id
        assert obs_sharp.is_representative_frame is True
        assert obs_sharp.rgba_asset_path is not None and Path(obs_sharp.rgba_asset_path).exists()


def test_scenario_c_poor_segmentation_retries_at_higher_res_idempotently(
    isolated_db, shared_engines, tmp_path: Path
):
    """Scenario C: Poor mask validity triggers `retry_segmentation` at 384px without duplicating assets."""
    seg_svc, und_eng, id_eng = shared_engines
    crop_path = _create_labeled_product_crop(tmp_path / "seg_retry_crop.png")
    rgba_path = tmp_path / "initial_rgba.png"
    Image.new("RGBA", (256, 256), (0, 0, 0, 255)).save(rgba_path)

    with isolated_db() as db:
        job = _seed_base_job(db, REAL_VIDEO_PATH)
        prod = Product(
            primary_video_job_id=job.id,
            canonical_name="Test Bottle",
            category="bottle",
            brand="VERDE",
            ocr_confidence=0.88,
            is_verified_identity=True,
            identity_confidence=0.86,
            overall_confidence=0.80,
            observation_count=1,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add(prod)
        db.flush()

        obs = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=1,
            timestamp_sec=0.1,
            track_id=2,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.89,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=310,
            bbox_y2=310,
            visible_area_ratio=0.25,
            sharpness_score=0.80,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.90,
            quality_score=0.85,
            is_representative_frame=True,
            original_crop_path=str(crop_path),
            rgba_asset_path=str(rgba_path),
            segmentation_iou_agreement=0.20,  # below min_seg_agreement_iou 0.55
            mask_is_valid=False,
        )
        db.add(obs)
        db.flush()

        existing_asset = ProductAsset(
            video_job_id=job.id,
            product_id=prod.id,
            observation_id=obs.id,
            asset_type=AssetType.RGBA_CUTOUT,
            file_path=str(rgba_path),
            width=256,
            height=256,
            channels=4,
            has_alpha_channel=True,
            file_size_bytes=rgba_path.stat().st_size,
            sha256_hash="init",
            is_primary=True,
        )
        db.add(existing_asset)
        prod.representative_observation_id = obs.id
        db.commit()

        agent = ProductExtractionAgent(seg_svc, und_eng, id_eng)
        summary = agent.process_product(db, prod)

        db.refresh(obs)
        assert "retry_segmentation" in summary.actions_taken
        assert "384px_retry" in (obs.segmentation_model_used or "") or "512px_retry" in (
            obs.segmentation_model_used or ""
        )
        # Idempotency check: no duplicate RGBA asset rows created
        rgba_assets = list(
            db.scalars(
                select(ProductAsset).where(
                    ProductAsset.observation_id == obs.id,
                    ProductAsset.asset_type == AssetType.RGBA_CUTOUT,
                )
            ).all()
        )
        assert len(rgba_assets) == 1
        # Mask agreement remained low -> still escalates safely rather than fake-accepting
        assert summary.terminal_state == AgentState.ESCALATED_TO_HUMAN_REVIEW.value


def test_scenario_d_missing_ocr_reruns_ocr_on_alternative_observation(
    isolated_db, shared_engines, tmp_path: Path
):
    """Scenario D: Missing OCR triggers `rerun_ocr` on alternative observation and extracts real text."""
    seg_svc, und_eng, id_eng = shared_engines
    blank_crop = tmp_path / "blank_crop.png"
    Image.new("RGB", (256, 256), (120, 130, 140)).save(blank_crop)
    labeled_crop = _create_labeled_product_crop(tmp_path / "labeled_alt.png", "VERDE ORGANIC 750ml")

    with isolated_db() as db:
        job = _seed_base_job(db, REAL_VIDEO_PATH)
        prod = Product(
            primary_video_job_id=job.id,
            canonical_name="Unknown Bottle",
            category="bottle",
            brand="unknown",
            ocr_confidence=0.0,
            is_verified_identity=False,
            identity_confidence=0.75,
            overall_confidence=0.80,
            observation_count=2,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add(prod)
        db.flush()

        obs_primary = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=0,
            timestamp_sec=0.0,
            track_id=9,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.90,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=240,
            bbox_y2=240,
            visible_area_ratio=0.2,
            sharpness_score=0.85,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.90,
            quality_score=0.88,
            is_representative_frame=True,
            original_crop_path=str(blank_crop),
            rgba_asset_path=str(blank_crop),
            segmentation_iou_agreement=0.78,
            mask_is_valid=True,
        )
        obs_alt = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=3,
            timestamp_sec=0.3,
            track_id=9,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.91,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=300,
            bbox_y2=300,
            visible_area_ratio=0.25,
            sharpness_score=0.84,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.90,
            quality_score=0.84,
            is_representative_frame=False,
            original_crop_path=str(labeled_crop),
            rgba_asset_path=str(labeled_crop),
            segmentation_iou_agreement=0.75,
            mask_is_valid=True,
        )
        db.add_all([obs_primary, obs_alt])
        db.flush()
        prod.representative_observation_id = obs_primary.id
        db.commit()

        agent = ProductExtractionAgent(seg_svc, und_eng, id_eng)
        summary = agent.process_product(db, prod)

        db.refresh(prod)
        assert "rerun_ocr" in summary.actions_taken
        assert prod.ocr_confidence > 0.0
        ocr_logs = [
            l
            for l in db.scalars(
                select(AgentExecutionLog).where(AgentExecutionLog.product_id == prod.id)
            ).all()
            if l.selected_action == "rerun_ocr"
        ]
        assert len(ocr_logs) >= 1
        assert ocr_logs[0].tool_output_json.get("ocr_found", 0) >= 1


def test_scenario_e_conflicts_and_ambiguous_duplicate_escalate(
    isolated_db, shared_engines, tmp_path: Path
):
    """Scenario E: Conflicting attributes + ambiguous duplicate -> flags conflicts, checks identity, escalates."""
    seg_svc, und_eng, id_eng = shared_engines
    crop_path = _create_labeled_product_crop(tmp_path / "conflict_crop.png")

    with isolated_db() as db:
        job = _seed_base_job(db, REAL_VIDEO_PATH)
        p1 = Product(
            primary_video_job_id=job.id,
            canonical_name="Soda Can A",
            category="bottle",
            brand="BRAND_A",
            ocr_confidence=0.85,
            is_verified_identity=True,
            identity_confidence=0.82,
            overall_confidence=0.85,
            visual_embedding_json=[0.1] * 512,
            color_histogram_json=[0.05] * 24,
            observation_count=1,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        p2 = Product(
            primary_video_job_id=job.id,
            canonical_name="Soda Can B",
            category="bottle",
            brand="BRAND_B",
            ocr_confidence=0.85,
            is_verified_identity=True,
            identity_confidence=0.82,
            overall_confidence=0.84,
            visual_embedding_json=[0.1] * 512,
            color_histogram_json=[0.05] * 24,
            observation_count=1,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add_all([p1, p2])
        db.flush()

        obs = ProductObservation(
            video_job_id=job.id,
            product_id=p1.id,
            frame_index=0,
            timestamp_sec=0.0,
            track_id=1,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.90,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=200,
            bbox_y2=200,
            visible_area_ratio=0.2,
            sharpness_score=0.85,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.90,
            quality_score=0.85,
            is_representative_frame=True,
            original_crop_path=str(crop_path),
            rgba_asset_path=str(crop_path),
            segmentation_iou_agreement=0.80,
            mask_is_valid=True,
        )
        db.add(obs)
        db.flush()
        p1.representative_observation_id = obs.id

        db.add(
            ProductAttributeRecord(
                product_id=p1.id,
                attribute_name="brand_candidate",
                attribute_value="BRAND_A",
                is_known=True,
                confidence_score=0.75,
                extraction_method="ocr",
                has_conflict=True,
                conflict_details_json={"candidates": ["BRAND_A", "BRAND_B"]},
            )
        )
        db.add(
            DuplicateCandidate(
                video_job_id=job.id,
                product_a_id=p1.id,
                product_b_id=p2.id,
                embedding_similarity=0.83,
                color_similarity=0.80,
                composite_similarity=0.82,
                decision="AMBIGUOUS_NEEDS_REVIEW",
                reason="Close appearance score",
            )
        )
        db.commit()

        agent = ProductExtractionAgent(seg_svc, und_eng, id_eng)
        summary = agent.process_product(db, p1)

        assert "flag_attribute_conflicts" in summary.actions_taken
        assert "reevaluate_identity" in summary.actions_taken
        assert summary.terminal_state == AgentState.ESCALATED_TO_HUMAN_REVIEW.value
        assert summary.review_status == ReviewStatus.NEEDS_REVIEW.value
        assert summary.approval_source == "NONE"


def test_scenario_f_tool_failure_retry_limit_and_timeout_guards(
    isolated_db, shared_engines, tmp_path: Path
):
    """Scenario F (isolated failure injection): Repeated tool exception stops at retry limit in FAILED_ESCALATED."""
    seg_svc, und_eng, id_eng = shared_engines
    crop_path = _create_labeled_product_crop(tmp_path / "fail_crop.png")

    with isolated_db() as db:
        job = _seed_base_job(db, REAL_VIDEO_PATH)
        prod = Product(
            primary_video_job_id=job.id,
            canonical_name="Broken Tool Item",
            category="bottle",
            brand="VERDE",
            ocr_confidence=0.90,
            is_verified_identity=True,
            identity_confidence=0.90,
            overall_confidence=0.80,
            observation_count=1,
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add(prod)
        db.flush()

        obs = ProductObservation(
            video_job_id=job.id,
            product_id=prod.id,
            frame_index=0,
            timestamp_sec=0.0,
            track_id=1,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.90,
            bbox_x1=10,
            bbox_y1=10,
            bbox_x2=200,
            bbox_y2=200,
            visible_area_ratio=0.2,
            sharpness_score=0.85,
            exposure_score=0.80,
            truncation_score=0.95,
            visibility_score=0.90,
            quality_score=0.85,
            is_representative_frame=True,
            original_crop_path=str(crop_path),
            rgba_asset_path=str(crop_path),
            segmentation_iou_agreement=0.10,
            mask_is_valid=False,
        )
        db.add(obs)
        db.flush()
        prod.representative_observation_id = obs.id
        db.commit()

        # 1) Repeated tool error test (max_retries_per_tool=2)
        agent = ProductExtractionAgent(
            seg_svc,
            und_eng,
            id_eng,
            policy=AgentPolicyConfig(max_steps_per_product=6, max_retries_per_tool=2),
        )

        def _failing_seg_tool(db_sess, ev, retry_idx):
            raise RuntimeError(f"Injected segmentation runtime failure #{retry_idx + 1}")

        agent._tool_retry_segmentation = _failing_seg_tool  # type: ignore[method-assign]
        summary = agent.process_product(db, prod)

        assert summary.terminal_state == AgentState.FAILED_ESCALATED.value
        assert summary.review_status == ReviewStatus.NEEDS_REVIEW.value
        assert summary.approval_source == "NONE"
        assert "retry_segmentation_failed_escalated" in summary.actions_taken

        error_logs = [
            l
            for l in db.scalars(
                select(AgentExecutionLog).where(AgentExecutionLog.product_id == prod.id)
            ).all()
            if not l.succeeded
        ]
        assert len(error_logs) == 2

        # 2) Timeout guard test
        timeout_agent = ProductExtractionAgent(
            seg_svc,
            und_eng,
            id_eng,
            policy=AgentPolicyConfig(timeout_sec=-1.0),
        )
        timeout_summary = timeout_agent.process_product(db, prod)
        assert timeout_summary.terminal_state == AgentState.FAILED_ESCALATED.value
        assert "escalate_timeout" in timeout_summary.actions_taken

        # 3) Max steps guard test
        max_steps_agent = ProductExtractionAgent(
            seg_svc,
            und_eng,
            id_eng,
            policy=AgentPolicyConfig(max_steps_per_product=0),
        )
        max_steps_summary = max_steps_agent.process_product(db, prod)
        assert max_steps_summary.terminal_state == AgentState.ESCALATED_TO_HUMAN_REVIEW.value
        assert "escalate_max_steps" in max_steps_summary.actions_taken
