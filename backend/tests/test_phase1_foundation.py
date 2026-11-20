import os
from pathlib import Path
import subprocess
import sys

from alembic import command
from alembic.config import Config
import cv2
import numpy as np
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.config import settings
from backend.app.database import Base, create_db_engine
from backend.app.main import (
    app,
    create_asset,
    create_observation,
    create_product,
    create_video_job,
    get_product,
    get_product_correction_history,
    get_video_job,
    health_check,
    list_products,
    list_video_jobs,
    update_product_with_history,
)
from backend.app.models.entities import (
    AssetType,
    CorrectionHistory,
    JobStatus,
    Product,
    ProductAsset,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.schemas.catalog import (
    CorrectionHistoryResponse,
    ProductAssetCreate,
    ProductCreate,
    ProductObservationCreate,
    ProductResponse,
    ProductUpdate,
    VideoJobCreate,
)
from backend.app.services.yolo_service import NON_PRODUCT_COCO_CLASSES, YOLOSegmentationService
from src.inference import VisionExtractPipeline
from sqlalchemy.orm import sessionmaker


@pytest.fixture(scope="module")
def sample_images() -> dict[str, Path]:
    """Provide real sample images from the repository for real model inference tests."""
    paths = {
        "input1": PROJECT_ROOT / "outputs" / "Input1.jpg",
        "input2": PROJECT_ROOT / "outputs" / "Input2.jpg",
        "input3": PROJECT_ROOT / "outputs" / "Input3.jpg",
    }
    coco_product_1 = PROJECT_ROOT / "data" / "train2017" / "000000000089.jpg"
    coco_product_2 = PROJECT_ROOT / "data" / "train2017" / "000000000138.jpg"
    if coco_product_1.exists():
        paths["coco_kitchen"] = coco_product_1
    if coco_product_2.exists():
        paths["coco_appliances"] = coco_product_2
    for key, p in paths.items():
        assert p.exists(), f"Expected real image for {key} at {p}"
    return paths


@pytest.fixture(scope="module")
def resnet_pipeline() -> VisionExtractPipeline:
    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pth"
    assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"
    return VisionExtractPipeline(model_path=str(ckpt_path), image_size=256)


@pytest.fixture(scope="module")
def yolo_service() -> YOLOSegmentationService:
    return YOLOSegmentationService()


# ---------------------------------------------------------------------------
# 1. Existing Checkpoint Loading & Metric Integrity
# ---------------------------------------------------------------------------
def test_existing_checkpoint_loads_with_recorded_iou(resnet_pipeline: VisionExtractPipeline):
    assert resnet_pipeline.checkpoint_loaded is True
    assert resnet_pipeline.checkpoint_metadata["epoch"] == 107
    recorded_iou = float(resnet_pipeline.checkpoint_metadata["validation_iou"])
    assert abs(recorded_iou - 0.6299161291122437) < 1e-4
    assert resnet_pipeline.RECORDED_VALIDATION_IOU == 0.6299


# ---------------------------------------------------------------------------
# 2. Existing Segmentation Inference & Custom Resolution Handling
# ---------------------------------------------------------------------------
def test_existing_segmentation_inference_and_resolution(
    resnet_pipeline: VisionExtractPipeline, sample_images: dict[str, Path]
):
    # Verify custom resolution is respected in constructor
    pipeline_384 = VisionExtractPipeline(
        model_path=str(PROJECT_ROOT / "checkpoints" / "best_model.pth"),
        image_size=384,
    )
    assert pipeline_384.image_size == 384

    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "test_resnet_unet_input2_rgba.png"

    rgba, mask = pipeline_384.full_pipeline(
        str(sample_images["input2"]),
        output_path=str(out_path),
        save=True,
        display=False,
        transparent=True,
    )
    orig_bgr = cv2.imread(str(sample_images["input2"]))
    h, w = orig_bgr.shape[:2]

    assert rgba.shape == (h, w, 4)
    assert mask.shape == (h, w)
    assert mask.dtype == np.float32
    assert 0.0 <= float(mask.min()) <= 0.1
    assert 0.8 <= float(mask.max()) <= 1.0
    assert out_path.exists()


# ---------------------------------------------------------------------------
# 3. RGBA Output Validation (Valid 4-Channel Alpha Channel)
# ---------------------------------------------------------------------------
def test_rgba_output_contains_valid_alpha_channel(
    resnet_pipeline: VisionExtractPipeline, sample_images: dict[str, Path]
):
    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "test_resnet_unet_input3_rgba.png"

    rgba, _ = resnet_pipeline.full_pipeline(
        str(sample_images["input3"]),
        output_path=str(out_path),
        save=True,
        display=False,
        transparent=True,
    )

    assert rgba.ndim == 3 and rgba.shape[2] == 4
    alpha = rgba[:, :, 3]
    # Verify non-trivial alpha channel: both transparent background (0) and opaque foreground (>200) exist
    transparent_pixels = int(np.sum(alpha == 0))
    foreground_pixels = int(np.sum(alpha > 200))
    assert transparent_pixels > 1000, "Expected background pixels with alpha == 0"
    assert foreground_pixels > 1000, "Expected foreground subject pixels with alpha > 200"

    # Verify saved PNG file on disk is a 4-channel RGBA image
    pil_img = Image.open(out_path)
    assert pil_img.mode == "RGBA"
    disk_arr = np.array(pil_img)
    assert disk_arr.shape == rgba.shape
    assert np.all(disk_arr[disk_arr[:, :, 3] == 0, :3] == 0)


# ---------------------------------------------------------------------------
# 4 & 5. Real YOLO Loading, GPU/CPU Inference, Visual Outputs & Zero-Detection Handling
# ---------------------------------------------------------------------------
def test_yolo_loads_and_runs_real_inference(
    yolo_service: YOLOSegmentationService, sample_images: dict[str, Path]
):
    assert yolo_service.weights_path.exists()
    assert len(yolo_service.class_names) == 80

    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Test on real image with multiple detections
    target_key = "coco_kitchen" if "coco_kitchen" in sample_images else "input1"
    vis_path = out_dir / f"yolo_verified_{target_key}.png"
    res = yolo_service.predict(
        sample_images[target_key],
        only_product_candidates=(target_key == "coco_kitchen"),
        save_visualization_path=vis_path,
    )

    assert res.has_detections is True
    assert res.num_detections >= 1
    assert vis_path.exists()

    first_det = res.detections[0]
    assert isinstance(first_det.class_id, int)
    assert isinstance(first_det.class_name, str) and len(first_det.class_name) > 0
    assert 0.25 <= first_det.confidence <= 1.0
    x1, y1, x2, y2 = first_det.bbox_xyxy
    assert x2 > x1 and y2 > y1
    assert first_det.instance_mask.shape == res.image_shape
    assert int(np.sum(first_det.instance_mask > 0)) > 50


def test_yolo_cpu_fallback_and_zero_detection_handling(
    yolo_service: YOLOSegmentationService, sample_images: dict[str, Path]
):
    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify explicit CPU fallback works on real image
    res_cpu = yolo_service.predict(
        sample_images["input2"],
        device_override="cpu",
        save_visualization_path=out_dir / "yolo_verified_input2_cpu.png",
    )
    assert res_cpu.device == "cpu"
    assert res_cpu.has_detections is True

    # Verify zero-detection handling on blank synthetic frame and non-product filtered image
    blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
    empty_vis_path = out_dir / "yolo_verified_empty.png"
    res_empty = yolo_service.predict(
        blank_img,
        save_visualization_path=empty_vis_path,
    )
    assert res_empty.has_detections is False
    assert res_empty.num_detections == 0
    assert res_empty.detections == []
    assert empty_vis_path.exists()

    # Verify non-product class filtering on Input3.jpg ('person' detected raw -> removed when filtered)
    res_unfiltered = yolo_service.predict(
        sample_images["input3"],
        only_product_candidates=False,
    )
    assert any(d.class_name in NON_PRODUCT_COCO_CLASSES for d in res_unfiltered.detections)

    res_filtered = yolo_service.predict(
        sample_images["input3"],
        only_product_candidates=True,
    )
    assert all(d.class_name not in NON_PRODUCT_COCO_CLASSES for d in res_filtered.detections)
    assert all(d.is_coco_product_candidate for d in res_filtered.detections)


# ---------------------------------------------------------------------------
# 6. Alembic Database Migrations Verification
# ---------------------------------------------------------------------------
def test_alembic_migrations_upgrade_and_downgrade(tmp_path: Path):
    test_db_path = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{test_db_path.as_posix()}"

    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # Upgrade to head
    command.upgrade(alembic_cfg, "head")
    assert test_db_path.exists()

    eng = create_db_engine(db_url)
    with eng.connect() as conn:
        tables = {
            row[0]
            for row in conn.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    expected_tables = {
        "video_jobs",
        "products",
        "product_observations",
        "product_assets",
        "correction_history",
        "alembic_version",
    }
    assert expected_tables.issubset(tables)

    # Downgrade to base and re-upgrade to head
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")
    eng.dispose()


# ---------------------------------------------------------------------------
# 7. Database CRUD & FastAPI Endpoints Verification (including Correction History)
# ---------------------------------------------------------------------------
def test_database_crud_and_fastapi_endpoints(tmp_path: Path):
    test_db_path = tmp_path / "crud_test.db"
    db_url = f"sqlite:///{test_db_path.as_posix()}"
    test_engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    # Verify FastAPI route table registration
    registered_paths = {route.path for route in app.routes if hasattr(route, "path")}
    assert "/api/v1/system/health" in registered_paths
    assert "/api/v1/jobs" in registered_paths
    assert "/api/v1/products" in registered_paths
    assert "/api/v1/observations" in registered_paths
    assert "/api/v1/assets" in registered_paths

    db = TestingSessionLocal()
    try:
        # 1. System health check
        health_data = health_check()
        assert health_data["status"] == "ok"
        assert health_data["resnet_unet_recorded_val_iou"] == 0.6299
        assert health_data["resnet_unet_checkpoint_exists"] is True
        assert health_data["yolo_checkpoint_exists"] is True

        # 2. Create VideoJob
        job = create_video_job(
            VideoJobCreate(
                filename="demo_video.mp4",
                original_filename="VisionExtract_LinkedIn_Demo.mp4",
                file_path="outputs/VisionExtract_LinkedIn_Demo.mp4",
                file_size_bytes=1048576,
                duration_sec=66.0,
                fps=30.0,
                width=1920,
                height=1020,
                total_frames=1980,
            ),
            db=db,
        )
        assert job.id is not None
        assert get_video_job(job.id, db=db).original_filename == "VisionExtract_LinkedIn_Demo.mp4"
        assert len(list_video_jobs(status_filter=JobStatus.PENDING, db=db)) == 1

        # 3. Create Product
        product = create_product(
            ProductCreate(
                canonical_name="Detected Ceramic Vase",
                category="vase",
                brand="unknown",
                description="Observable ceramic vase extracted from product video.",
                primary_color="white",
                review_status=ReviewStatus.NEEDS_REVIEW,
                review_reason="Brand not visible on packaging",
                overall_confidence=0.78,
                identity_confidence=0.85,
                ocr_confidence=0.0,
                segmentation_quality_score=0.63,
                primary_video_job_id=job.id,
            ),
            db=db,
        )
        assert product.id is not None
        assert product.brand == "unknown"

        # 4. Create ProductObservation
        obs = create_observation(
            ProductObservationCreate(
                video_job_id=job.id,
                product_id=product.id,
                track_id=1,
                frame_index=45,
                timestamp_sec=1.5,
                bbox_x1=240.6,
                bbox_y1=156.2,
                bbox_x2=408.0,
                bbox_y2=351.0,
                coco_class_id=75,
                coco_class_name="vase",
                is_coco_product_candidate=True,
                detection_confidence=0.877,
                sharpness_score=142.5,
                visibility_score=0.95,
                occlusion_score=0.05,
                segmentation_iou_agreement=0.74,
                segmentation_model_used="resnet34_unet",
                is_representative_frame=True,
            ),
            db=db,
        )
        assert obs.id is not None

        # 5. Create ProductAsset (RGBA cutout)
        asset = create_asset(
            ProductAssetCreate(
                product_id=product.id,
                observation_id=obs.id,
                video_job_id=job.id,
                asset_type=AssetType.RGBA_CUTOUT,
                file_path="outputs/verification/verified_input1_rgba.png",
                width=1200,
                height=800,
                channels=4,
                has_alpha_channel=True,
                file_size_bytes=512000,
                quality_score=0.82,
                is_primary=True,
                source_timestamp_sec=1.5,
            ),
            db=db,
        )
        assert asset.id is not None

        # 6. Update Product & Verify CorrectionHistory Persistence
        updated_prod = update_product_with_history(
            product.id,
            ProductUpdate(
                brand="ArtisanHome",
                canonical_name="ArtisanHome White Ceramic Vase",
                review_status=ReviewStatus.APPROVED,
                corrected_by="qa_operator_1",
                correction_reason="Verified brand stamp from bottom label inspection",
            ),
            db=db,
        )
        validated = ProductResponse.model_validate(updated_prod)
        assert validated.brand == "ArtisanHome"
        assert validated.review_status == ReviewStatus.APPROVED
        assert validated.approved_by == "qa_operator_1"
        assert validated.observation_count == 1
        assert len(validated.assets) == 1
        assert len(validated.correction_history) == 3

        # 7. Query Correction History endpoint directly
        history_rows = get_product_correction_history(product.id, db=db)
        fields_changed = {
            CorrectionHistoryResponse.model_validate(h).field_name for h in history_rows
        }
        assert fields_changed == {"brand", "canonical_name", "review_status"}

        # 8. Verify search & filter in list_products
        found_products = list_products(
            review_status=ReviewStatus.APPROVED,
            category="vase",
            search="ArtisanHome",
            db=db,
        )
        assert len(found_products) == 1
        assert get_product(product.id, db=db).id == product.id
    finally:
        db.close()
        test_engine.dispose()


# ---------------------------------------------------------------------------
# 8. Existing CLI & Verification Script Functionality
# ---------------------------------------------------------------------------
def test_existing_cli_and_verify_pipeline_operational(tmp_path: Path):
    cli_out = tmp_path / "cli_output_rgba.png"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "inference.py"),
        "--image",
        str(PROJECT_ROOT / "outputs" / "Input1.jpg"),
        "--output",
        str(cli_out),
        "--size",
        "256",
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert cli_out.exists()
    img = Image.open(cli_out)
    assert img.mode == "RGBA"
