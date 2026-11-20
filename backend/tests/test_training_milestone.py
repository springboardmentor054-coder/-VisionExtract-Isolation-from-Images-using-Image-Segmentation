from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.services.dataset_loaders import SKU110KDatasetLoader
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService
from backend.app.services.yolo_service import YOLOSegmentationService


def test_training_checkpoints_and_originals_preserved():
    assert settings.resnet_unet_checkpoint.exists()
    assert settings.yolo_seg_checkpoint.exists()
    assert settings.retail_detector_checkpoint.exists()
    assert settings.retail_seg_checkpoint.exists()
    # Original legacy checkpoints must remain preserved on disk untouched
    assert (PROJECT_ROOT / "checkpoints" / "sku110k_yolov8n_best.pt").exists()
    assert (PROJECT_ROOT / "checkpoints" / "coco_retail_yolov8n_seg_best.pt").exists()
    # Default mode must remain conservative coco_seg unless explicitly switched
    assert settings.detector_mode == "coco_seg"


def test_retail_detector_inference_bbox_validity_and_cpu_fallback():
    sku_test = SKU110KDatasetLoader().get_split("test")
    assert len(sku_test) >= 1
    sample = sku_test[0]

    retail_svc = YOLOSegmentationService(detector_mode="retail_detector")
    res_gpu = retail_svc.predict(sample.image_path)
    assert res_gpu.num_detections > 10
    h_img, w_img = res_gpu.image_shape
    for det in res_gpu.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        assert 0.0 <= x1 < x2 <= float(w_img)
        assert 0.0 <= y1 < y2 <= float(h_img)
        assert det.is_coco_product_candidate is True

    # Verify explicit CPU fallback on retail_detector
    res_cpu = retail_svc.predict(sample.image_path, device_override="cpu")
    assert res_cpu.device == "cpu"
    assert res_cpu.num_detections > 10


def test_hybrid_detector_segmenter_mode_and_coordinate_alignment():
    sku_test = SKU110KDatasetLoader().get_split("test")
    sample = sku_test[0]

    hybrid_svc = YOLOSegmentationService(
        detector_mode="hybrid_detector_segmenter", conf_threshold=0.45
    )
    res = hybrid_svc.predict(sample.image_path)
    assert res.has_detections is True
    h_img, w_img = res.image_shape
    for det in res.detections[:5]:
        assert det.instance_mask.shape == (h_img, w_img)
        assert det.instance_mask.dtype == np.uint8


def test_video_pipeline_integration_with_switched_model_config(tmp_path: Path):
    from sqlalchemy.orm import sessionmaker
    from backend.app.database import Base, create_db_engine

    retail_seg_svc = YOLOSegmentationService(detector_mode="retail_seg")
    assert retail_seg_svc.weights_path == settings.retail_seg_checkpoint
    assert retail_seg_svc.weights_path.exists()

    pipeline = VideoExtractionPipelineService(yolo_service=retail_seg_svc)
    lasot_bottle_vid = PROJECT_ROOT / "data" / "external" / "lasot" / "videos" / "bottle-2.mp4"
    assert lasot_bottle_vid.exists()

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'switched_cfg.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = TestSession()
    try:
        summary = pipeline.process_video(
            db=db,
            video_path=lasot_bottle_vid,
            sample_every_n_frames=5,
            top_k_per_track=1,
            output_base_dir=tmp_path,
        )
        assert summary.frames_processed == 9
    finally:
        db.close()
        engine.dispose()
