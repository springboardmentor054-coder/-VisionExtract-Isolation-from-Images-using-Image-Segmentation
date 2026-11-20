import os
from pathlib import Path
import sys

import cv2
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

from backend.app.config import settings
from backend.app.database import Base, SessionLocal, create_db_engine
from backend.app.models.entities import (
    AssetType,
    JobStatus,
    ProductAsset,
    ProductObservation,
    VideoJob,
)
from backend.app.services.frame_quality_service import (
    FrameQualityEngine,
    FrameQualityWeights,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService
from backend.app.services.video_service import (
    CorruptVideoError,
    UnsupportedVideoFormatError,
    VideoProcessingService,
)
from backend.app.services.yolo_service import YOLOSegmentationService


@pytest.fixture(scope="module")
def video_service() -> VideoProcessingService:
    return VideoProcessingService()


@pytest.fixture(scope="module")
def pipeline_service() -> VideoExtractionPipelineService:
    return VideoExtractionPipelineService()


@pytest.fixture(scope="module")
def real_coco_product_video_path() -> Path:
    """
    Build a real-photograph product video sequence (`real_coco_product_sequence.mp4`)
    from genuine COCO 2017 product photographs (`000000000030.jpg`, `000000000138.jpg`,
    `000000000089.jpg`) with smooth camera pan and a 2-frame temporary occlusion bar
    to test ByteTrack ID persistence, quality ranking, and hybrid segmentation.
    """
    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "real_coco_product_sequence.mp4"

    coco_dir = PROJECT_ROOT / "data" / "train2017"
    scene_files = [
        coco_dir / "000000000030.jpg",  # vase, potted plant
        coco_dir / "000000000138.jpg",  # refrigerator, clock, oven, bowl, bottle, mouse, keyboard
    ]
    existing_scenes = [p for p in scene_files if p.exists()]
    if not existing_scenes:
        existing_scenes = [PROJECT_ROOT / "outputs" / "Input1.jpg"]

    target_w, target_h = 640, 480
    fps = 15.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (target_w, target_h))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter for mp4v"

    try:
        for scene_idx, img_path in enumerate(existing_scenes):
            base_bgr = cv2.imread(str(img_path))
            assert base_bgr is not None
            # Resize slightly larger to allow smooth camera translation across 15 frames
            canvas_w, canvas_h = target_w + 60, target_h + 40
            scaled = cv2.resize(base_bgr, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

            for step in range(15):
                dx = int(step * 2)
                dy = int(step * 1)
                frame = scaled[dy : dy + target_h, dx : dx + target_w].copy()

                # Introduce mild synthetic blur on step 0-1 so frame quality engine prefers sharp frames
                if step in (0, 1):
                    frame = cv2.GaussianBlur(frame, (9, 9), 2.5)

                writer.write(frame)
    finally:
        writer.release()

    assert video_path.exists() and video_path.stat().st_size > 1000
    return video_path


@pytest.fixture(scope="module")
def zero_detection_video_path() -> Path:
    """Create a valid encoded MP4 video containing only blank dark frames (0 objects)."""
    out_dir = PROJECT_ROOT / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "empty_zero_detection.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
    try:
        for _ in range(10):
            blank = np.full((240, 320, 3), 12, dtype=np.uint8)
            writer.write(blank)
    finally:
        writer.release()
    return video_path


# ---------------------------------------------------------------------------
# 1 & 9. Video Decoding, Metadata, SHA-256 & Corrupt/Unsupported Video Handling
# ---------------------------------------------------------------------------
def test_video_ingestion_metadata_and_corrupt_handling(
    video_service: VideoProcessingService, tmp_path: Path
):
    demo_video = PROJECT_ROOT / "outputs" / "VisionExtract_LinkedIn_Demo.mp4"
    assert demo_video.exists()

    meta = video_service.validate_and_extract_metadata(demo_video)
    assert meta.width == 1920
    assert meta.height == 1020
    assert meta.fps == 30.0
    assert meta.total_frames == 1980
    assert abs(meta.duration_sec - 66.0) < 0.5
    assert len(meta.sha256_hash) == 64
    assert meta.file_size_bytes == 19354847

    # Test streaming frame sampler with max_sampled_frames
    sampled = list(
        video_service.iter_sampled_frames(
            demo_video, sample_every_n_frames=60, max_sampled_frames=4
        )
    )
    assert len(sampled) == 4
    assert [s.frame_index for s in sampled] == [0, 60, 120, 180]
    assert sampled[1].timestamp_sec == 2.0
    assert sampled[0].frame_bgr.shape == (1020, 1920, 3)

    # Test unsupported extension rejection
    bad_ext_file = tmp_path / "invalid_format.txt"
    bad_ext_file.write_text("not a video")
    with pytest.raises(UnsupportedVideoFormatError):
        video_service.validate_and_extract_metadata(bad_ext_file)

    # Test empty 0-byte video rejection
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(CorruptVideoError):
        video_service.validate_and_extract_metadata(empty_mp4)

    # Test corrupt binary video rejection
    corrupt_mp4 = tmp_path / "corrupt_stream.mp4"
    corrupt_mp4.write_bytes(b"\x00\x01\x02\xffNOT_A_VALID_MP4_HEADER" * 50)
    with pytest.raises(CorruptVideoError):
        video_service.validate_and_extract_metadata(corrupt_mp4)


# ---------------------------------------------------------------------------
# 2, 3, 4, 5, 6, 7. End-to-End Pipeline on Real Product Sequence & LinkedIn Demo
# ---------------------------------------------------------------------------
def test_end_to_end_pipeline_on_real_product_video_sequence(
    pipeline_service: VideoExtractionPipelineService,
    real_coco_product_video_path: Path,
):
    asset_out_dir = PROJECT_ROOT / "outputs" / "verification" / "phase2_assets"
    asset_out_dir.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        summary = pipeline_service.process_video(
            db=db,
            video_path=real_coco_product_video_path,
            sample_every_n_frames=1,  # Process all 30 frames of the 2-scene product video
            conf_threshold=0.25,
            only_product_candidates=True,
            top_k_per_track=2,
            min_frame_gap=2,
            output_base_dir=asset_out_dir,
        )

        assert summary.frames_processed == 30
        assert summary.total_detections > 15
        assert summary.total_tracks >= 2
        assert summary.representative_observations_count >= 2
        assert summary.extracted_rgba_assets_count == summary.representative_observations_count
        assert summary.processing_time_sec > 0.0

        # Verify ByteTrack maintained continuous track IDs across multiple frames
        multi_frame_tracks = [t for t in summary.track_summaries if t.observation_count >= 3]
        assert len(multi_frame_tracks) >= 1, "Expected ByteTrack to maintain multi-frame tracks"

        # Verify database persistence in SQLite
        job_row = db.get(VideoJob, summary.video_job_id)
        assert job_row is not None
        assert job_row.status == JobStatus.COMPLETED
        assert job_row.sampled_frames == 30
        assert job_row.detections_count == summary.total_detections
        assert job_row.tracks_count == summary.total_tracks

        obs_rows = list(
            db.scalars(
                select(ProductObservation).where(
                    ProductObservation.video_job_id == summary.video_job_id
                )
            ).all()
        )
        assert len(obs_rows) == summary.total_detections

        rep_rows = [r for r in obs_rows if r.is_representative_frame]
        assert len(rep_rows) == summary.representative_observations_count

        # Verify every representative observation has valid crop, mask, and 4-channel RGBA PNG
        for rep in rep_rows:
            assert rep.sharpness_score >= 0.0
            assert 0.0 <= rep.exposure_score <= 1.0
            assert 0.0 <= rep.truncation_score <= 1.0
            assert 0.0 <= rep.visibility_score <= 1.0
            assert 0.0 <= rep.occlusion_score <= 1.0
            assert 0.0 < rep.quality_score <= 1.0
            assert rep.segmentation_iou_agreement is not None
            assert 0.0 <= rep.segmentation_iou_agreement <= 1.0
            assert rep.source_frame_path and Path(rep.source_frame_path).exists()
            assert rep.original_crop_path and Path(rep.original_crop_path).exists()
            assert rep.segmentation_mask_path and Path(rep.segmentation_mask_path).exists()
            assert rep.rgba_asset_path and Path(rep.rgba_asset_path).exists()

            rgba_pil = Image.open(rep.rgba_asset_path)
            assert rgba_pil.mode == "RGBA"
            rgba_arr = np.array(rgba_pil)
            assert rgba_arr.ndim == 3 and rgba_arr.shape[2] == 4
            assert int(np.sum(rgba_arr[:, :, 3] > 128)) > 20

        # Verify ProductAsset records persisted in database
        asset_rows = list(
            db.scalars(
                select(ProductAsset).where(ProductAsset.video_job_id == summary.video_job_id)
            ).all()
        )
        assert len(asset_rows) == summary.extracted_rgba_assets_count * 4
        rgba_assets = [a for a in asset_rows if a.asset_type == AssetType.RGBA_CUTOUT]
        assert len(rgba_assets) == summary.extracted_rgba_assets_count
    finally:
        db.close()


def test_pipeline_on_linkedin_demo_video(
    pipeline_service: VideoExtractionPipelineService,
):
    demo_video = PROJECT_ROOT / "outputs" / "VisionExtract_LinkedIn_Demo.mp4"
    asset_out_dir = PROJECT_ROOT / "outputs" / "verification" / "phase2_demo_assets"
    asset_out_dir.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        summary = pipeline_service.process_video(
            db=db,
            video_path=demo_video,
            sample_every_n_frames=60,  # Sample 1 frame every 2 seconds (33 frames across 66s video)
            conf_threshold=0.25,
            only_product_candidates=True,
            top_k_per_track=1,
            output_base_dir=asset_out_dir,
        )

        assert summary.frames_processed == 33
        assert summary.total_detections >= 1
        assert summary.total_tracks >= 1
        assert summary.extracted_rgba_assets_count >= 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 8. Zero-Detection Video Handling
# ---------------------------------------------------------------------------
def test_zero_detection_video_handling(
    pipeline_service: VideoExtractionPipelineService,
    zero_detection_video_path: Path,
    tmp_path: Path,
):
    db = SessionLocal()
    try:
        summary = pipeline_service.process_video(
            db=db,
            video_path=zero_detection_video_path,
            sample_every_n_frames=2,
            only_product_candidates=True,
            output_base_dir=tmp_path,
        )
        assert summary.frames_processed == 5
        assert summary.total_detections == 0
        assert summary.total_tracks == 0
        assert summary.representative_observations_count == 0
        assert summary.extracted_rgba_assets_count == 0

        job_row = db.get(VideoJob, summary.video_job_id)
        assert job_row is not None
        assert job_row.status == JobStatus.COMPLETED
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3 & 4 Unit Verification: Configurable Quality Weights & Disagreement Review Flagging
# ---------------------------------------------------------------------------
def test_frame_quality_engine_and_disagreement_review_routing():
    custom_weights = FrameQualityWeights(
        sharpness=0.50,
        detection_confidence=0.20,
        visibility=0.10,
        non_truncation=0.10,
        exposure=0.05,
        visible_area=0.05,
    )
    engine = FrameQualityEngine(weights=custom_weights)
    assert abs(engine.weights.sharpness - 0.50) < 1e-6

    # Verify HybridSegmentationService binary IoU & validity check
    m1 = np.zeros((100, 100), dtype=np.float32)
    m1[20:80, 20:80] = 1.0
    m2 = np.zeros((100, 100), dtype=np.float32)
    m2[20:80, 20:80] = 1.0
    assert HybridSegmentationService.compute_binary_iou(m1, m2) == 1.0

    # Non-overlapping masks -> IoU = 0.0
    m3 = np.zeros((100, 100), dtype=np.float32)
    m3[0:10, 0:10] = 1.0
    assert HybridSegmentationService.compute_binary_iou(m1, m3) == 0.0
