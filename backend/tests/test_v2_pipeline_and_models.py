"""
Stage 9 Regression & Reliability Tests (`test_v2_pipeline_and_models.py`).

Covers:
1. Detection-to-mask coordinate alignment and non-square ROI scaling inside
   `HybridSegmentationService.extract_and_segment_observation`.
2. Invalid mask rejection (empty, degenerate saturated full-box, border-leaking)
   and safe bounding-box fallback behavior.
3. Runtime detector mode switching (`coco_seg`, `retail_detector`, `retail_seg`,
   `hybrid_detector_segmenter`), missing checkpoint fallback, and CPU fallback when
   CUDA is unavailable.
4. Catalog eligibility for expanded taxonomy (`packaged_retail_product`).
5. Fragmented track identity verification across `bottle` / `vase` proxy flips
   and simultaneous-frame co-occurrence anti-merge protection.
"""

from pathlib import Path
import sys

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

from backend.app.services.catalog_eligibility import (
    CatalogMode,
    classify_coco_eligibility,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.identity_engine import (
    ProductIdentityEngine,
    TrackIdentityDescriptor,
)
from backend.app.services.yolo_service import DetectionInstance, YOLOSegmentationService


class _DummyCenterUNetPipeline:
    """Deterministic stub mimicking VisionExtractPipeline on resized ROI crops."""

    image_size = 256

    def __init__(self, mode: str = "valid_center"):
        self.mode = mode
        self.device = torch.device("cpu")
        self.model = torch.nn.Identity()

    def segment_array(self, roi_rgb: np.ndarray, refinement: bool = True, refinement_intensity: float = 0.6):
        h, w = roi_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        if self.mode == "valid_center":
            cy1, cy2 = int(h * 0.15), int(h * 0.85)
            cx1, cx2 = int(w * 0.2), int(w * 0.8)
            mask[cy1:cy2, cx1:cx2] = 0.92
        elif self.mode == "empty":
            pass
        elif self.mode == "saturated_full":
            mask[:, :] = 0.98
        return roi_rgb, mask

    def clean_mask(self, mask: np.ndarray, image_guide: np.ndarray = None, refinement_intensity: float = 0.6) -> np.ndarray:
        return np.clip(mask.astype(np.float32), 0.0, 1.0)

    def create_rgba_cutout(self, roi_rgb: np.ndarray, soft_mask: np.ndarray) -> np.ndarray:
        alpha = np.clip(np.round(soft_mask * 255.0), 0, 255).astype(np.uint8)
        return np.dstack([roi_rgb, alpha])


def test_detection_to_mask_alignment_and_roi_scaling(tmp_path: Path):
    frame_h, frame_w = 576, 1280
    frame_bgr = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    # Place clear product texture at [400, 120, 560, 460]
    cv2.rectangle(frame_bgr, (400, 120), (560, 460), (200, 180, 90), -1)

    full_yolo_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    # Centered foreground within the bounding box
    full_yolo_mask[150:430, 430:530] = 1

    det = DetectionInstance(
        detection_index=0,
        class_id=39,
        class_name="bottle",
        is_coco_product_candidate=True,
        confidence=0.88,
        bbox_xyxy=(400.0, 120.0, 560.0, 460.0),
        bbox_xywh=(160.0, 340.0, 0.0, 0.0),
        area_ratio=round((160.0 * 340.0) / (frame_h * frame_w), 4),
        instance_mask=full_yolo_mask,
        track_id=1,
        frame_index=10,
        timestamp_sec=0.33,
    )

    svc = HybridSegmentationService(unet_pipeline=_DummyCenterUNetPipeline("valid_center"))
    out = svc.extract_and_segment_observation(
        frame_bgr=frame_bgr,
        detection=det,
        job_id=999,
        observation_id=1,
        output_base_dir=tmp_path,
    )

    rx1, ry1, rx2, ry2 = out.roi_bbox_xyxy
    expected_w, expected_h = rx2 - rx1, ry2 - ry1
    assert out.width == expected_w
    assert out.height == expected_h
    assert rx1 <= 400 and ry1 <= 120 and rx2 >= 560 and ry2 >= 460

    rgba = Image.open(out.rgba_asset_path)
    assert rgba.mode == "RGBA"
    assert rgba.size == (expected_w, expected_h)
    alpha = np.asarray(rgba)[:, :, 3]
    # Center should be opaque, top-left padding corner should remain transparent
    assert alpha[expected_h // 2, expected_w // 2] > 200
    assert alpha[0, 0] < 30
    assert out.mask_is_valid is True
    assert out.agreement_iou > 0.4


def test_invalid_segmentation_mask_rejection_and_rule3_fallback(tmp_path: Path):
    # Empty mask rejected
    empty_rep = HybridSegmentationService.evaluate_mask_validity(np.zeros((80, 80), dtype=np.float32))
    assert empty_rep.is_valid is False
    assert empty_rep.coverage_ratio == 0.0

    # Wall-to-wall saturated mask rejected (>97% coverage & high border leakage)
    full_rep = HybridSegmentationService.evaluate_mask_validity(np.ones((80, 80), dtype=np.float32))
    assert full_rep.is_valid is False
    assert full_rep.border_leakage_ratio >= 0.99

    # Rule 3 fallback: both YOLO mask and UNet mask invalid -> preserves RGBA file creation with needs_review=True
    frame_bgr = np.full((300, 400, 3), 120, dtype=np.uint8)
    det = DetectionInstance(
        detection_index=0,
        class_id=39,
        class_name="bottle",
        is_coco_product_candidate=True,
        confidence=0.55,
        bbox_xyxy=(100.0, 50.0, 220.0, 250.0),
        bbox_xywh=(120.0, 200.0, 0.0, 0.0),
        area_ratio=0.2,
        instance_mask=np.zeros((300, 400), dtype=np.uint8),
        track_id=2,
        frame_index=0,
        timestamp_sec=0.0,
    )
    svc = HybridSegmentationService(unet_pipeline=_DummyCenterUNetPipeline("empty"))
    out = svc.extract_and_segment_observation(
        frame_bgr=frame_bgr,
        detection=det,
        job_id=998,
        observation_id=2,
        output_base_dir=tmp_path,
    )
    assert out.mask_is_valid is False
    assert out.needs_review is True
    assert Path(out.rgba_asset_path).exists()


def test_runtime_detector_mode_cpu_fallback_and_eligibility(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # Ensure packaged_retail_product from v2 multi-source detector is a valid product candidate
    elig_pkg = classify_coco_eligibility("packaged_retail_product", CatalogMode.PACKAGED_PRODUCTS)
    assert elig_pkg.is_catalog_candidate is True
    assert elig_pkg.role == "CATALOG_CANDIDATE"

    elig_furn = classify_coco_eligibility("packaged_retail_product", CatalogMode.FURNITURE_AND_ELECTRONICS)
    assert elig_furn.is_catalog_candidate is False

    # Test CPU fallback when CUDA is unavailable & fallback when configured retail checkpoint missing
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from backend.app.config import settings

    monkeypatch.setattr(settings, "retail_detector_checkpoint", tmp_path / "nonexistent_det.pt")
    svc = YOLOSegmentationService(detector_mode="retail_detector", device="cuda")
    assert svc.device == "cpu"
    assert svc.detector_mode == "coco_seg"

    with pytest.raises(ValueError):
        YOLOSegmentationService(detector_mode="unsupported_mode_xyz")


def test_fragmented_track_identity_merging_and_anti_merge_guards():
    engine = ProductIdentityEngine(unet_pipeline=_DummyCenterUNetPipeline("valid_center"))
    emb_base = np.ones(512, dtype=np.float32)
    emb_base /= np.linalg.norm(emb_base)
    hist_base = np.zeros(144, dtype=np.float32)
    hist_base[0] = 0.8
    hist_base[128] = 0.6

    # Fragmented tracks for same bottle after COCO class proxy flip (bottle vs vase) + matching OCR
    t_a = TrackIdentityDescriptor(
        track_id=6,
        video_job_id=10,
        coco_class_name="bottle",
        observation_ids=[1, 2],
        frame_indices=[0, 12],
        first_timestamp_sec=0.0,
        last_timestamp_sec=1.5,
        first_bbox_xyxy=(300.0, 120.0, 380.0, 340.0),
        last_bbox_xyxy=(305.0, 122.0, 385.0, 342.0),
        representative_observation_id=2,
        representative_image_path=None,
        centroid_embedding=emb_base,
        centroid_color_histogram=hist_base,
        intra_track_cohesion=0.95,
        ocr_tokens=["HYDRA", "PURE"],
    )
    t_b_proxy_with_ocr = TrackIdentityDescriptor(
        track_id=43,
        video_job_id=10,
        coco_class_name="vase",
        observation_ids=[3, 4],
        frame_indices=[24, 36],
        first_timestamp_sec=2.0,
        last_timestamp_sec=3.0,
        first_bbox_xyxy=(308.0, 124.0, 388.0, 344.0),
        last_bbox_xyxy=(310.0, 125.0, 390.0, 345.0),
        representative_observation_id=3,
        representative_image_path=None,
        centroid_embedding=emb_base,
        centroid_color_histogram=hist_base,
        intra_track_cohesion=0.95,
        ocr_tokens=["HYDRA", "PURE"],
    )
    res_merge = engine.evaluate_pair(t_a, t_b_proxy_with_ocr, frame_diag_px=1400.0)
    assert res_merge.decision == "AUTO_MERGED"

    # Co-occurring tracks in the same frame must NOT auto-merge even if visually similar
    t_b_simultaneous = TrackIdentityDescriptor(
        track_id=44,
        video_job_id=10,
        coco_class_name="bottle",
        observation_ids=[5],
        frame_indices=[12],
        first_timestamp_sec=1.5,
        last_timestamp_sec=1.5,
        first_bbox_xyxy=(700.0, 120.0, 780.0, 340.0),
        last_bbox_xyxy=(700.0, 120.0, 780.0, 340.0),
        representative_observation_id=5,
        representative_image_path=None,
        centroid_embedding=emb_base,
        centroid_color_histogram=hist_base,
        intra_track_cohesion=0.95,
        ocr_tokens=["HYDRA", "PURE"],
    )
    res_overlap = engine.evaluate_pair(t_a, t_b_simultaneous, frame_diag_px=1400.0)
    assert res_overlap.decision != "AUTO_MERGED"
    assert any("co-occur" in r.lower() for r in res_overlap.veto_reasons)


def test_same_object_overlapping_dual_class_tracks_merge_while_side_by_side_do_not():
    """
    Task 3 regression: Co-localized duplicate detector boxes on the exact same object
    (`IoU >= 0.50` across shared frames, e.g., bottle vs packaged_retail_product) must auto-merge,
    whereas side-by-side co-occurring products (even sharing the same class) must remain separate.
    """
    engine = ProductIdentityEngine(unet_pipeline=_DummyCenterUNetPipeline("valid_center"))
    emb = np.ones(512, dtype=np.float32)
    emb /= np.linalg.norm(emb)
    hist = np.zeros(144, dtype=np.float32)
    hist[2] = 0.8
    hist[130] = 0.6

    track_bottle = TrackIdentityDescriptor(
        track_id=2,
        video_job_id=75,
        coco_class_name="bottle",
        observation_ids=[1, 2],
        frame_indices=[0, 35],
        first_timestamp_sec=0.0,
        last_timestamp_sec=1.17,
        first_bbox_xyxy=(460.0, 2.0, 666.0, 510.0),
        last_bbox_xyxy=(460.0, 2.0, 666.0, 510.0),
        representative_observation_id=2,
        representative_image_path=None,
        centroid_embedding=emb,
        centroid_color_histogram=hist,
        intra_track_cohesion=0.95,
        frame_bboxes={
            0: (460.0, 2.0, 666.0, 510.0),
            35: (460.0, 2.0, 666.0, 510.0),
        },
    )
    track_pkg_duplicate = TrackIdentityDescriptor(
        track_id=3,
        video_job_id=75,
        coco_class_name="packaged_retail_product",
        observation_ids=[3, 4],
        frame_indices=[0, 35],
        first_timestamp_sec=0.0,
        last_timestamp_sec=1.17,
        first_bbox_xyxy=(462.0, 4.0, 664.0, 508.0),
        last_bbox_xyxy=(462.0, 4.0, 664.0, 508.0),
        representative_observation_id=4,
        representative_image_path=None,
        centroid_embedding=emb,
        centroid_color_histogram=hist,
        intra_track_cohesion=0.95,
        frame_bboxes={
            0: (462.0, 4.0, 664.0, 508.0),
            35: (462.0, 4.0, 664.0, 508.0),
        },
    )
    ev_dup = engine.evaluate_pair(track_bottle, track_pkg_duplicate, frame_diag_px=1400.0)
    assert ev_dup.decision == "AUTO_MERGED"

    # Side-by-side separate bottle in the same frames (e.g. thermos next to Mirinda bottle)
    track_side_bottle = TrackIdentityDescriptor(
        track_id=1,
        video_job_id=75,
        coco_class_name="bottle",
        observation_ids=[5, 6],
        frame_indices=[0, 35],
        first_timestamp_sec=0.0,
        last_timestamp_sec=1.17,
        first_bbox_xyxy=(675.0, 67.0, 790.0, 460.0),
        last_bbox_xyxy=(675.0, 67.0, 790.0, 460.0),
        representative_observation_id=5,
        representative_image_path=None,
        centroid_embedding=emb,
        centroid_color_histogram=hist,
        intra_track_cohesion=0.95,
        frame_bboxes={
            0: (675.0, 67.0, 790.0, 460.0),
            35: (675.0, 67.0, 790.0, 460.0),
        },
    )
    ev_sep = engine.evaluate_pair(track_bottle, track_side_bottle, frame_diag_px=1400.0)
    assert ev_sep.decision != "AUTO_MERGED"
    assert any("co-occur" in r.lower() for r in ev_sep.veto_reasons)


def test_bbox_support_envelope_prevents_neighbor_bleed():
    support = HybridSegmentationService.build_bbox_support_envelope(
        bbox_xyxy=(100.0, 100.0, 200.0, 220.0),
        rx1=80,
        ry1=80,
        roi_w=160,
        roi_h=180,
        margin_px=4,
    )
    # Inside bounding box must remain full 1.0
    assert float(support[60, 60]) == pytest.approx(1.0)
    # Far edge inside ROI padding (neighboring object region) must be 0.0
    assert float(support[0, 0]) == 0.0
    assert float(support[179, 159]) == 0.0


def test_retry_segmentation_retains_higher_quality_existing_valid_mask(tmp_path: Path):
    from sqlalchemy.orm import sessionmaker
    from backend.app.agents.extraction_agent import ProductExtractionAgent
    from backend.app.database import Base, create_db_engine
    from backend.app.models.entities import JobStatus, Product, ProductObservation, ReviewStatus, VideoJob
    from backend.app.services.hybrid_segmentation_service import MaskValidityReport

    db_file = tmp_path / "retry_retain.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    crop_p = tmp_path / "crop.png"
    mask_p = tmp_path / "good_mask.png"
    rgba_p = tmp_path / "good_rgba.png"
    Image.new("RGB", (100, 100), (140, 120, 100)).save(crop_p)
    good_mask = np.zeros((100, 100), dtype=np.uint8)
    good_mask[20:80, 25:75] = 255
    cv2.imwrite(str(mask_p), good_mask)
    rgba_arr = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba_arr[:, :, :3] = 140
    rgba_arr[:, :, 3] = good_mask
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_p)
    orig_rgba_bytes = rgba_p.read_bytes()

    class _WorseRetrySeg(HybridSegmentationService):
        def __init__(self):
            self.unet_pipeline = _DummyCenterUNetPipeline("valid_center")

        def retry_roi_segmentation(self, **_kwargs):
            leaking = np.ones((100, 100), dtype=np.float32) * 0.9
            leaking[:, 45:55] = 0.0
            return {
                "unet_mask": leaking,
                "val_report": MaskValidityReport(
                    coverage_ratio=0.72,
                    border_leakage_ratio=0.82,
                    largest_component_ratio=0.50,
                    is_valid=True,
                ),
                "recomputed_iou": 0.41,
                "usable_retry": True,
                "target_size": 384,
            }

    try:
        with TestSession() as db:
            job = VideoJob(
                filename="v.mp4",
                original_filename="v.mp4",
                file_path=str(crop_p),
                file_size_bytes=100,
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
            )
            db.add(job)
            db.flush()
            prod = Product(
                primary_video_job_id=job.id,
                canonical_name="Test Bottle",
                category="bottle",
                review_status=ReviewStatus.NEEDS_REVIEW,
            )
            db.add(prod)
            db.flush()
            obs = ProductObservation(
                video_job_id=job.id,
                product_id=prod.id,
                track_id=1,
                frame_index=0,
                bbox_x1=10,
                bbox_y1=10,
                bbox_x2=90,
                bbox_y2=90,
                coco_class_name="bottle",
                is_coco_product_candidate=True,
                original_crop_path=str(crop_p),
                segmentation_mask_path=str(mask_p),
                rgba_asset_path=str(rgba_p),
                segmentation_iou_agreement=0.45,
                mask_is_valid=True,
                is_representative_frame=True,
            )
            db.add(obs)
            db.commit()
            prod.representative_observation_id = obs.id
            db.commit()

            agent = ProductExtractionAgent(segmentation_service=_WorseRetrySeg())
            ev = agent._inspect_product_evidence(db, prod)
            res = agent._tool_retry_segmentation(db, ev, retry_idx=0)
            assert res["preserved_prior_asset"] is True
            assert res.get("retained_higher_quality_mask") is True
            assert rgba_p.read_bytes() == orig_rgba_bytes
    finally:
        engine.dispose()
