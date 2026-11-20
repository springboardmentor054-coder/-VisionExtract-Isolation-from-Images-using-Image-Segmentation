"""
Unit tests for VisionExtract V3 optimizations:
1. Weighted multi-frame category reconciliation & `unidentified_product` uncertainty gate.
2. SAM 2 vs YOLO-seg explicit boundary-alignment & border-leakage mask arbitration.
3. EasyOCR dual 0-degree (raw + CLAHE upscaled) pass with single-char hallucination guard.
4. Selective YOLOE open-vocab fallback box IoU overlap suppression & offline asset loading.
5. V3 temporal occlusion continuity decay & distinct-brand anti-merge safeguard.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch

from backend.app.config import settings
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.identity_engine import (
    ObservationIdentityFeatures,
    ProductIdentityEngine,
)
from backend.app.services.understanding_engine import ProductUnderstandingEngine
from backend.app.services.yolo_service import DetectionInstance, YOLOSegmentationService


def _make_obs(
    obs_id: int,
    track_id: int,
    frame_index: int,
    cls_name: str,
    det_conf: float,
    quality: float = 0.75,
    ocr_tokens=None,
    brand: str = "unknown",
    emb_seed: int = 0,
) -> ObservationIdentityFeatures:
    rng = np.random.default_rng(emb_seed)
    emb = rng.standard_normal(512).astype(np.float32)
    emb /= np.linalg.norm(emb) + 1e-8
    hist = np.zeros(144, dtype=np.float32)
    hist[0] = 1.0
    return ObservationIdentityFeatures(
        observation_id=obs_id,
        video_job_id=999,
        track_id=track_id,
        frame_index=frame_index,
        timestamp_sec=frame_index / 4.0,
        bbox_xyxy=(100.0, 100.0, 260.0, 260.0),
        coco_class_name=cls_name,
        detection_confidence=det_conf,
        quality_score=quality,
        visual_embedding=emb,
        color_histogram=hist,
        ocr_tokens=list(ocr_tokens or []),
        brand_candidate=brand,
        dominant_color="black",
    )


def test_v3_category_uncertainty_and_weighted_reconciliation():
    engine = ProductIdentityEngine()

    # 1) Low-conf unverified small proxy (coaster -> cell phone at 0.498, 0 OCR) -> unidentified_product
    coaster_obs = [
        _make_obs(1, 5, 10, "cell phone", det_conf=0.31, quality=0.70, emb_seed=1),
        _make_obs(2, 5, 16, "cell phone", det_conf=0.498, quality=0.76, emb_seed=1),
    ]
    desc_coaster = engine.build_track_descriptor(5, coaster_obs)
    assert desc_coaster.coco_class_name == "unidentified_product"

    # 2) Unstable remote / mouse flip -> unidentified_product
    case_obs = [
        _make_obs(3, 6, 12, "remote", det_conf=0.52, quality=0.72, emb_seed=2),
        _make_obs(4, 6, 18, "mouse", det_conf=0.50, quality=0.72, emb_seed=2),
    ]
    desc_case = engine.build_track_descriptor(6, case_obs)
    assert desc_case.coco_class_name == "unidentified_product"

    # 3) Genuine high-confidence bottle with one weak noise frame -> bottle
    bottle_obs = [
        _make_obs(5, 1, 2, "bottle", det_conf=0.86, quality=0.82, ocr_tokens=["mirinda"], brand="Mirinda", emb_seed=3),
        _make_obs(6, 1, 8, "bottle", det_conf=0.81, quality=0.78, emb_seed=3),
        _make_obs(7, 1, 14, "vase", det_conf=0.23, quality=0.45, emb_seed=3),
    ]
    desc_bottle = engine.build_track_descriptor(1, bottle_obs)
    assert desc_bottle.coco_class_name == "bottle"

    clusters, _ = engine.resolve_product_identities([desc_coaster, desc_case, desc_bottle])
    coaster_cluster = next(c for c in clusters if 5 in c.track_ids)
    assert coaster_cluster.primary_category == "unidentified_product"
    assert coaster_cluster.needs_identity_review is True

    # Honest product naming when unidentified_product
    ue = ProductUnderstandingEngine(use_gpu=False)
    res = ue.extract_product_understanding(
        detected_category="unidentified_product",
        observation_inputs=[
            {
                "observation_id": 1,
                "timestamp_sec": 1.0,
                "crop_image": None,
                "rgba_image": None,
                "detection_confidence": 0.498,
                "precomputed_ocr": [],
            }
        ],
    )
    assert res.detected_category == "unidentified_product"
    assert "Unidentified Product (Needs Review)" in res.product_name_candidate
    assert res.is_verified_identity is False


def test_v3_segmentation_quality_arbitration():
    roi_rgb = np.full((120, 120, 3), 25, dtype=np.uint8)
    roi_rgb[25:95, 25:95] = 220

    clean_mask = np.zeros((120, 120), dtype=np.float32)
    clean_mask[25:95, 25:95] = 1.0

    # Shifted / leaking border mask (touches border pixels heavily & misses interior edges)
    leaking_mask = np.zeros((120, 120), dtype=np.float32)
    leaking_mask[0:95, 0:60] = 1.0

    q_clean = HybridSegmentationService._score_roi_mask_quality(roi_rgb, clean_mask)
    q_leak = HybridSegmentationService._score_roi_mask_quality(roi_rgb, leaking_mask)
    assert q_clean > q_leak + 0.04


def test_v3_ocr_dual_pass_and_rotation_hallucination_guard():
    ue = ProductUnderstandingEngine(use_gpu=False, min_ocr_confidence=0.25)
    small_crop = np.full((100, 140, 3), 240, dtype=np.uint8)

    raw_up, scale_raw = ue._preprocess_crop_for_ocr(small_crop, apply_clahe=False)
    clahe_up, scale_clahe = ue._preprocess_crop_for_ocr(small_crop, apply_clahe=True)
    assert scale_raw == 2.0 and scale_clahe == 2.0
    assert raw_up.shape[:2] == (200, 280)

    mock_reader = MagicMock()
    # First call (raw) returns single-char hallucination '8', second call (CLAHE) recovers 'Mirinda'
    mock_reader.readtext.side_effect = [
        [([[0, 0], [10, 0], [10, 10], [0, 10]], "8", 0.88)],
        [([[10, 10], [110, 10], [110, 40], [10, 40]], "Mirinda", 0.64)],
    ]
    ue._reader = mock_reader

    items = ue.run_ocr_on_crop(small_crop, source_observation_id=42, source_timestamp_sec=1.5)
    norms = [it.normalized_text for it in items]
    assert "mirinda" in norms
    assert "8" not in norms
    # Must NOT have invoked 90/270 rotations because 0-deg pass succeeded
    assert mock_reader.readtext.call_count == 2


def test_v3_openvocab_fallback_iou_filtering():
    svc = YOLOSegmentationService.__new__(YOLOSegmentationService)
    svc.device = "cpu"
    svc._openvocab_names = ["electric kettle", "power adapter", "phone charger", "eyewear case"]

    # Fake YOLOE result with 2 boxes: one overlaps an existing bottle (should filter),
    # one is uncovered electric kettle (should keep).
    class _FakeBoxes:
        def __init__(self):
            self.xyxy = torch.tensor([[10.0, 10.0, 110.0, 110.0], [200.0, 50.0, 340.0, 220.0]])
            self.conf = torch.tensor([0.51, 0.44])
            self.cls = torch.tensor([0, 0])

        def __len__(self):
            return len(self.xyxy)

    fake_res = SimpleNamespace(
        boxes=_FakeBoxes(),
        masks=None,
        names={0: "electric kettle"},
    )
    mock_ov = MagicMock()
    mock_ov.predict.return_value = [fake_res]
    svc._openvocab_model = mock_ov

    existing = [
        DetectionInstance(
            detection_index=0,
            class_id=39,
            class_name="bottle",
            is_coco_product_candidate=True,
            confidence=0.80,
            bbox_xyxy=(12.0, 12.0, 108.0, 108.0),
            bbox_xywh=(12.0, 12.0, 96.0, 96.0),
            area_ratio=0.1,
            instance_mask=np.zeros((300, 400), dtype=np.uint8),
        )
    ]

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    rec = svc.detect_openvocab_fallback(frame_bgr=frame, existing_detections=existing, frame_index=5)
    assert len(rec) == 1
    assert rec[0].class_name == "electric kettle"
    assert rec[0].bbox_xyxy == (200.0, 50.0, 340.0, 220.0)


def test_v3_temporal_decay_and_brand_safeguard():
    engine = ProductIdentityEngine()
    d_a = engine.build_track_descriptor(
        1,
        [_make_obs(1, 1, 0, "bottle", 0.85, brand="Mirinda", ocr_tokens=["mirinda"], emb_seed=7)],
    )
    d_b = engine.build_track_descriptor(
        2,
        [_make_obs(2, 2, 32, "bottle", 0.84, brand="India Opticals", ocr_tokens=["india opticals"], emb_seed=7)],
    )
    st_score, overlap, _, gap = engine.compute_spatial_temporal_continuity(d_a, d_b, frame_diag_px=1000.0)
    assert overlap is False
    assert abs(gap - 8.0) < 1e-6
    assert st_score > 0.70

    ev = engine.evaluate_pair(d_a, d_b, frame_diag_px=1000.0)
    assert ev.decision == "DISTINCT_SEPARATED"
    assert any("Conflicting OCR brand candidates" in r for r in ev.veto_reasons)
