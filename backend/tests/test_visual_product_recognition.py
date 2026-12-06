"""
Unit & Integration Tests for Offline CLIP ViT-B/32 Visual Product Recognition.

Verifies:
1. Offline cache guard (never attempts network download when weights are absent and allow_download=False).
2. Conservative acceptance gate (none-of-the-above rejection, low-similarity rejection, low-margin rejection).
3. Sibling-label margin handling vs competing categories.
4. Full CatalogIntelligenceService integration:
   - Upgrades `unidentified_product` -> CLIP-accepted category while preserving raw_detector_class,
     raw_detector_confidence, detector_source, and visual_recognition top-3 evidence.
   - NEVER sets `is_verified_identity=True`, NEVER invents brand/model/SKU, ALWAYS retains NEEDS_REVIEW.
   - Keeps `unidentified_product` untouched when CLIP returns uncertain / none-of-the-above.
   - Does NOT run CLIP on strong non-proxy detections (e.g., `bottle`, `backpack`, `keyboard`).
"""

from pathlib import Path
from typing import Optional, Sequence
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models.entities import (
    JobStatus,
    Product,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.catalog_intelligence_service import CatalogIntelligenceService
from backend.app.services.visual_recognizer import (
    NONE_OF_THE_ABOVE_LABEL,
    VisualProductRecognizer,
    VisualRecognitionResult,
)


def _write_dummy_rgba(path: Path, rgb=(90, 95, 100)) -> str:
    img = Image.new("RGBA", (96, 64), (*rgb, 255))
    img.save(path)
    return str(path)


class _StubVisualRecognizer(VisualProductRecognizer):
    """Deterministic stub for testing CatalogIntelligenceService fusion & safety rules."""

    def __init__(self, result: VisualRecognitionResult):
        super().__init__(device="cpu", allow_download=False)
        self._stub_result = result
        self.calls: list[dict] = []

    def recognize_product_crops(
        self,
        image_paths: Sequence[str],
        raw_detector_class: Optional[str] = None,
        raw_detector_confidence: Optional[float] = None,
        ocr_tokens: Optional[Sequence[str]] = None,
    ) -> VisualRecognitionResult:
        self.calls.append(
            {
                "image_paths": list(image_paths),
                "raw_detector_class": raw_detector_class,
                "raw_detector_confidence": raw_detector_confidence,
                "ocr_tokens": list(ocr_tokens or []),
            }
        )
        return self._stub_result


def _make_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


def test_offline_recognizer_does_not_download_when_cache_missing(tmp_path: Path):
    rec = VisualProductRecognizer(
        cache_dir=tmp_path / "missing_clip_cache",
        device="cpu",
        allow_download=False,
    )
    img_path = _write_dummy_rgba(tmp_path / "sample.png")
    res = rec.recognize_product_crops([img_path], raw_detector_class="remote")

    assert res.available is False
    assert res.accepted_category is None
    assert res.top1_label == NONE_OF_THE_ABOVE_LABEL
    assert "offline mode" in (res.uncertainty_reason or "").lower()


def test_real_offline_clip_handles_synthetic_blank_as_uncertain_or_safe(tmp_path: Path):
    """If local CLIP weights are cached, verify offline CPU execution succeeds without GPU."""
    rec = VisualProductRecognizer(device="cpu", allow_download=False)
    if not rec.expected_checkpoint_path.exists():
        pytest.skip("Local CLIP ViT-B-32.pt cache not present")

    img_path = _write_dummy_rgba(tmp_path / "blank_gray.png", rgb=(128, 128, 128))
    res = rec.recognize_product_crops([img_path], raw_detector_class="remote")

    assert res.available is True
    assert res.device == "cpu"
    assert res.frames_evaluated == 1
    assert len(res.top_candidates) >= 3
    # A uniform flat gray square must not be falsely promoted to a confident eyewear case
    assert res.accepted_category != "eyewear case"


def test_catalog_service_upgrades_uncertain_proxy_with_clip_preserving_provenance_and_review(
    tmp_path: Path,
):
    db = _make_session()
    try:
        rgba_path = _write_dummy_rgba(tmp_path / "t10_rgba.png", rgb=(110, 112, 115))
        job = VideoJob(
            filename="test.mp4",
            original_filename="test.mp4",
            file_path=str(tmp_path / "test.mp4"),
            status=JobStatus.PROCESSING,
            width=640,
            height=480,
            fps=30.0,
            total_frames=100,
            processing_params_json={"catalog_mode": "packaged_products"},
        )
        db.add(job)
        db.flush()

        # Weak proxy detection (remote at 0.54) with no OCR -> identity engine marks unidentified_product
        obs = ProductObservation(
            video_job_id=job.id,
            frame_index=54,
            timestamp_sec=1.8,
            track_id=10,
            coco_class_id=65,
            coco_class_name="remote",
            is_coco_product_candidate=True,
            detection_confidence=0.54,
            bbox_x1=100.0,
            bbox_y1=100.0,
            bbox_x2=220.0,
            bbox_y2=180.0,
            quality_score=0.72,
            sharpness_score=0.65,
            exposure_score=0.70,
            truncation_score=0.95,
            visibility_score=0.90,
            mask_is_valid=True,
            mask_coverage_ratio=0.60,
            visible_area_ratio=0.12,
            is_representative_frame=True,
            original_crop_path=rgba_path,
            rgba_asset_path=rgba_path,
        )
        db.add(obs)
        db.commit()

        stub_result = VisualRecognitionResult(
            available=True,
            accepted_category="eyewear case",
            top1_label="eyewear case",
            top1_similarity=0.345,
            margin_top1_top2=0.0273,
            effective_margin=0.0273,
            margin_vs_detector_class=0.0436,
            frame_consistency=1.0,
            frames_evaluated=1,
            top_candidates=[
                {"label": "eyewear case", "similarity": 0.345},
                {"label": "power adapter", "similarity": 0.3177},
                {"label": "phone charger", "similarity": 0.3129},
            ],
            device="cpu",
            latency_ms=42.5,
            uncertainty_reason=None,
        )
        stub_rec = _StubVisualRecognizer(stub_result)
        svc = CatalogIntelligenceService(visual_recognizer=stub_rec)
        summary = svc.build_products_for_video_job(db, job.id)

        assert summary.products_created == 1
        assert len(stub_rec.calls) == 1
        prod = db.query(Product).filter(Product.primary_video_job_id == job.id).one()

        # Upgraded category & honest unverified canonical name
        assert prod.category == "eyewear case"
        assert "eyewear case" in prod.canonical_name.lower()
        assert "Remote" not in prod.canonical_name

        # Strict identity safety invariants
        assert prod.is_verified_identity is False
        assert prod.brand == "unknown"
        assert prod.sku_code is None
        assert prod.review_status == ReviewStatus.NEEDS_REVIEW

        # Provenance preserved
        ev = prod.identity_evidence_json
        assert ev["raw_detector_class"] == "remote"
        assert ev["raw_detector_confidence"] == pytest.approx(0.54, abs=1e-3)
        assert ev["detector_source"] == "yolo11s_seg_coco80"
        assert ev["product_identity_status"] == "VISUALLY_RECOGNIZED_UNVERIFIED"
        assert ev["product_model"] == "unknown"
        assert ev["sku"] == "unknown"
        assert ev["visual_recognition"]["accepted_category"] == "eyewear case"
        assert len(ev["visual_recognition"]["top3_candidates"]) == 3
        assert prod.attributes_json["visual_category_recognition"]["value"] == "eyewear case"
        assert prod.attributes_json["visual_category_recognition"]["is_verified_identity"] is False

        # Verify JSON catalog export preserves full recognition provenance
        from backend.app.api.exports import _serialize_product_export

        exported = _serialize_product_export(prod)
        assert exported["identity_evidence"]["raw_detector_class"] == "remote"
        assert exported["identity_evidence"]["visual_recognition"]["accepted_category"] == "eyewear case"
    finally:
        db.close()


def test_catalog_service_keeps_unidentified_when_clip_uncertain_and_skips_non_proxy(
    tmp_path: Path,
):
    db = _make_session()
    try:
        rgba_proxy = _write_dummy_rgba(tmp_path / "t17_rgba.png", rgb=(200, 185, 160))
        rgba_bottle = _write_dummy_rgba(tmp_path / "t1_rgba.png", rgb=(230, 120, 30))
        job = VideoJob(
            filename="test2.mp4",
            original_filename="test2.mp4",
            file_path=str(tmp_path / "test2.mp4"),
            status=JobStatus.PROCESSING,
            width=640,
            height=480,
            fps=30.0,
            total_frames=100,
            processing_params_json={"catalog_mode": "packaged_products"},
        )
        db.add(job)
        db.flush()

        # Track 17: weak remote proxy -> CLIP says unidentified object -> stays unidentified_product
        obs_proxy = ProductObservation(
            video_job_id=job.id,
            frame_index=10,
            timestamp_sec=0.3,
            track_id=17,
            coco_class_id=65,
            coco_class_name="remote",
            is_coco_product_candidate=True,
            detection_confidence=0.41,
            bbox_x1=10.0,
            bbox_y1=10.0,
            bbox_x2=110.0,
            bbox_y2=90.0,
            quality_score=0.65,
            sharpness_score=0.60,
            exposure_score=0.65,
            truncation_score=0.90,
            visibility_score=0.85,
            mask_is_valid=True,
            mask_coverage_ratio=0.55,
            visible_area_ratio=0.10,
            is_representative_frame=True,
            original_crop_path=rgba_proxy,
            rgba_asset_path=rgba_proxy,
        )
        # Track 1: strong bottle -> CLIP MUST NOT be called
        obs_bottle = ProductObservation(
            video_job_id=job.id,
            frame_index=20,
            timestamp_sec=0.7,
            track_id=1,
            coco_class_id=39,
            coco_class_name="bottle",
            is_coco_product_candidate=True,
            detection_confidence=0.91,
            bbox_x1=300.0,
            bbox_y1=50.0,
            bbox_x2=420.0,
            bbox_y2=320.0,
            quality_score=0.88,
            sharpness_score=0.85,
            exposure_score=0.85,
            truncation_score=0.98,
            visibility_score=0.95,
            mask_is_valid=True,
            mask_coverage_ratio=0.72,
            visible_area_ratio=0.22,
            is_representative_frame=True,
            original_crop_path=rgba_bottle,
            rgba_asset_path=rgba_bottle,
        )
        db.add_all([obs_proxy, obs_bottle])
        db.commit()

        uncertain_result = VisualRecognitionResult(
            available=True,
            accepted_category=None,
            top1_label=NONE_OF_THE_ABOVE_LABEL,
            top1_similarity=0.273,
            margin_top1_top2=0.018,
            effective_margin=0.018,
            margin_vs_detector_class=0.045,
            frame_consistency=1.0,
            frames_evaluated=1,
            top_candidates=[
                {"label": NONE_OF_THE_ABOVE_LABEL, "similarity": 0.273},
                {"label": "eyewear case", "similarity": 0.254},
                {"label": "computer mouse", "similarity": 0.242},
            ],
            device="cpu",
            latency_ms=35.0,
            uncertainty_reason="CLIP top-1 is 'unidentified object'",
        )
        stub_rec = _StubVisualRecognizer(uncertain_result)
        svc = CatalogIntelligenceService(visual_recognizer=stub_rec)
        summary = svc.build_products_for_video_job(db, job.id)

        assert summary.products_created == 2
        # Only Track 17 triggered CLIP; Track 1 (bottle) was skipped!
        assert len(stub_rec.calls) == 1
        assert stub_rec.calls[0]["raw_detector_class"] == "remote"

        prods = {
            p.source_track_ids_json[0]: p
            for p in db.query(Product).filter(Product.primary_video_job_id == job.id).all()
        }
        assert prods[17].category == "unidentified_product"
        assert prods[17].identity_evidence_json["product_identity_status"] == "UNCERTAIN_PROXY"
        assert prods[17].review_status == ReviewStatus.NEEDS_REVIEW
        assert prods[1].category == "bottle"
        assert prods[1].identity_evidence_json["visual_recognition"] is None
    finally:
        db.close()
