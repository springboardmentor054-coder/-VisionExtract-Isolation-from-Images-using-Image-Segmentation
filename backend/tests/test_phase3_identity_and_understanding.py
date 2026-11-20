import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.database import SessionLocal
from backend.app.models.entities import (
    DuplicateCandidate,
    OCRResultRecord,
    Product,
    ProductAttributeRecord,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.catalog_intelligence_service import CatalogIntelligenceService
from backend.app.services.identity_engine import (
    IdentityMatchingConfig,
    ObservationIdentityFeatures,
    ProductIdentityEngine,
    TrackIdentityDescriptor,
)
from backend.app.services.quality_engine import (
    ObservationActionDecision,
    QualityAndReliabilityEngine,
)
from backend.app.services.understanding_engine import ProductUnderstandingEngine


@pytest.fixture(scope="module")
def understanding_engine() -> ProductUnderstandingEngine:
    return ProductUnderstandingEngine()


@pytest.fixture(scope="module")
def identity_engine() -> ProductIdentityEngine:
    return ProductIdentityEngine()


@pytest.fixture(scope="module")
def quality_engine() -> QualityAndReliabilityEngine:
    return QualityAndReliabilityEngine()


@pytest.fixture(scope="module")
def catalog_intelligence_service(
    identity_engine: ProductIdentityEngine,
    understanding_engine: ProductUnderstandingEngine,
    quality_engine: QualityAndReliabilityEngine,
) -> CatalogIntelligenceService:
    return CatalogIntelligenceService(
        identity_engine=identity_engine,
        understanding_engine=understanding_engine,
        quality_engine=quality_engine,
    )


def _create_real_packaging_crop(
    base_crop_bgr: np.ndarray,
    brand_text: str,
    variant_text: str,
    qty_text: str,
    banner_color_bgr: Tuple[int, int, int],
) -> np.ndarray:
    """
    Overlay realistic high-contrast packaging label typography onto a real product crop
    so EasyOCR can be tested on realistic packaging text, quantities, and variants.
    """
    canvas = cv2.resize(base_crop_bgr, (320, 400), interpolation=cv2.INTER_CUBIC)
    # Draw label panel on the product surface
    cv2.rectangle(canvas, (30, 90), (290, 290), (248, 248, 248), -1)
    cv2.rectangle(canvas, (30, 90), (290, 145), banner_color_bgr, -1)
    cv2.rectangle(canvas, (30, 90), (290, 290), (40, 40, 40), 2)

    cv2.putText(
        canvas,
        brand_text,
        (45, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        variant_text,
        (45, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        qty_text,
        (45, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 80, 20),
        2,
        cv2.LINE_AA,
    )
    return canvas


# ---------------------------------------------------------------------------
# 1, 2, 3. Labeled Product Identity Benchmark (Grouping, Separation & Duplicates)
# ---------------------------------------------------------------------------
def test_labeled_identity_evaluation_benchmark(
    identity_engine: ProductIdentityEngine,
    understanding_engine: ProductUnderstandingEngine,
):
    """
    Construct a 10-track, 7-ground-truth-identity benchmark from real COCO product crops
    and real OCR-labeled product crops.
    Evaluates:
      - Same-product observation grouping across fragmented tracks (3 true-positive merge pairs).
      - Different-product separation within the same COCO category ('vase' vs 'vase', 'clock' vs 'clock').
      - Different-variant separation via OCR quantity safeguard ('500g' vs '250g').
      - Co-occurring track duplicate candidate detection (flagged as AMBIGUOUS_NEEDS_REVIEW).
    """
    coco_dir = PROJECT_ROOT / "data" / "train2017"
    out_dir = PROJECT_ROOT / "outputs" / "verification" / "phase3_identity_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real COCO images and extract real object crops
    img_0030 = cv2.imread(str(coco_dir / "000000000030.jpg"))  # vase
    img_0078 = cv2.imread(str(coco_dir / "000000000078.jpg"))  # different vase + clock
    img_0138 = cv2.imread(str(coco_dir / "000000000138.jpg"))  # clock + bottle
    img_0064 = cv2.imread(str(coco_dir / "000000000064.jpg"))  # different clock

    vase_a_crop1 = img_0030[156:351, 240:408].copy()
    vase_a_crop2 = img_0030[152:348, 236:405].copy()  # slight camera pan fragment of Vase A
    vase_b_crop = img_0078[344:611, 29:260].copy()  # physically different Vase B

    clock_a_crop1 = img_0138[19:89, 316:384].copy()
    clock_a_crop2 = img_0138[17:91, 314:386].copy()  # slight camera pan fragment of Clock A
    clock_b_crop = img_0064[49:193, 116:260].copy()  # physically different Clock B

    bottle_base = img_0138[406:460, 91:116].copy()
    pkg_apex_500g_1 = _create_real_packaging_crop(
        bottle_base, "APEX", "ORIGINAL", "500g", (180, 50, 30)
    )
    pkg_apex_500g_2 = _create_real_packaging_crop(
        bottle_base, "APEX", "ORIGINAL", "500g", (176, 52, 32)
    )
    # Visually similar package & same brand 'APEX', but different variant 'DECAF' and quantity '250g'
    pkg_apex_250g = _create_real_packaging_crop(
        bottle_base, "APEX", "DECAF", "250g", (180, 50, 30)
    )

    # Save benchmark crops for visual inspection
    benchmark_specs = [
        # (track_id, gt_identity, category, img_bgr, frame_indices, bbox_xyxy)
        (101, "GT_VASE_A", "vase", vase_a_crop1, [1, 2, 3], (240.0, 156.0, 408.0, 351.0)),
        (102, "GT_VASE_A", "vase", vase_a_crop2, [6, 7, 8], (236.0, 152.0, 405.0, 348.0)),
        (103, "GT_VASE_B", "vase", vase_b_crop, [15, 16, 17], (29.0, 344.0, 260.0, 611.0)),
        (201, "GT_CLOCK_A", "clock", clock_a_crop1, [20, 21, 22], (316.0, 19.0, 384.0, 89.0)),
        (202, "GT_CLOCK_A", "clock", clock_a_crop2, [25, 26, 27], (314.0, 17.0, 386.0, 91.0)),
        (203, "GT_CLOCK_B", "clock", clock_b_crop, [35, 36, 37], (116.0, 49.0, 260.0, 193.0)),
        (301, "GT_APEX_500G", "bottle", pkg_apex_500g_1, [40, 41], (100.0, 100.0, 220.0, 300.0)),
        (302, "GT_APEX_500G", "bottle", pkg_apex_500g_2, [44, 45], (104.0, 102.0, 224.0, 302.0)),
        (303, "GT_APEX_250G", "bottle", pkg_apex_250g, [50, 51], (100.0, 100.0, 220.0, 300.0)),
        # Track 304: co-occurring identical bottle in the SAME frames [40, 41] at a different position
        (304, "GT_APEX_500G_COOCCUR", "bottle", pkg_apex_500g_1, [40, 41], (400.0, 100.0, 520.0, 300.0)),
    ]

    descriptors: List[TrackIdentityDescriptor] = []
    gt_by_track: Dict[int, str] = {}

    for idx, (tid, gt_id, cat, crop_bgr, frames, bbox) in enumerate(benchmark_specs, start=1):
        crop_path = out_dir / f"track_{tid}_{gt_id}.png"
        cv2.imwrite(str(crop_path), crop_bgr)
        gt_by_track[tid] = gt_id

        emb = identity_engine.extract_visual_embedding(crop_path)
        col_hist = identity_engine.extract_color_histogram(crop_path)
        ocr_items = understanding_engine.run_ocr_on_crop(
            crop_path, source_observation_id=idx, source_timestamp_sec=float(frames[0]) / 10.0
        )
        und = understanding_engine.extract_product_understanding(
            detected_category=cat,
            observation_inputs=[
                {
                    "observation_id": idx,
                    "timestamp_sec": float(frames[0]) / 10.0,
                    "crop_image": crop_path,
                    "rgba_image": crop_path,
                    "detection_confidence": 0.90,
                    "precomputed_ocr": ocr_items,
                }
            ],
        )

        feat = ObservationIdentityFeatures(
            observation_id=idx,
            video_job_id=999,
            track_id=tid,
            frame_index=frames[0],
            timestamp_sec=float(frames[0]) / 10.0,
            bbox_xyxy=bbox,
            coco_class_name=cat,
            detection_confidence=0.90,
            quality_score=0.92,
            visual_embedding=emb,
            color_histogram=col_hist,
            ocr_tokens=[i.normalized_text for i in ocr_items],
            brand_candidate=und.brand_candidate,
            quantity_candidate=und.quantity_or_weight,
            barcode_value=und.barcode_or_qr,
            dominant_color=und.dominant_color,
            rgba_or_crop_path=str(crop_path),
        )
        desc = identity_engine.build_track_descriptor(tid, [feat])
        desc.frame_indices = frames
        desc.first_timestamp_sec = float(frames[0]) / 10.0
        desc.last_timestamp_sec = float(frames[-1]) / 10.0
        descriptors.append(desc)

    clusters, pairwise_evals = identity_engine.resolve_product_identities(
        descriptors, frame_diag_px=800.0
    )

    # Ground-truth fragmented same-product pairs that SHOULD auto-merge:
    expected_merge_pairs: Set[Tuple[int, int]] = {(101, 102), (201, 202), (301, 302)}
    predicted_merge_pairs: Set[Tuple[int, int]] = {
        (min(e.track_a_id, e.track_b_id), max(e.track_a_id, e.track_b_id))
        for e in pairwise_evals
        if e.decision == "AUTO_MERGED"
    }

    tp_merges = len(expected_merge_pairs & predicted_merge_pairs)
    fp_merges = len(predicted_merge_pairs - expected_merge_pairs)
    fn_merges = len(expected_merge_pairs - predicted_merge_pairs)
    all_pairs_count = len(pairwise_evals)  # 45 pairs
    tn_separations = (all_pairs_count - len(expected_merge_pairs)) - fp_merges

    precision = tp_merges / max(1, tp_merges + fp_merges)
    recall = tp_merges / max(1, tp_merges + fn_merges)

    # Save evaluation report JSON for inspection
    eval_report = {
        "evaluated_tracks": len(descriptors),
        "ground_truth_identities": 7,
        "total_pairwise_comparisons": all_pairs_count,
        "true_positive_merges": tp_merges,
        "false_positive_merges": fp_merges,
        "false_negative_merges": fn_merges,
        "true_negative_separations": tn_separations,
        "merge_precision": round(precision, 4),
        "merge_recall": round(recall, 4),
        "resolved_clusters": [c.track_ids for c in clusters],
        "ambiguous_candidates": [
            {
                "pair": (e.track_a_id, e.track_b_id),
                "sim": e.composite_similarity,
                "vetoes": e.veto_reasons,
            }
            for e in pairwise_evals
            if e.decision == "AMBIGUOUS_NEEDS_REVIEW"
        ],
    }
    (out_dir / "identity_evaluation_report.json").write_text(
        json.dumps(eval_report, indent=2)
    )

    assert tp_merges == 3, f"Expected all 3 fragmented same-product pairs to merge, got {predicted_merge_pairs}"
    assert fp_merges == 0, f"Expected 0 false-positive merges, got {predicted_merge_pairs - expected_merge_pairs}"
    assert len(clusters) == 7, f"Expected 10 tracks to resolve into 7 distinct product clusters, got {[c.track_ids for c in clusters]}"

    # Verify Track 301 (500g) and Track 303 (250g) were separated due to conflicting quantity
    pair_301_303 = next(
        e for e in pairwise_evals if {e.track_a_id, e.track_b_id} == {301, 303}
    )
    assert pair_301_303.decision == "DISTINCT_SEPARATED"
    assert any("Conflicting visible quantities" in r for r in pair_301_303.veto_reasons)

    # Verify Track 301 and Track 304 (simultaneous in frame 40, 41) were NOT auto-merged,
    # and were routed to AMBIGUOUS_NEEDS_REVIEW
    pair_301_304 = next(
        e for e in pairwise_evals if {e.track_a_id, e.track_b_id} == {301, 304}
    )
    assert pair_301_304.decision == "AMBIGUOUS_NEEDS_REVIEW"
    assert any("co-occur simultaneously" in r for r in pair_301_304.veto_reasons)


# ---------------------------------------------------------------------------
# 4, 5, 6, 7. Real EasyOCR Extraction, Grounded Attributes, Unknown & Conflict Handling
# ---------------------------------------------------------------------------
def test_real_ocr_and_grounded_attribute_extraction(
    understanding_engine: ProductUnderstandingEngine,
):
    out_dir = PROJECT_ROOT / "outputs" / "verification" / "phase3_identity_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test OCR and attribute extraction on labeled product crop
    coco_dir = PROJECT_ROOT / "data" / "train2017"
    base_img = cv2.imread(str(coco_dir / "000000000030.jpg"))[156:351, 240:408]
    labeled_crop_1 = _create_real_packaging_crop(
        base_img, "VERDE", "ORGANIC", "750ml", (35, 135, 55)
    )
    labeled_crop_2 = _create_real_packaging_crop(
        base_img, "VERDE", "ORGANIC", "750ml", (35, 135, 55)
    )

    res = understanding_engine.extract_product_understanding(
        detected_category="bottle",
        observation_inputs=[
            {
                "observation_id": 10,
                "timestamp_sec": 1.2,
                "crop_image": labeled_crop_1,
                "rgba_image": labeled_crop_1,
                "detection_confidence": 0.91,
            },
            {
                "observation_id": 11,
                "timestamp_sec": 1.8,
                "crop_image": labeled_crop_2,
                "rgba_image": labeled_crop_2,
                "detection_confidence": 0.93,
            },
        ],
    )

    assert len(res.ocr_detections) >= 4
    # Verify deduplication reduced repeated lines across the 2 observations
    assert len(res.deduplicated_ocr) < len(res.ocr_detections)
    assert res.brand_candidate.upper() == "VERDE"
    assert res.quantity_or_weight == "750ml"
    assert res.variant_candidate.lower() == "organic"
    assert res.barcode_or_qr == "unknown"  # No barcode was present -> must be 'unknown'
    assert res.has_attribute_conflicts is False
    assert "750ml" in res.grounded_description

    # 2. Test unbranded / unreadable crop -> all unsupported fields MUST be 'unknown'
    unlabeled_vase = cv2.imread(str(coco_dir / "000000000030.jpg"))[156:351, 240:408]
    res_unlabeled = understanding_engine.extract_product_understanding(
        detected_category="vase",
        observation_inputs=[
            {
                "observation_id": 20,
                "timestamp_sec": 0.5,
                "crop_image": unlabeled_vase,
                "rgba_image": unlabeled_vase,
                "detection_confidence": 0.88,
            }
        ],
    )
    assert res_unlabeled.detected_category == "vase"
    assert res_unlabeled.brand_candidate == "unknown"
    assert res_unlabeled.quantity_or_weight == "unknown"
    assert res_unlabeled.barcode_or_qr == "unknown"
    assert res_unlabeled.is_verified_identity is False
    assert res_unlabeled.attributes["detected_category"].is_verified_identity is False

    # 3. Test conflicting OCR evidence across two observations -> flagged for human review
    conflict_crop_a = _create_real_packaging_crop(
        base_img, "SOLAR", "CLASSIC", "250ml", (200, 40, 40)
    )
    conflict_crop_b = _create_real_packaging_crop(
        base_img, "LUNAR", "CLASSIC", "500ml", (200, 40, 40)
    )
    res_conflict = understanding_engine.extract_product_understanding(
        detected_category="bottle",
        observation_inputs=[
            {
                "observation_id": 30,
                "timestamp_sec": 2.0,
                "crop_image": conflict_crop_a,
                "rgba_image": conflict_crop_a,
                "detection_confidence": 0.89,
            },
            {
                "observation_id": 31,
                "timestamp_sec": 2.5,
                "crop_image": conflict_crop_b,
                "rgba_image": conflict_crop_b,
                "detection_confidence": 0.90,
            },
        ],
    )
    assert res_conflict.has_attribute_conflicts is True
    assert len(res_conflict.conflict_reasons) >= 1


# ---------------------------------------------------------------------------
# 8 & 9. Quality & Review Routing + End-to-End Database Integration on Video Jobs
# ---------------------------------------------------------------------------
def test_quality_engine_and_database_integration_on_video_jobs(
    catalog_intelligence_service: CatalogIntelligenceService,
    quality_engine: QualityAndReliabilityEngine,
):
    # Verify observation decision rules
    rep_blur = quality_engine.evaluate_observation_decision(
        observation_id=1,
        detection_confidence=0.85,
        sharpness_score=0.10,  # Below min_sharpness_score (0.25)
        exposure_score=0.80,
        truncation_score=0.95,
        visibility_score=0.90,
        segmentation_agreement_iou=0.80,
        mask_is_valid=True,
    )
    assert rep_blur.decision == ObservationActionDecision.REQUEST_ANOTHER_FRAME
    assert rep_blur.request_another_frame is True

    rep_bad_seg = quality_engine.evaluate_observation_decision(
        observation_id=2,
        detection_confidence=0.85,
        sharpness_score=0.90,
        exposure_score=0.80,
        truncation_score=0.95,
        visibility_score=0.90,
        segmentation_agreement_iou=0.25,  # Below 0.55
        mask_is_valid=True,
    )
    assert rep_bad_seg.decision == ObservationActionDecision.FLAG_POOR_SEGMENTATION
    assert rep_bad_seg.flag_poor_segmentation is True

    # Run full CatalogIntelligenceService on persisted Phase 2 VideoJob 1 & VideoJob 2
    db = SessionLocal()
    try:
        jobs = list(
            db.scalars(select(VideoJob).where(VideoJob.detections_count > 0)).all()
        )
        assert len(jobs) >= 1, "Expected persisted VideoJob records from Phase 2"

        for job in jobs:
            summary = catalog_intelligence_service.build_products_for_video_job(
                db=db, video_job_id=job.id
            )
            assert summary.tracks_evaluated >= 1
            assert summary.products_created >= 1
            assert summary.attributes_persisted >= summary.products_created * 8

        # Verify persisted Product, ProductAttributeRecord, and DuplicateCandidate rows
        products = list(db.scalars(select(Product)).all())
        assert len(products) >= 5

        attrs = list(db.scalars(select(ProductAttributeRecord)).all())
        assert len(attrs) >= 40

        # Verify every product has persisted visual embeddings, color histograms, quality summary, and review reasons
        for p in products:
            if p.primary_video_job_id is not None and p.source_track_ids_json:
                assert p.visual_embedding_json is not None and len(p.visual_embedding_json) == 512
                assert p.color_histogram_json is not None and len(p.color_histogram_json) == 144
                assert isinstance(p.quality_summary_json, dict)
                assert p.review_status in (ReviewStatus.NEEDS_REVIEW, ReviewStatus.PENDING_REVIEW, ReviewStatus.APPROVED)
                if p.review_status == ReviewStatus.NEEDS_REVIEW:
                    assert p.review_reason is not None and len(p.review_reason) > 0
    finally:
        db.close()
