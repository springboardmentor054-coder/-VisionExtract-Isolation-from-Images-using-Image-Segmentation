"""
Stage 6 & Stage 7 Comprehensive Evaluation Harness (`backend/scripts/evaluate_v2_comprehensive.py`).

Evaluates original baseline models vs VisionExtract v2 progressive checkpoints
(Milestones A=1,000, B=2,000, C=3,000) across:
1. Held-out `retail_segmentation_v2` test split (300 images, 16 consumer-product classes)
2. Held-out `retail_detection_v2` test split (300 images: 100 COCO + 100 RPC + 100 SKU-110K)
   with domain breakdown + class-agnostic/class-aware matching.
3. Legacy Stage 2 test subsets (`coco_retail_subset`, `rpc`, `sku110k`) for apples-to-apples comparison.
4. End-to-end real video pipeline execution (isolated evaluation DB & assets directory; NEVER
   modifies Job #69 in `storage/visionextract.db`) measuring all 10 catalog quality &
   runtime metrics across Job #69 source video, `VisionExtract_LinkedIn_Demo.mp4`, and
   LaSOT (`bottle-2.mp4`, `cup-2.mp4`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from backend.app.database import Base  # noqa: E402
from backend.app.models.entities import (  # noqa: E402
    AgentExecutionLog,
    AssetType,
    DuplicateCandidate,
    JobStatus,
    Product,
    ProductAsset,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.catalog_eligibility import CatalogMode, classify_coco_eligibility  # noqa: E402
from backend.app.services.dataset_loaders import (  # noqa: E402
    COCORetailSegLoader,
    RPCDatasetLoader,
    SKU110KDatasetLoader,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.job_worker import PersistentVideoWorker  # noqa: E402
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService  # noqa: E402
from backend.app.services.yolo_service import YOLOSegmentationService  # noqa: E402
from backend.scripts.evaluate_stage2_baseline import (  # noqa: E402
    evaluate_bbox_benchmark,
    evaluate_coco_retail_seg_benchmark,
    match_predictions_agnostic,
)

SEG_V2_ROOT = PROJECT_ROOT / "data" / "training" / "retail_segmentation_v2"
DET_V2_ROOT = PROJECT_ROOT / "data" / "training" / "retail_detection_v2"
SEG_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2"
DET_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2"
OUT_REPORT_PATH = PROJECT_ROOT / "outputs" / "verification" / "stage6_v2_evaluation_report.json"

TARGET_PRODUCT_CLASSES = {
    "bottle", "cup", "wine glass", "bowl", "vase", "book", "clock",
    "handbag", "backpack", "suitcase", "cell phone", "keyboard",
    "mouse", "remote", "scissors", "toothbrush", "packaged_retail_product",
}


def load_yolo_seg_polygons_as_masks(label_path: Path, h: int, w: int) -> Tuple[List[Tuple[float, float, float, float]], List[np.ndarray], List[int]]:
    boxes: List[Tuple[float, float, float, float]] = []
    masks: List[np.ndarray] = []
    cls_ids: List[int] = []
    if not label_path.exists():
        return boxes, masks, cls_ids
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cid = int(parts[0])
        coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1)
        pts_int = np.round(pts).astype(np.int32)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [pts_int], 1)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        boxes.append((x1, y1, x2, y2))
        masks.append(m)
        cls_ids.append(cid)
    return boxes, masks, cls_ids


def load_yolo_det_boxes(label_path: Path, h: int, w: int) -> Tuple[List[Tuple[float, float, float, float]], List[int]]:
    boxes: List[Tuple[float, float, float, float]] = []
    cls_ids: List[int] = []
    if not label_path.exists():
        return boxes, cls_ids
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        x1 = (cx - 0.5 * bw) * w
        y1 = (cy - 0.5 * bh) * h
        x2 = (cx + 0.5 * bw) * w
        y2 = (cy + 0.5 * bh) * h
        boxes.append((x1, y1, x2, y2))
        cls_ids.append(cid)
    return boxes, cls_ids


def evaluate_seg_v2_test(weights_path: Path, label: str, detector_mode: str = "coco_seg", filter_coco_to_16: bool = False) -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    svc = YOLOSegmentationService(weights_path=weights_path, detector_mode=detector_mode)
    test_imgs = sorted((SEG_V2_ROOT / "images" / "test").glob("*.jpg"))

    total_gt = 0
    total_pred = 0
    total_tp = 0
    class_tp = 0
    mask_ious: List[float] = []
    valid_cutouts = 0
    latencies: List[float] = []

    cls_gt_cnt: Counter[str] = Counter()
    cls_tp_cnt: Counter[str] = Counter()
    seg_names = {
        0: "bottle", 1: "cup", 2: "wine glass", 3: "bowl", 4: "vase",
        5: "book", 6: "clock", 7: "handbag", 8: "backpack", 9: "suitcase",
        10: "cell phone", 11: "keyboard", 12: "mouse", 13: "remote",
        14: "scissors", 15: "toothbrush",
    }

    for img_path in test_imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = SEG_V2_ROOT / "labels" / "test" / f"{img_path.stem}.txt"
        gt_boxes, gt_masks, gt_cids = load_yolo_seg_polygons_as_masks(lbl_path, h, w)
        if not gt_boxes:
            continue

        for cid in gt_cids:
            cls_gt_cnt[seg_names[cid]] += 1

        t0 = time.perf_counter()
        res = svc.predict(img, conf_threshold=0.25, iou_threshold=0.45, only_product_candidates=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        dets = res.detections
        if filter_coco_to_16:
            dets = [d for d in dets if d.class_name in TARGET_PRODUCT_CLASSES]

        p_boxes = [d.bbox_xyxy for d in dets]
        p_confs = [d.confidence for d in dets]
        m = match_predictions_agnostic(p_boxes, p_confs, gt_boxes, iou_thresh=0.50)

        total_gt += m["gt_count"]
        total_pred += m["pred_count"]
        total_tp += m["tp"]

        for pi, gi in m["pred_to_gt"].items():
            det = dets[pi]
            gt_name = seg_names[gt_cids[gi]]
            if det.class_name == gt_name:
                class_tp += 1
                cls_tp_cnt[gt_name] += 1
            m_iou = HybridSegmentationService.compute_binary_iou(
                det.instance_mask.astype(np.float32), gt_masks[gi].astype(np.float32)
            )
            mask_ious.append(m_iou)
            val = HybridSegmentationService.evaluate_mask_validity(det.instance_mask)
            if val.is_valid and val.coverage_ratio >= 0.02 and val.border_leakage_ratio <= 0.78:
                valid_cutouts += 1

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del svc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_label": label,
        "weights_path": str(weights_path),
        "images": len(test_imgs),
        "gt_instances": total_gt,
        "pred_instances": total_pred,
        "tp@0.5": total_tp,
        "fp@0.5": total_pred - total_tp,
        "fn@0.5": total_gt - total_tp,
        "agnostic_precision@0.5": round(total_tp / max(1, total_pred), 4),
        "agnostic_recall@0.5": round(total_tp / max(1, total_gt), 4),
        "class_aware_recall@0.5": round(class_tp / max(1, total_gt), 4),
        "mean_matched_mask_iou": round(float(np.mean(mask_ious)), 4) if mask_ious else 0.0,
        "valid_cutout_rate": round(valid_cutouts / max(1, total_tp), 4),
        "key_class_recall@0.5": {
            c: round(cls_tp_cnt[c] / max(1, cls_gt_cnt[c]), 4)
            for c in ("bottle", "cup", "vase", "book", "cell phone", "keyboard", "mouse")
        },
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "peak_vram_mb": peak_vram,
    }


def evaluate_det_v2_test(weights_path: Path, label: str, detector_mode: str = "coco_seg", filter_coco_to_products: bool = False) -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    svc = YOLOSegmentationService(weights_path=weights_path, detector_mode=detector_mode)
    test_imgs = sorted((DET_V2_ROOT / "images" / "test").glob("*.jpg"))
    det_names = {
        0: "bottle", 1: "cup", 2: "wine glass", 3: "bowl", 4: "vase",
        5: "book", 6: "clock", 7: "handbag", 8: "backpack", 9: "suitcase",
        10: "cell phone", 11: "keyboard", 12: "mouse", 13: "remote",
        14: "scissors", 15: "toothbrush", 16: "packaged_retail_product",
    }

    domain_stats: Dict[str, Dict[str, Any]] = {
        domain: {"images": 0, "gt": 0, "pred": 0, "tp": 0, "ious": [], "latencies": []}
        for domain in ("coco", "rpc", "sku")
    }

    for img_path in test_imgs:
        name = img_path.name
        if name.startswith("coco_"):
            domain = "coco"
        elif name.startswith("rpc_"):
            domain = "rpc"
        else:
            domain = "sku"

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = DET_V2_ROOT / "labels" / "test" / f"{img_path.stem}.txt"
        gt_boxes, gt_cids = load_yolo_det_boxes(lbl_path, h, w)
        if not gt_boxes:
            continue

        t0 = time.perf_counter()
        res = svc.predict(img, conf_threshold=0.25, iou_threshold=0.45, only_product_candidates=False)
        ms = (time.perf_counter() - t0) * 1000.0

        dets = res.detections
        if filter_coco_to_products:
            dets = [d for d in dets if d.class_name in TARGET_PRODUCT_CLASSES]

        p_boxes = [d.bbox_xyxy for d in dets]
        p_confs = [d.confidence for d in dets]
        m = match_predictions_agnostic(p_boxes, p_confs, gt_boxes, iou_thresh=0.50)

        st = domain_stats[domain]
        st["images"] += 1
        st["gt"] += m["gt_count"]
        st["pred"] += m["pred_count"]
        st["tp"] += m["tp"]
        st["latencies"].append(ms)
        if m["tp"] > 0:
            st["ious"].append(m["mean_matched_box_iou"])

    all_gt = sum(v["gt"] for v in domain_stats.values())
    all_pred = sum(v["pred"] for v in domain_stats.values())
    all_tp = sum(v["tp"] for v in domain_stats.values())
    all_lats = [x for v in domain_stats.values() for x in v["latencies"]]
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    domain_summary = {}
    for dom, st in domain_stats.items():
        domain_summary[dom] = {
            "images": st["images"],
            "gt": st["gt"],
            "pred": st["pred"],
            "tp": st["tp"],
            "fp": st["pred"] - st["tp"],
            "fn": st["gt"] - st["tp"],
            "precision@0.5": round(st["tp"] / max(1, st["pred"]), 4),
            "recall@0.5": round(st["tp"] / max(1, st["gt"]), 4),
            "mean_latency_ms": round(float(np.mean(st["latencies"])), 2) if st["latencies"] else 0.0,
        }

    del svc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_label": label,
        "weights_path": str(weights_path),
        "images": len(test_imgs),
        "overall_precision@0.5": round(all_tp / max(1, all_pred), 4),
        "overall_recall@0.5": round(all_tp / max(1, all_gt), 4),
        "overall_fp": all_pred - all_tp,
        "overall_fn": all_gt - all_tp,
        "mean_latency_ms": round(float(np.mean(all_lats)), 2) if all_lats else 0.0,
        "peak_vram_mb": peak_vram,
        "domains": domain_summary,
    }


def evaluate_video_e2e_config(
    label: str,
    weights_path: Path,
    detector_mode: str,
    video_specs: List[Tuple[str, Path]],
    eval_root: Path,
) -> Dict[str, Any]:
    """Run full VisionExtract pipeline + Agent on an isolated SQLite DB & asset directory."""
    db_path = eval_root / f"eval_{label}.db"
    if db_path.exists():
        db_path.unlink()
    assets_dir = eval_root / f"assets_{label}"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    from backend.app.config import settings
    orig_storage_dir = settings.storage_dir
    for sub in ("frames", "crops", "cutouts_rgba", "masks", "verifications"):
        (assets_dir / sub).mkdir(parents=True, exist_ok=True)
    settings.storage_dir = assets_dir

    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocalEval = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    yolo_svc = YOLOSegmentationService(weights_path=weights_path, detector_mode=detector_mode)

    def pipeline_factory() -> VideoExtractionPipelineService:
        return VideoExtractionPipelineService(yolo_service=yolo_svc)

    worker = PersistentVideoWorker(session_factory=SessionLocalEval, pipeline_factory=pipeline_factory)
    video_results: Dict[str, Any] = {}

    try:
      for vid_key, vid_path in video_specs:
        if not vid_path.exists():
            continue
        db = SessionLocalEval()
        try:
            job = VideoJob(
                filename=f"eval_{vid_path.name}",
                original_filename=vid_path.name,
                file_path=str(vid_path.resolve()),
                file_size_bytes=vid_path.stat().st_size,
                status=JobStatus.PENDING,
                current_stage="UPLOADED_QUEUED",
                processing_params_json={
                    "target_fps": 2.0,
                    "max_sampled_frames": 12,
                    "conf_threshold": 0.25,
                    "only_product_candidates": False,
                    "catalog_mode": CatalogMode.PACKAGED_PRODUCTS.value,
                    "top_k_per_track": 2,
                },
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            job_id = int(job.id)
        finally:
            db.close()

        assert worker.claim_job(SessionLocalEval(), job_id, lock_owner="eval-harness")
        worker.execute_claimed_job(job_id)

        db = SessionLocalEval()
        try:
            job = db.get(VideoJob, job_id)
            obs = list(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == job_id)).all())
            products = list(
                db.scalars(
                    select(Product).where(Product.primary_video_job_id == job_id, Product.is_archived.is_(False))
                ).all()
            )
            prod_ids = [p.id for p in products]
            dups = list(db.scalars(select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == job_id)).all())
            logs = list(db.scalars(select(AgentExecutionLog).where(AgentExecutionLog.video_job_id == job_id)).all())

            assets: List[ProductAsset] = []
            if prod_ids:
                assets = list(db.scalars(select(ProductAsset).where(ProductAsset.product_id.in_(prod_ids))).all())

            cutout_assets = [a for a in assets if a.asset_type == AssetType.RGBA_CUTOUT]
            valid_cutout_files = 0
            poor_cutout_files = 0
            for a in cutout_assets:
                p = Path(a.file_path)
                if not p.exists():
                    poor_cutout_files += 1
                    continue
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim < 3 or im.shape[2] < 4:
                    poor_cutout_files += 1
                    continue
                alpha_ratio = float(np.mean(im[:, :, 3] > 127))
                if alpha_ratio >= 0.005:
                    valid_cutout_files += 1
                else:
                    poor_cutout_files += 1

            status_counts = Counter(p.review_status.value for p in products)
            cls_counts = Counter(o.coco_class_name for o in obs)
            elig_obs = sum(
                1 for o in obs
                if classify_coco_eligibility(o.coco_class_name, CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate
            )
            ctx_obs = len(obs) - elig_obs

            retry_logs = [lg for lg in logs if "RETRY" in lg.selected_action.upper() or "ALTERNATIVE" in lg.selected_action.upper()]
            ocr_nonempty = [
                {
                    "id": p.id,
                    "title": p.canonical_name,
                    "category": p.category,
                    "brand": p.brand,
                    "ocr_text": p.detected_text_summary,
                    "status": p.review_status.value,
                    "seg_quality_score": p.segmentation_quality_score,
                }
                for p in products
            ]
            sampled_frames = len({o.frame_index for o in obs})
            tracks = len({o.track_id for o in obs if o.track_id is not None})

            video_results[vid_key] = {
                "video_name": vid_path.name,
                "processing_time_sec": job.processing_time_sec,
                "sampled_frames_with_obs": sampled_frames,
                "raw_detections": len(obs),
                "eligible_catalog_obs": elig_obs,
                "context_obs": ctx_obs,
                "unique_tracks": tracks,
                "class_breakdown": dict(cls_counts),
                "catalog_products_created": len(products),
                "product_status_breakdown": dict(status_counts),
                "duplicate_candidates_detected": len(dups),
                "cutout_rgba_records": len(cutout_assets),
                "valid_cutouts_on_disk": valid_cutout_files,
                "poor_or_missing_cutouts": poor_cutout_files,
                "agent_decision_steps": len(logs),
                "agent_retry_or_alt_steps": len(retry_logs),
                "ocr_nonempty_count": sum(1 for p in products if (p.detected_text_summary or "").strip()),
                "products_detail": ocr_nonempty,
            }
        finally:
            db.close()
    finally:
        settings.storage_dir = orig_storage_dir
        engine.dispose()
        del yolo_svc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"model_label": label, "detector_mode": detector_mode, "weights_path": str(weights_path), "videos": video_results}


def discover_job69_video() -> Optional[Path]:
    vid_dir = PROJECT_ROOT / "storage" / "videos"
    for p in vid_dir.glob("*WhatsApp*"):
        return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    OUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "segmentation_v2_test": [],
        "detection_v2_test": [],
        "legacy_benchmarks": {},
        "end_to_end_videos": [],
    }

    # 1. Held-out `retail_segmentation_v2/test` (300 images)
    seg_candidates = [
        ("baseline_coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt", "coco_seg", True),
        ("baseline_retail_seg_360", PROJECT_ROOT / "checkpoints" / "coco_retail_yolov8n_seg_best.pt", "retail_seg", False),
        ("seg_v2_mA_1000", SEG_CKPT_DIR / "mA_1000.pt", "retail_seg", False),
        ("seg_v2_mB_2000", SEG_CKPT_DIR / "mB_2000.pt", "retail_seg", False),
        ("seg_v2_mC_3000", SEG_CKPT_DIR / "mC_3000.pt", "retail_seg", False),
    ]
    for label, w_path, mode, filt in seg_candidates:
        if w_path.exists():
            print(f"[EVAL SEG_V2] {label} ...")
            report["segmentation_v2_test"].append(evaluate_seg_v2_test(w_path, label, mode, filt))

    # 2. Held-out `retail_detection_v2/test` (300 images = 100 COCO + 100 RPC + 100 SKU)
    det_candidates = [
        ("baseline_coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt", "coco_seg", True),
        ("baseline_retail_detector", PROJECT_ROOT / "checkpoints" / "sku110k_yolov8n_best.pt", "retail_detector", False),
        ("baseline_retail_seg_360", PROJECT_ROOT / "checkpoints" / "coco_retail_yolov8n_seg_best.pt", "retail_seg", False),
        ("det_v2_mA_1000", DET_CKPT_DIR / "mA_1000.pt", "retail_detector", False),
        ("det_v2_mB_2000", DET_CKPT_DIR / "mB_2000.pt", "retail_detector", False),
        ("det_v2_mC_3000", DET_CKPT_DIR / "mC_3000.pt", "retail_detector", False),
        ("seg_v2_mC_3000", SEG_CKPT_DIR / "mC_3000.pt", "retail_seg", False),
    ]
    for label, w_path, mode, filt in det_candidates:
        if w_path.exists():
            print(f"[EVAL DET_V2] {label} ...")
            report["detection_v2_test"].append(evaluate_det_v2_test(w_path, label, mode, filt))

    # 3. Legacy Stage 2 test subsets for direct continuity comparison
    coco_loader = COCORetailSegLoader()
    rpc_loader = RPCDatasetLoader()
    sku_loader = SKU110KDatasetLoader()
    coco_test = coco_loader.load_split("test")
    rpc_test = rpc_loader.load_split("test")
    sku_test = sku_loader.load_split("test")

    legacy_rows: List[Dict[str, Any]] = []
    for label, w_path, mode in [
        ("baseline_coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt", "coco_seg"),
        ("seg_v2_mC_3000", SEG_CKPT_DIR / "mC_3000.pt", "retail_seg"),
        ("det_v2_mC_3000", DET_CKPT_DIR / "mC_3000.pt", "retail_detector"),
    ]:
        if not w_path.exists():
            continue
        print(f"[EVAL LEGACY] {label} ...")
        svc = YOLOSegmentationService(weights_path=w_path, detector_mode=mode)
        legacy_rows.append(
            {
                "model_label": label,
                "coco_retail_seg_test": evaluate_coco_retail_seg_benchmark(svc, coco_test),
                "rpc_test": evaluate_bbox_benchmark(svc, rpc_test, "rpc_test"),
                "sku110k_test": evaluate_bbox_benchmark(svc, sku_test, "sku110k_test"),
            }
        )
        del svc
        gc.collect()
    report["legacy_benchmarks"] = legacy_rows

    # 4. End-to-End Real Video Evaluation (isolated eval DBs)
    if not args.skip_e2e:
        video_specs: List[Tuple[str, Path]] = []
        j69_vid = discover_job69_video()
        if j69_vid is not None:
            video_specs.append(("job69_whatsapp", j69_vid))
        demo_vid = PROJECT_ROOT / "outputs" / "VisionExtract_LinkedIn_Demo.mp4"
        if demo_vid.exists():
            video_specs.append(("linkedin_demo", demo_vid))
        lasot_b = PROJECT_ROOT / "data" / "external" / "lasot" / "videos" / "bottle-2.mp4"
        if lasot_b.exists():
            video_specs.append(("lasot_bottle_2", lasot_b))
        lasot_c = PROJECT_ROOT / "data" / "external" / "lasot" / "videos" / "cup-2.mp4"
        if lasot_c.exists():
            video_specs.append(("lasot_cup_2", lasot_c))

        eval_root = PROJECT_ROOT / "outputs" / "verification" / "v2_e2e_eval"
        eval_root.mkdir(parents=True, exist_ok=True)

        e2e_configs = [
            ("baseline_coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt", "coco_seg"),
            ("baseline_retail_seg_360", PROJECT_ROOT / "checkpoints" / "coco_retail_yolov8n_seg_best.pt", "retail_seg"),
        ]
        # Add trained best candidates
        for m_name in ("mA_1000", "mB_2000", "mC_3000"):
            p_seg = SEG_CKPT_DIR / f"{m_name}.pt"
            if p_seg.exists() and m_name == "mC_3000":
                e2e_configs.append((f"seg_v2_{m_name}", p_seg, "retail_seg"))
        p_det = DET_CKPT_DIR / "mC_3000.pt"
        if p_det.exists():
            e2e_configs.append(("det_v2_mC_3000_hybrid", p_det, "hybrid_detector_segmenter"))

        for label, w_path, mode in e2e_configs:
            if w_path.exists():
                print(f"[EVAL E2E VIDEO] {label} ...")
                report["end_to_end_videos"].append(
                    evaluate_video_e2e_config(label, w_path, mode, video_specs, eval_root)
                )

    OUT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved comprehensive Stage 6 report -> {OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
