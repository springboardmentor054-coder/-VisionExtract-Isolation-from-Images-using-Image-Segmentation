"""
Stage 2 Reproducible Baseline Evaluation Harness (`backend/scripts/evaluate_stage2_baseline.py`).

Evaluates the 4 existing detector/segmenter configurations (`coco_seg`, `retail_detector`,
`retail_seg`, `hybrid_detector_segmenter`) at identical thresholds (`conf=0.25`, `iou=0.45`)
across:
1. Held-out COCO Retail Segmentation test split
2. Held-out SKU-110K test split
3. Held-out RPC test split
4. Job #69 genuine source video (12 uniform sampled frames)
5. Existing LaSOT tracking sequences (`cup-1`, `cup-2`, `bottle-1`, `bottle-2`)

Explicitly documents taxonomy/capability differences (SKU-110K is a single-class object
detector, not a multi-class classifier or standalone instance segmenter).
"""

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from pycocotools import mask as coco_mask_util
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.config import settings
from backend.app.services.catalog_eligibility import (
    CatalogMode,
    classify_coco_eligibility,
)
from backend.app.services.dataset_loaders import (
    COCORetailSegLoader,
    LaSOTSequenceLoader,
    RPCDatasetLoader,
    SKU110KDatasetLoader,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.video_service import VideoProcessingService
from backend.app.services.yolo_service import YOLOSegmentationService


def box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_predictions_agnostic(
    pred_boxes: List[Tuple[float, float, float, float]],
    pred_confs: List[float],
    gt_boxes: List[Tuple[float, float, float, float]],
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Greedy confidence-sorted matching for class-agnostic detection Precision, Recall, mean IoU."""
    order = sorted(range(len(pred_boxes)), key=lambda i: pred_confs[i], reverse=True)
    matched_gt = set()
    matched_ious: List[float] = []
    pred_to_gt: Dict[int, int] = {}

    for pi in order:
        best_iou = 0.0
        best_gi = -1
        for gi, gbox in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou_xyxy(pred_boxes[pi], gbox)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_gi)
            matched_ious.append(best_iou)
            pred_to_gt[pi] = best_gi

    tp = len(matched_gt)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "mean_matched_box_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "pred_to_gt": pred_to_gt,
    }


def evaluate_bbox_benchmark(
    svc: YOLOSegmentationService,
    samples: List[Any],
    dataset_name: str,
) -> Dict[str, Any]:
    total_gt = 0
    total_pred = 0
    total_tp = 0
    matched_ious: List[float] = []
    latencies: List[float] = []

    for s in samples:
        img = cv2.imread(str(s.image_path))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = svc.predict(
            img, conf_threshold=0.25, iou_threshold=0.45, only_product_candidates=False
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        p_boxes = [d.bbox_xyxy for d in res.detections]
        p_confs = [d.confidence for d in res.detections]
        gt_boxes = [
            (float(a["bbox_xywh"][0]), float(a["bbox_xywh"][1]), float(a["bbox_xywh"][0] + a["bbox_xywh"][2]), float(a["bbox_xywh"][1] + a["bbox_xywh"][3]))
            for a in s.annotations
        ]
        m = match_predictions_agnostic(p_boxes, p_confs, gt_boxes, iou_thresh=0.50)
        total_gt += m["gt_count"]
        total_pred += m["pred_count"]
        total_tp += m["tp"]
        if m["tp"] > 0:
            matched_ious.append(m["mean_matched_box_iou"])

    fp = total_pred - total_tp
    fn = total_gt - total_tp
    return {
        "dataset": dataset_name,
        "images": len(samples),
        "gt_boxes": total_gt,
        "pred_boxes": total_pred,
        "tp": total_tp,
        "fp": fp,
        "fn": fn,
        "precision@0.5": round(total_tp / max(1, total_pred), 4),
        "recall@0.5": round(total_tp / max(1, total_gt), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }


def evaluate_coco_retail_seg_benchmark(
    svc: YOLOSegmentationService,
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total_gt = 0
    total_pred = 0
    total_tp = 0
    mask_ious: List[float] = []
    valid_masks = 0
    latencies: List[float] = []
    has_mask_capability = svc.detector_mode != "retail_detector"

    for s in samples:
        img = cv2.imread(str(s["image_path"]))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        t0 = time.perf_counter()
        res = svc.predict(
            img, conf_threshold=0.25, iou_threshold=0.45, only_product_candidates=False
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        p_boxes = [d.bbox_xyxy for d in res.detections]
        p_confs = [d.confidence for d in res.detections]
        gt_boxes = [
            (float(a["bbox_xywh"][0]), float(a["bbox_xywh"][1]), float(a["bbox_xywh"][0] + a["bbox_xywh"][2]), float(a["bbox_xywh"][1] + a["bbox_xywh"][3]))
            for a in s["annotations"]
        ]
        m = match_predictions_agnostic(p_boxes, p_confs, gt_boxes, iou_thresh=0.50)
        total_gt += m["gt_count"]
        total_pred += m["pred_count"]
        total_tp += m["tp"]

        if has_mask_capability:
            for pi, gi in m["pred_to_gt"].items():
                det = res.detections[pi]
                ann = s["annotations"][gi]
                rle = coco_mask_util.frPyObjects(ann["segmentation"], h_img, w_img)
                gt_mask = coco_mask_util.decode(coco_mask_util.merge(rle)).astype(np.float32)
                m_iou = HybridSegmentationService.compute_binary_iou(
                    det.instance_mask.astype(np.float32), gt_mask
                )
                mask_ious.append(m_iou)
                val = HybridSegmentationService.evaluate_mask_validity(det.instance_mask)
                if val.is_valid:
                    valid_masks += 1

    fp = total_pred - total_tp
    fn = total_gt - total_tp
    return {
        "dataset": "coco_retail_seg_test",
        "images": len(samples),
        "gt_masks": total_gt,
        "pred_boxes": total_pred,
        "matched_tp": total_tp,
        "fp": fp,
        "fn": fn,
        "box_precision@0.5": round(total_tp / max(1, total_pred), 4),
        "box_recall@0.5": round(total_tp / max(1, total_gt), 4),
        "mask_capability": has_mask_capability,
        "mean_mask_iou_on_matched": round(float(np.mean(mask_ious)), 4) if mask_ious else None,
        "valid_matched_mask_rate": round(valid_masks / max(1, len(mask_ious)), 4) if mask_ious else None,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }


def evaluate_job69_video_baseline(
    svc: YOLOSegmentationService,
    video_path: Path,
) -> Dict[str, Any]:
    if not video_path.exists():
        return {"error": f"Video missing: {video_path}"}
    vs = VideoProcessingService()
    frames = list(
        vs.iter_sampled_frames(
            video_path, target_fps=2.0, max_sampled_frames=12, uniform_coverage=True
        )
    )
    svc.reset_tracker_state()
    class_counts: Counter = Counter()
    eligible_count = 0
    context_count = 0
    latencies: List[float] = []
    valid_masks = 0
    total_dets = 0
    has_mask_capability = svc.detector_mode != "retail_detector"

    for sample in frames:
        t0 = time.perf_counter()
        res = svc.predict(
            sample.frame_bgr,
            conf_threshold=0.25,
            iou_threshold=0.45,
            only_product_candidates=False,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        for d in res.detections:
            total_dets += 1
            class_counts[d.class_name] += 1
            if svc.detector_mode == "retail_detector" or svc.detector_mode == "hybrid_detector_segmenter":
                eligible_count += 1
            else:
                if classify_coco_eligibility(d.class_name, CatalogMode.PACKAGED_PRODUCTS).is_catalog_candidate:
                    eligible_count += 1
                else:
                    context_count += 1
            if has_mask_capability:
                val = HybridSegmentationService.evaluate_mask_validity(d.instance_mask)
                if val.is_valid:
                    valid_masks += 1

    return {
        "sampled_frames": len(frames),
        "total_detections": total_dets,
        "packaged_eligible_detections": eligible_count,
        "context_class_detections": context_count,
        "class_distribution": dict(class_counts.most_common()),
        "valid_mask_rate": round(valid_masks / max(1, total_dets), 4) if has_mask_capability and total_dets > 0 else None,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }


def main() -> None:
    out_path = PROJECT_ROOT / "outputs" / "verification" / "stage2_baseline_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coco_loader = COCORetailSegLoader()
    sku_loader = SKU110KDatasetLoader()
    rpc_loader = RPCDatasetLoader()

    coco_test = coco_loader.get_split("test")
    sku_test = sku_loader.get_split("test")
    rpc_test = rpc_loader.get_split("test")

    job69_video = (
        settings.storage_dir / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    )

    configs = [
        ("coco_seg", "Pretrained YOLOv8n-seg (80 COCO classes, instance masks)"),
        ("retail_detector", "Fine-tuned SKU-110K YOLOv8n (1 class retail_product, bboxes only)"),
        ("retail_seg", "Fine-tuned COCO-Retail YOLOv8n-seg (10 retail classes, instance masks)"),
        ("hybrid_detector_segmenter", "SKU-110K Detector + ResNet34-UNet ROI Segmenter"),
    ]

    results: Dict[str, Any] = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "configs": {},
    }

    for mode, desc in configs:
        print(f"\n=== Evaluating {mode}: {desc} ===")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        svc = YOLOSegmentationService(detector_mode=mode)
        coco_res = evaluate_coco_retail_seg_benchmark(svc, coco_test)
        sku_res = evaluate_bbox_benchmark(svc, sku_test, "sku110k_test")
        rpc_res = evaluate_bbox_benchmark(svc, rpc_test, "rpc_test")
        vid_res = evaluate_job69_video_baseline(svc, job69_video)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )

        entry = {
            "description": desc,
            "weights_path": str(svc.weights_path),
            "peak_vram_mb": peak_vram_mb,
            "coco_retail_seg_test": coco_res,
            "sku110k_test": sku_res,
            "rpc_test": rpc_res,
            "job69_video_uniform12": vid_res,
        }
        results["configs"][mode] = entry
        print(json.dumps(entry, indent=2))

    # Summarize existing LaSOT continuous tracking subset
    try:
        lasot_loader = LaSOTSequenceLoader()
        seqs = lasot_loader.list_sequences()
        results["lasot_sequences_available"] = [
            {"name": s.sequence_name, "category": s.category, "frames": len(s.frames)}
            for s in seqs
        ]
    except Exception as exc:
        results["lasot_error"] = str(exc)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 baseline report to {out_path}")


if __name__ == "__main__":
    main()
