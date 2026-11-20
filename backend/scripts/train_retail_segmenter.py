"""
Fine-tune YOLOv8n-seg on the expanded COCO Retail 10-Class Instance Segmentation dataset
and compare against baseline pretrained yolov8n-seg.pt on the exact held-out test masks.

Run:
  .\venv\Scripts\python.exe -u backend\scripts\train_retail_segmenter.py
"""

import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np
from pycocotools import mask as coco_mask_util
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics import YOLO
from backend.app.services.dataset_loaders import COCORetailSegLoader
from backend.app.services.external_datasets import EXTERNAL_DATA_ROOT
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService


def evaluate_mask_iou_on_split(
    model: YOLO, samples: List[Dict[str, Any]], device: str = "cuda"
) -> Dict[str, Any]:
    matched_mask_ious: List[float] = []
    all_gt_masks = 0
    latencies_ms: List[float] = []

    for s in samples:
        img = cv2.imread(str(s["image_path"]))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        t0 = time.perf_counter()
        res = model.predict(source=img, conf=0.25, iou=0.45, device=device, retina_masks=True, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_boxes = res.boxes.xyxy.detach().cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        pred_masks = (
            res.masks.data.detach().cpu().numpy()
            if res.masks is not None and res.masks.data is not None
            else None
        )

        for ann in s["annotations"]:
            all_gt_masks += 1
            rle = coco_mask_util.frPyObjects(ann["segmentation"], h_img, w_img)
            gt_mask = coco_mask_util.decode(coco_mask_util.merge(rle)).astype(np.float32)
            gx, gy, gbw, gbh = ann["bbox_xywh"]
            gt_xyxy = (gx, gy, gx + gbw, gy + gbh)

            best_iou = 0.0
            best_idx = -1
            for pi in range(len(pred_boxes)):
                px1, py1, px2, py2 = pred_boxes[pi]
                ix1, iy1 = max(gt_xyxy[0], px1), max(gt_xyxy[1], py1)
                ix2, iy2 = min(gt_xyxy[2], px2), min(gt_xyxy[3], py2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = max(1e-6, (gt_xyxy[2] - gt_xyxy[0]) * (gt_xyxy[3] - gt_xyxy[1]) + (px2 - px1) * (py2 - py1) - inter)
                bi = inter / union
                if bi > best_iou:
                    best_iou = bi
                    best_idx = pi

            if best_idx >= 0 and best_iou >= 0.30 and pred_masks is not None:
                pm = pred_masks[best_idx]
                if pm.shape[:2] != (h_img, w_img):
                    pm = cv2.resize(pm.astype(np.float32), (w_img, h_img), interpolation=cv2.INTER_LINEAR)
                m_iou = HybridSegmentationService.compute_binary_iou(pm, gt_mask)
                matched_mask_ious.append(m_iou)

    return {
        "total_gt_masks": all_gt_masks,
        "matched_masks": len(matched_mask_ious),
        "recall_matched": round(len(matched_mask_ious) / max(1, all_gt_masks), 4),
        "mean_mask_iou_on_matched": round(float(np.mean(matched_mask_ious)), 4)
        if matched_mask_ious
        else 0.0,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
    }


def main() -> None:
    seg_yaml = EXTERNAL_DATA_ROOT / "mvtec_d2s" / "coco_retail_subset" / "yolo_retail_seg.yaml"
    base_weights = PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"
    out_best_ckpt = PROJECT_ROOT / "checkpoints" / "coco_retail_yolov8n_seg_best.pt"
    runs_dir = PROJECT_ROOT / "runs" / "coco_retail_seg"
    runs_dir.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    eval_device = "cuda" if torch.cuda.is_available() else "cpu"

    loader = COCORetailSegLoader()
    test_samples = loader.get_split("test")
    val_samples = loader.get_split("val")

    print("Evaluating baseline yolov8n-seg.pt on held-out COCO Retail Seg val/test...")
    base_model = YOLO(str(base_weights))
    base_val_iou = evaluate_mask_iou_on_split(base_model, val_samples, device=eval_device)
    base_test_iou = evaluate_mask_iou_on_split(base_model, test_samples, device=eval_device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_config = {
        "data": str(seg_yaml),
        "epochs": 15,
        "patience": 5,
        "imgsz": 640,
        "batch": 8,
        "device": device,
        "amp": True,
        "workers": 0,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "seed": 42,
        "project": str(runs_dir),
        "name": "yolov8n_retail_seg",
        "exist_ok": True,
    }

    print("Fine-tuning YOLOv8n-seg on 400 COCO Retail Seg training images...")
    t0 = time.perf_counter()
    train_model = YOLO(str(base_weights))
    train_model.train(**train_config)
    train_duration_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    best_run_weights = runs_dir / "yolov8n_retail_seg" / "weights" / "best.pt"
    assert best_run_weights.exists()
    shutil.copy2(best_run_weights, out_best_ckpt)

    ft_model = YOLO(str(out_best_ckpt))
    ultra_test = ft_model.val(
        data=str(seg_yaml), split="test", imgsz=640, batch=4, device=device, workers=0, verbose=False
    )
    ft_val_iou = evaluate_mask_iou_on_split(ft_model, val_samples, device=eval_device)
    ft_test_iou = evaluate_mask_iou_on_split(ft_model, test_samples, device=eval_device)

    report = {
        "training_config": train_config,
        "training_duration_sec": train_duration_sec,
        "peak_vram_allocated_mb": peak_vram_mb,
        "baseline_checkpoint": str(base_weights),
        "finetuned_checkpoint": str(out_best_ckpt),
        "finetuned_size_mb": round(out_best_ckpt.stat().st_size / (1024 * 1024), 2),
        "ultralytics_test_metrics": {
            "box_map50": round(float(ultra_test.box.map50), 4),
            "box_map50_95": round(float(ultra_test.box.map), 4),
            "mask_map50": round(float(ultra_test.seg.map50), 4),
            "mask_map50_95": round(float(ultra_test.seg.map), 4),
        },
        "direct_mask_iou_comparison": {
            "val": {"baseline": base_val_iou, "finetuned": ft_val_iou},
            "test": {"baseline": base_test_iou, "finetuned": ft_test_iou},
        },
    }

    report_path = PROJECT_ROOT / "outputs" / "verification" / "coco_retail_seg_training_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Segmentation fine-tuning report saved to {report_path}")
    print(json.dumps(report["ultralytics_test_metrics"], indent=2))
    print(json.dumps(report["direct_mask_iou_comparison"], indent=2))


if __name__ == "__main__":
    main()
