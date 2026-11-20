"""
Fine-tune YOLOv8n (object detection) on the expanded SKU-110K dataset and evaluate
against pretrained YOLOv8n baseline on SKU-110K (val & test) and RPC (test checkout).

Run:
  .\venv\Scripts\python.exe -u backend\scripts\train_retail_detector.py
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics import YOLO
from backend.app.services.dataset_loaders import RPCDatasetLoader, SKU110KDatasetLoader
from backend.app.services.external_datasets import EXTERNAL_DATA_ROOT


def compute_iou_xyxy(
    box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_class_agnostic_detection(
    model: YOLO,
    samples: List[Any],
    conf: float = 0.25,
    iou_nms: float = 0.45,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Evaluate class-agnostic bounding-box Precision, Recall, AP@0.5 (11-pt / all-pt PR AUC),
    and mean latency across a list of BBoxSample objects.
    """
    all_scores: List[float] = []
    all_tp: List[int] = []
    total_gt = 0
    total_preds = 0
    latencies_ms: List[float] = []

    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue
        gt_boxes = [
            (
                float(a["bbox_xywh"][0]),
                float(a["bbox_xywh"][1]),
                float(a["bbox_xywh"][0] + a["bbox_xywh"][2]),
                float(a["bbox_xywh"][1] + a["bbox_xywh"][3]),
            )
            for a in sample.annotations
        ]
        total_gt += len(gt_boxes)
        matched_gt = [False] * len(gt_boxes)

        t0 = time.perf_counter()
        res = model.predict(
            source=img,
            conf=conf,
            iou=iou_nms,
            device=device,
            max_det=300,
            verbose=False,
        )[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            order = np.argsort(-confs)
            for idx in order:
                total_preds += 1
                pred_box = tuple(float(v) for v in xyxy[idx])
                score = float(confs[idx])
                best_iou = 0.0
                best_gt_idx = -1
                for gi, gb in enumerate(gt_boxes):
                    if matched_gt[gi]:
                        continue
                    ov = compute_iou_xyxy(pred_box, gb)
                    if ov > best_iou:
                        best_iou = ov
                        best_gt_idx = gi
                all_scores.append(score)
                if best_iou >= 0.50 and best_gt_idx >= 0:
                    matched_gt[best_gt_idx] = True
                    all_tp.append(1)
                else:
                    all_tp.append(0)

    tp_sum = sum(all_tp)
    precision = tp_sum / max(1, total_preds)
    recall = tp_sum / max(1, total_gt)

    # Compute AP@0.5 from sorted confidence predictions
    ap50 = 0.0
    if all_scores and total_gt > 0:
        order = np.argsort(-np.array(all_scores))
        tp_sorted = np.array(all_tp)[order]
        fp_sorted = 1 - tp_sorted
        cum_tp = np.cumsum(tp_sorted)
        cum_fp = np.cumsum(fp_sorted)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(1, cum_tp + cum_fp)
        # All-point interpolation
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx_change = np.where(mrec[1:] != mrec[:-1])[0]
        ap50 = float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))

    return {
        "images_evaluated": len(samples),
        "gt_boxes": total_gt,
        "predicted_boxes": total_preds,
        "true_positives_iou05": tp_sum,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "ap50_class_agnostic": round(ap50, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
    }


def main() -> None:
    sku_yaml = EXTERNAL_DATA_ROOT / "sku110k" / "sku110k_yolo.yaml"
    base_weights = PROJECT_ROOT / "checkpoints" / "yolov8n.pt"
    out_best_ckpt = PROJECT_ROOT / "checkpoints" / "sku110k_yolov8n_best.pt"
    runs_dir = PROJECT_ROOT / "runs" / "sku110k"
    runs_dir.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    eval_device = "cuda" if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1. Baseline Evaluation (Pretrained YOLOv8n)
    print("Evaluating baseline pretrained yolov8n.pt on SKU-110K val/test and RPC test...")
    baseline_model = YOLO(str(base_weights))
    sku_loader = SKU110KDatasetLoader()
    rpc_loader = RPCDatasetLoader()

    sku_val_samples = sku_loader.get_split("val")
    sku_test_samples = sku_loader.get_split("test")
    rpc_test_samples = rpc_loader.get_split("test")

    base_sku_val = evaluate_class_agnostic_detection(baseline_model, sku_val_samples, device=eval_device)
    base_sku_test = evaluate_class_agnostic_detection(baseline_model, sku_test_samples, device=eval_device)
    base_rpc_test = evaluate_class_agnostic_detection(baseline_model, rpc_test_samples, device=eval_device)

    # 2. Fine-tune YOLOv8n detection model on expanded SKU-110K train split
    print("Starting YOLOv8n fine-tuning on SKU-110K (train=180 images, val=4 images)...")
    train_config = {
        "data": str(sku_yaml),
        "epochs": 20,
        "patience": 6,
        "imgsz": 640,
        "batch": 8,
        "device": device,
        "amp": True,
        "workers": 0,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "seed": 42,
        "project": str(runs_dir),
        "name": "yolov8n_retail_det",
        "exist_ok": True,
        "max_det": 300,
    }

    t_start = time.perf_counter()
    train_model = YOLO(str(base_weights))
    train_results = train_model.train(**train_config)
    train_duration_sec = round(time.perf_counter() - t_start, 2)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    best_run_weights = runs_dir / "yolov8n_retail_det" / "weights" / "best.pt"
    assert best_run_weights.exists(), f"Training finished without best.pt at {best_run_weights}"
    shutil.copy2(best_run_weights, out_best_ckpt)

    # 3. Evaluate Fine-Tuned Detector using Ultralytics val() and class-agnostic test harness
    ft_model = YOLO(str(out_best_ckpt))
    ultra_val = ft_model.val(
        data=str(sku_yaml), split="val", imgsz=640, batch=4, device=device, workers=0, max_det=300, verbose=False
    )
    ultra_test = ft_model.val(
        data=str(sku_yaml), split="test", imgsz=640, batch=4, device=device, workers=0, max_det=300, verbose=False
    )

    ft_sku_val = evaluate_class_agnostic_detection(ft_model, sku_val_samples, device=eval_device)
    ft_sku_test = evaluate_class_agnostic_detection(ft_model, sku_test_samples, device=eval_device)
    ft_rpc_test = evaluate_class_agnostic_detection(ft_model, rpc_test_samples, device=eval_device)

    report = {
        "training_config": train_config,
        "training_duration_sec": train_duration_sec,
        "peak_vram_allocated_mb": peak_vram_mb,
        "baseline_checkpoint": str(base_weights),
        "baseline_size_mb": round(base_weights.stat().st_size / (1024 * 1024), 2),
        "finetuned_checkpoint": str(out_best_ckpt),
        "finetuned_size_mb": round(out_best_ckpt.stat().st_size / (1024 * 1024), 2),
        "ultralytics_finetuned_metrics": {
            "val": {
                "precision": round(float(ultra_val.box.mp), 4),
                "recall": round(float(ultra_val.box.mr), 4),
                "map50": round(float(ultra_val.box.map50), 4),
                "map50_95": round(float(ultra_val.box.map), 4),
            },
            "test": {
                "precision": round(float(ultra_test.box.mp), 4),
                "recall": round(float(ultra_test.box.mr), 4),
                "map50": round(float(ultra_test.box.map50), 4),
                "map50_95": round(float(ultra_test.box.map), 4),
            },
        },
        "class_agnostic_comparison": {
            "sku110k_val": {"baseline": base_sku_val, "finetuned": ft_sku_val},
            "sku110k_test": {"baseline": base_sku_test, "finetuned": ft_sku_test},
            "rpc_test_transfer": {"baseline": base_rpc_test, "finetuned": ft_rpc_test},
        },
    }

    report_path = PROJECT_ROOT / "outputs" / "verification" / "sku110k_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"SKU-110K training & evaluation report saved to {report_path}")
    print(json.dumps(report["ultralytics_finetuned_metrics"], indent=2))
    print(json.dumps(report["class_agnostic_comparison"], indent=2))


if __name__ == "__main__":
    main()
