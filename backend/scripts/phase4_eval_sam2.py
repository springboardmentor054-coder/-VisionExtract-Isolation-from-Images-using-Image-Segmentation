"""
Phase 4: SAM 2 Mask Refinement Evaluation (`backend/scripts/phase4_eval_sam2.py`).

Tests whether `checkpoints/sam2.1_b.pt` improves cutout quality over:
1. Raw YOLO-seg mask (from `yolo11s-seg.pt` and/or `yolov8n-seg.pt`)
2. Current HybridSegmentationService (`ResNet34-U-Net` + bbox support envelope)

Measures on real video keyframes across all 5 videos:
- Mask validity, foreground coverage ratio, connected components, edge continuity
- Boundary gradient alignment score (Sobel gradient magnitude along predicted mask boundary)
- Latency per object and per frame (ms)
- Peak CUDA VRAM (MB)
- Side-by-side PNG visuals exported to `outputs/verification/phase4_sam2_visuals/` for inspection.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics import SAM, YOLO  # noqa: E402

import backend.app.config  # noqa: E402, F401
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.yolo_service import DetectionInstance  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase4_sam2_evaluation.json"
VIS_DIR = PROJECT_ROOT / "outputs" / "verification" / "phase4_sam2_visuals"


def _compute_boundary_alignment(frame_bgr: np.ndarray, mask_u8: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    kernel = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, kernel) > 0
    if not np.any(edge):
        return 0.0
    return float(np.mean(grad[edge]))


def _overlay_mask(frame_bgr: np.ndarray, mask_u8: np.ndarray, bbox: List[float], color: Tuple[int, int, int], label: str) -> np.ndarray:
    canvas = frame_bgr.copy()
    fg = mask_u8 > 0
    tint = np.zeros_like(canvas)
    tint[:, :] = color
    canvas[fg] = cv2.addWeighted(canvas, 0.45, tint, 0.55, 0)[fg]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(canvas, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"
    cases = [
        ("job69_whatsapp_f38", whatsapp, 38),
        ("job69_whatsapp_f240", whatsapp, 240),
        ("bottle_1_f30", lasot / "bottle-1.mp4", 30),
        ("bottle_2_f20", lasot / "bottle-2.mp4", 20),
        ("cup_1_f20", lasot / "cup-1.mp4", 20),
        ("cup_2_f20", lasot / "cup-2.mp4", 20),
    ]

    det_weights = PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"
    if not det_weights.exists():
        det_weights = PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"
    sam_weights = PROJECT_ROOT / "checkpoints" / "sam2.1_b.pt"
    if not sam_weights.exists():
        raise FileNotFoundError(f"Missing SAM2 weights: {sam_weights}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(det_weights))
    hybrid = HybridSegmentationService()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Load SAM2 separately to measure its footprint
    sam_load_t0 = time.perf_counter()
    sam = SAM(str(sam_weights))
    sam_load_ms = (time.perf_counter() - sam_load_t0) * 1000.0

    object_records: List[Dict[str, Any]] = []

    for case_name, vpath, fidx in cases:
        cap = cv2.VideoCapture(str(vpath))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue
        H, W = frame.shape[:2]

        t_det = time.perf_counter()
        res = yolo.predict(source=frame, conf=0.18, iou=0.55, agnostic_nms=True, imgsz=800, device=device, verbose=False, retina_masks=True)[0]
        det_ms = (time.perf_counter() - t_det) * 1000.0

        if res.boxes is None or len(res.boxes) == 0:
            continue

        # Select top up to 4 interesting objects per frame (bottles, cups, wine glasses, mouse, laptop, dining table excluded)
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        yolo_masks = res.masks.data.cpu().numpy() if res.masks is not None else None

        chosen_indices = []
        for idx in range(len(boxes_xyxy)):
            cname = str(yolo.names[int(cls_ids[idx])])
            if cname in {"person", "dining table", "bed", "chair"}:
                continue
            chosen_indices.append(idx)
        chosen_indices = chosen_indices[:4]

        for rank, idx in enumerate(chosen_indices):
            bbox = boxes_xyxy[idx].tolist()
            cname = str(yolo.names[int(cls_ids[idx])])
            conf = float(confs[idx])
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            box_area = max(1, (min(W, x2) - max(0, x1)) * (min(H, y2) - max(0, y1)))

            # 1) Raw YOLO-seg mask
            raw_yolo_u8 = np.zeros((H, W), dtype=np.uint8)
            if yolo_masks is not None and idx < len(yolo_masks):
                ym = cv2.resize(yolo_masks[idx].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                raw_yolo_u8 = ((ym >= 0.5).astype(np.uint8) * 255)
            yolo_val = HybridSegmentationService.evaluate_mask_validity(raw_yolo_u8.astype(np.float32) / 255.0)
            yolo_in_box = int(np.count_nonzero(raw_yolo_u8[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]))
            yolo_total = max(1, int(np.count_nonzero(raw_yolo_u8)))
            yolo_leak = round(1.0 - (yolo_in_box / yolo_total), 4)
            yolo_cov = round(yolo_in_box / box_area, 4)
            yolo_grad = round(_compute_boundary_alignment(frame, raw_yolo_u8), 4)

            # 2) Hybrid ResNet34-U-Net
            det_inst = DetectionInstance(
                detection_index=rank,
                class_id=int(cls_ids[idx]),
                class_name=cname,
                is_coco_product_candidate=True,
                confidence=conf,
                bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                bbox_xywh=(float(bbox[0]), float(bbox[1]), float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])),
                area_ratio=round(box_area / float(H * W), 6),
                instance_mask=(raw_yolo_u8 > 0).astype(np.uint8),
                track_id=rank + 1,
                frame_index=fidx,
                has_instance_mask=(yolo_masks is not None),
            )
            t_hyb = time.perf_counter()
            hyb_out = hybrid.extract_and_segment_observation(
                frame_bgr=frame,
                detection=det_inst,
                job_id=400,
                observation_id=len(object_records) + 1,
                output_base_dir=VIS_DIR / "tmp_hyb",
            )
            hyb_ms = (time.perf_counter() - t_hyb) * 1000.0
            hyb_u8 = np.zeros((H, W), dtype=np.uint8)
            cx1, cy1, cx2, cy2 = hyb_out.roi_bbox_xyxy
            crop_mask_img = cv2.imread(hyb_out.segmentation_mask_path, cv2.IMREAD_GRAYSCALE)
            if crop_mask_img is not None and crop_mask_img.size > 0:
                hyb_u8[cy1:cy2, cx1:cx2] = cv2.resize(crop_mask_img, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST)
            hyb_val = HybridSegmentationService.evaluate_mask_validity(hyb_u8.astype(np.float32) / 255.0)
            hyb_in_box = int(np.count_nonzero(hyb_u8[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]))
            hyb_total = max(1, int(np.count_nonzero(hyb_u8)))
            hyb_leak = round(1.0 - (hyb_in_box / hyb_total), 4)
            hyb_cov = round(hyb_in_box / box_area, 4)
            hyb_grad = round(_compute_boundary_alignment(frame, hyb_u8), 4)

            # 3) SAM 2.1-b prompt with exact detector bbox
            t_sam = time.perf_counter()
            sam_res = sam.predict(source=frame, bboxes=[bbox], verbose=False)[0]
            sam_ms = (time.perf_counter() - t_sam) * 1000.0
            sam_u8 = np.zeros((H, W), dtype=np.uint8)
            if sam_res.masks is not None and len(sam_res.masks.data) > 0:
                sm = sam_res.masks.data[0].cpu().numpy().astype(np.float32)
                if sm.shape != (H, W):
                    sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
                sam_u8 = ((sm >= 0.5).astype(np.uint8) * 255)
            sam_val = HybridSegmentationService.evaluate_mask_validity(sam_u8.astype(np.float32) / 255.0)
            sam_in_box = int(np.count_nonzero(sam_u8[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]))
            sam_total = max(1, int(np.count_nonzero(sam_u8)))
            sam_leak = round(1.0 - (sam_in_box / sam_total), 4)
            sam_cov = round(sam_in_box / box_area, 4)
            sam_grad = round(_compute_boundary_alignment(frame, sam_u8), 4)

            # Export cropped side-by-side comparison PNG around expanded bbox
            pad = 36
            vx1, vy1 = max(0, x1 - pad), max(0, y1 - pad)
            vx2, vy2 = min(W, x2 + pad), min(H, y2 + pad)
            p_yolo = _overlay_mask(frame, raw_yolo_u8, bbox, (0, 200, 255), "YOLO-seg")[vy1:vy2, vx1:vx2]
            p_hyb = _overlay_mask(frame, hyb_u8, bbox, (0, 220, 80), f"Hybrid ({hyb_out.segmentation_model_used[:12]})")[vy1:vy2, vx1:vx2]
            p_sam = _overlay_mask(frame, sam_u8, bbox, (255, 100, 255), "SAM2.1-b")[vy1:vy2, vx1:vx2]
            strip = np.hstack([p_yolo, p_hyb, p_sam])
            vis_file = VIS_DIR / f"{case_name}_{rank}_{cname.replace(' ', '_')}.png"
            cv2.imwrite(str(vis_file), strip)

            object_records.append(
                {
                    "case": case_name,
                    "class": cname,
                    "conf": round(conf, 4),
                    "bbox": [round(v, 1) for v in bbox],
                    "visual_path": str(vis_file),
                    "yolo_seg": {
                        "valid": yolo_val.is_valid,
                        "bbox_cov": yolo_cov,
                        "leak_outside_bbox": yolo_leak,
                        "largest_comp": round(yolo_val.largest_component_ratio, 4),
                        "boundary_grad": yolo_grad,
                    },
                    "hybrid_unet": {
                        "source": hyb_out.segmentation_model_used,
                        "valid": hyb_val.is_valid,
                        "bbox_cov": hyb_cov,
                        "leak_outside_bbox": hyb_leak,
                        "largest_comp": round(hyb_val.largest_component_ratio, 4),
                        "boundary_grad": hyb_grad,
                        "latency_ms": round(hyb_ms, 1),
                    },
                    "sam2_b": {
                        "valid": sam_val.is_valid,
                        "bbox_cov": sam_cov,
                        "leak_outside_bbox": sam_leak,
                        "largest_comp": round(sam_val.largest_component_ratio, 4),
                        "boundary_grad": sam_grad,
                        "latency_ms": round(sam_ms, 1),
                    },
                }
            )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del sam, yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = max(1, len(object_records))
    summary = {
        "objects_evaluated": len(object_records),
        "sam2_load_ms": round(sam_load_ms, 1),
        "peak_vram_mb_with_sam2": peak_vram_mb,
        "yolo_seg_avg_cov": round(sum(r["yolo_seg"]["bbox_cov"] for r in object_records) / n, 4),
        "yolo_seg_avg_grad": round(sum(r["yolo_seg"]["boundary_grad"] for r in object_records) / n, 4),
        "hybrid_avg_cov": round(sum(r["hybrid_unet"]["bbox_cov"] for r in object_records) / n, 4),
        "hybrid_avg_grad": round(sum(r["hybrid_unet"]["boundary_grad"] for r in object_records) / n, 4),
        "hybrid_avg_ms": round(sum(r["hybrid_unet"]["latency_ms"] for r in object_records) / n, 1),
        "sam2_avg_cov": round(sum(r["sam2_b"]["bbox_cov"] for r in object_records) / n, 4),
        "sam2_avg_grad": round(sum(r["sam2_b"]["boundary_grad"] for r in object_records) / n, 4),
        "sam2_avg_ms": round(sum(r["sam2_b"]["latency_ms"] for r in object_records) / n, 1),
    }

    OUT_PATH.write_text(json.dumps({"summary": summary, "objects": object_records}, indent=2), encoding="utf-8")
    print("[DONE] Phase 4 SAM2.1-b summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
