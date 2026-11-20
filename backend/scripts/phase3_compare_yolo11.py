"""
Phase 3: Pretrained YOLO11s-seg & YOLO11m-seg Comparison (`backend/scripts/phase3_compare_yolo11.py`).

Compares:
1. Baseline `yolov8n-seg.pt` (`coco_seg`)
2. `det_v2/mC_3000.pt` (`hybrid_detector_segmenter`)
3. `seg_v2/mC_3000.pt` (`retail_seg`)
4. Pretrained `yolo11s-seg.pt` (`coco_seg`)
5. Pretrained `yolo11m-seg.pt` (`coco_seg`)

Runs both:
- Full end-to-end VisionExtract pipeline (with fixed evaluation parameters) across all 5 real videos.
- Raw `model.predict` vs `model.track(bytetrack)` frame-level recall audit across sampled frames to expose
  exactly how many detections the detector finds vs how many ByteTrack drops.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import backend.app.config  # noqa: E402, F401
from backend.scripts.phase2_tune_inference import run_eval_trial  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase3_model_comparison.json"


def _sample_uniform_frames(video_path: Path, max_frames: int) -> List[Tuple[int, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return []
    count = min(max_frames, total)
    indices = sorted({int(round(i * (total - 1) / max(1, count - 1))) for i in range(count)})
    frames: List[Tuple[int, Any]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append((idx, frame))
    cap.release()
    return frames


def measure_predict_vs_track(
    weights_path: Path,
    videos: List[Tuple[str, Path]],
    max_sampled_frames: int,
    conf: float,
    iou: float,
    imgsz: int,
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report: Dict[str, Any] = {}
    for vkey, vpath in videos:
        frames = _sample_uniform_frames(vpath, max_sampled_frames)
        pred_model = YOLO(str(weights_path))
        trk_model = YOLO(str(weights_path))

        pred_classes: Counter[str] = Counter()
        trk_classes: Counter[str] = Counter()
        pred_boxes = 0
        trk_boxes = 0
        trk_ids = set()

        t0 = time.perf_counter()
        for _, frame in frames:
            r_pred = pred_model.predict(
                source=frame, conf=conf, iou=iou, agnostic_nms=True, imgsz=imgsz, device=device, verbose=False, retina_masks=True
            )[0]
            if r_pred.boxes is not None and len(r_pred.boxes) > 0:
                pred_boxes += len(r_pred.boxes)
                for cid in r_pred.boxes.cls.tolist():
                    pred_classes[str(pred_model.names[int(cid)])] += 1
        pred_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for _, frame in frames:
            r_trk = trk_model.track(
                source=frame, persist=True, tracker="bytetrack.yaml",
                conf=conf, iou=iou, agnostic_nms=True, imgsz=imgsz, device=device, verbose=False, retina_masks=True
            )[0]
            if r_trk.boxes is not None and len(r_trk.boxes) > 0:
                trk_boxes += len(r_trk.boxes)
                for cid in r_trk.boxes.cls.tolist():
                    trk_classes[str(trk_model.names[int(cid)])] += 1
                if r_trk.boxes.id is not None:
                    for tid in r_trk.boxes.id.tolist():
                        trk_ids.add(int(tid))
        trk_ms = (time.perf_counter() - t1) * 1000.0

        report[vkey] = {
            "sampled_frames": len(frames),
            "predict_boxes": pred_boxes,
            "predict_classes": dict(pred_classes),
            "predict_ms": round(pred_ms, 1),
            "track_boxes": trk_boxes,
            "track_unique_ids": len(trk_ids),
            "track_classes": dict(trk_classes),
            "track_ms": round(trk_ms, 1),
            "dropped_by_tracker": max(0, pred_boxes - trk_boxes),
        }
        del pred_model, trk_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf", type=int, default=24)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--imgsz", type=int, default=800)
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    eval_root = PROJECT_ROOT / "outputs" / "verification" / "phase3_eval_tmp"
    eval_root.mkdir(parents=True, exist_ok=True)

    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"
    videos = [
        ("job69_whatsapp", whatsapp),
        ("bottle_1", lasot / "bottle-1.mp4"),
        ("bottle_2", lasot / "bottle-2.mp4"),
        ("cup_1", lasot / "cup-1.mp4"),
        ("cup_2", lasot / "cup-2.mp4"),
    ]

    candidates = [
        ("yolov8n_seg", "coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"),
        ("det_v2_mC_3000", "hybrid_detector_segmenter", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mC_3000.pt"),
        ("seg_v2_mC_3000", "retail_seg", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2" / "mC_3000.pt"),
        ("yolo11s_seg", "coco_seg", PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"),
        ("yolo11m_seg", "coco_seg", PROJECT_ROOT / "checkpoints" / "yolo11m-seg.pt"),
    ]

    results: List[Dict[str, Any]] = []
    for label, mode, wpath in candidates:
        if not wpath.exists():
            raise FileNotFoundError(f"Missing checkpoint: {wpath}")
        print(f"=== Running Phase 3 pipeline eval: {label} ({mode}) ===")
        pipeline_res = run_eval_trial(
            trial_name=f"p3_{label}",
            model_label=label,
            weights_path=wpath,
            detector_mode=mode,
            videos=videos,
            max_sampled_frames=args.sf,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            eval_root=eval_root,
        )
        print(f"=== Running Phase 3 predict-vs-track audit: {label} ===")
        raw_audit = measure_predict_vs_track(
            weights_path=wpath,
            videos=videos,
            max_sampled_frames=args.sf,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
        )
        pipeline_res["predict_vs_track_audit"] = raw_audit
        results.append(pipeline_res)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": vars(args),
        "models": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Phase 3 model comparison -> {OUT_PATH}")


if __name__ == "__main__":
    main()
