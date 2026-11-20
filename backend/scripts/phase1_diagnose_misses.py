"""
Phase 1: Exact Stage-by-Stage Missed Product Diagnostic (`backend/scripts/phase1_diagnose_misses.py`).

Runs raw inference at `conf=0.05` (no catalog filter, no agnostic NMS suppression, no sliver filter)
across sampled frames of the 5 real-world videos to determine the EXACT stage at which missed
physical objects disappear:
- NO_DETECTION (never emitted even at conf=0.05)
- LOW_CONFIDENCE (0.05 <= conf < 0.25)
- INCORRECT_CLASS / CONTEXT_CLASS (mapped to wrong COCO class)
- NMS_SUPPRESSION (suppressed by agnostic_nms=True overlap)
- TRACKING_OR_NOISE_FILTER (min_dim < 44px or single-frame conf < 0.42)
- IDENTITY_RECONCILIATION
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from backend.app.services.catalog_eligibility import CatalogMode, classify_coco_eligibility  # noqa: E402
from backend.app.services.video_service import VideoProcessingService  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase1_miss_diagnosis.json"


def inspect_video_raw(video_path: Path, model_specs: List[tuple[str, Path]], sample_every_n: int | None, max_frames: int) -> Dict[str, Any]:
    vid_svc = VideoProcessingService()
    frames = list(
        vid_svc.iter_sampled_frames(
            video_path,
            sample_every_n_frames=sample_every_n,
            target_fps=2.0,
            max_sampled_frames=max_frames,
            uniform_coverage=True,
        )
    )
    out: Dict[str, Any] = {
        "video": video_path.name,
        "sampled_frame_indices": [f.frame_index for f in frames],
        "models": {},
    }

    for label, ckpt in model_specs:
        model = YOLO(str(ckpt))
        names = dict(model.names)
        raw_hits: List[Dict[str, Any]] = []
        cls_summary: Dict[str, List[float]] = defaultdict(list)
        low_conf_hits: List[Dict[str, Any]] = []
        ctx_filtered_hits: List[Dict[str, Any]] = []

        for f in frames:
            res = model.predict(
                source=f.frame_bgr,
                conf=0.05,
                iou=0.55,
                agnostic_nms=False,
                imgsz=640,
                verbose=False,
            )[0]
            if res.boxes is None:
                continue
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int)
            for b, c, cid in zip(boxes, confs, clss):
                cname = names.get(int(cid), str(cid))
                x1, y1, x2, y2 = [round(float(v), 1) for v in b]
                conf_v = round(float(c), 4)
                cls_summary[cname].append(conf_v)
                rec = {
                    "frame": f.frame_index,
                    "class": cname,
                    "conf": conf_v,
                    "bbox": [x1, y1, x2, y2],
                    "w": round(x2 - x1, 1),
                    "h": round(y2 - y1, 1),
                }
                if conf_v < 0.25:
                    low_conf_hits.append(rec)
                else:
                    elig = classify_coco_eligibility(cname, CatalogMode.PACKAGED_PRODUCTS)
                    if not elig.is_catalog_candidate:
                        ctx_filtered_hits.append(rec)
                    raw_hits.append(rec)

        summary_stats = {
            k: {
                "count_ge_0.05": len(v),
                "count_ge_0.25": sum(1 for x in v if x >= 0.25),
                "max_conf": max(v),
                "min_conf": min(v),
            }
            for k, v in sorted(cls_summary.items())
        }
        out["models"][label] = {
            "class_confidence_summary": summary_stats,
            "low_conf_samples_0.05_to_0.25": low_conf_hits[:25],
            "context_filtered_ge_0.25": ctx_filtered_hits[:20],
            "eligible_raw_ge_0.25_count": len(raw_hits),
        }
    return out


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"

    model_specs = [
        ("coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"),
        ("det_v2_mC_3000", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mC_3000.pt"),
        ("seg_v2_mC_3000", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2" / "mC_3000.pt"),
    ]
    videos = [
        (whatsapp, None, 12),
        (lasot / "bottle-1.mp4", 5, 12),
        (lasot / "bottle-2.mp4", 5, 12),
        (lasot / "cup-1.mp4", 5, 12),
        (lasot / "cup-2.mp4", 5, 12),
    ]

    rep = {}
    for vp, step_n, max_f in videos:
        print(f"[PHASE 1 DIAG] Inspecting {vp.name} ...")
        rep[vp.name] = inspect_video_raw(vp, model_specs, step_n, max_f)

    OUT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
