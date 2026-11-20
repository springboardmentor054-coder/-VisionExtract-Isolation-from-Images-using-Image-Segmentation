"""
Phase 5 Diagnostic: Test Tracker Configurations & Image Sizes on Pretrained YOLO11s-seg / YOLO11m-seg.

Compares on all 5 real videos (`sf=24, conf=0.20, iou=0.55`):
1. `yolo11s-seg` @ imgsz=640 with default `bytetrack.yaml`
2. `yolo11s-seg` @ imgsz=640 with tuned `bytetrack_sparse.yaml` (track_high=0.18, new_track=0.18, match=0.90)
3. `yolo11s-seg` @ imgsz=640 with `botsort_sparse.yaml` (gmc_method=sparseOptFlow, track_high=0.18, new_track=0.18, match=0.90)
4. `yolo11s-seg` @ imgsz=800 with `bytetrack_sparse.yaml`
5. `yolo11s-seg` @ imgsz=640 with predict-plus-sparse-IoU recovery (zero unconfirmed-frame drops!)
6. `yolo11m-seg` @ imgsz=800 with predict-plus-sparse-IoU recovery
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import sys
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
from ultralytics import YOLO  # noqa: E402

import backend.app.config  # noqa: E402, F401
from backend.app.services.catalog_eligibility import CatalogMode, classify_coco_eligibility  # noqa: E402
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService  # noqa: E402
from backend.app.services.yolo_service import YOLOSegmentationService  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase5_tracker_diagnostics.json"
TMP_CFG_DIR = PROJECT_ROOT / "outputs" / "verification" / "tmp_tracker_cfgs"


def _sample_uniform_frames(video_path: Path, max_frames: int = 24) -> List[Tuple[int, Any]]:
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


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _summarize_predict_sparse_assoc(model_path: Path, videos: List[Tuple[str, Path]], imgsz: int, conf: float = 0.20, iou: float = 0.55) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path))
    out: Dict[str, Any] = {}
    for vkey, vpath in videos:
        frames = _sample_uniform_frames(vpath, 24)
        # Simple class-aware sparse IoU+center tracker (for diagnostic ceiling measurement)
        active_tracks: List[Dict[str, Any]] = []
        next_tid = 1
        raw_boxes = 0
        raw_cls: Counter[str] = Counter()
        for fpos, (fidx, frame) in enumerate(frames):
            res = model.predict(source=frame, conf=conf, iou=iou, agnostic_nms=True, imgsz=imgsz, device=device, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cids = res.boxes.cls.cpu().numpy().astype(int)
            used_tids = set()
            for bi in np.argsort(-confs):
                b = tuple(float(x) for x in boxes[bi])
                c = float(confs[bi])
                cn = str(model.names[int(cids[bi])])
                raw_boxes += 1
                raw_cls[cn] += 1
                # Match existing track within gap <= 6 frames, same/any class, best score
                best_t = None
                best_score = 0.0
                cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
                for tr in active_tracks:
                    if tr["tid"] in used_tids or (fpos - tr["last_fpos"]) > 6:
                        continue
                    lb = tr["last_box"]
                    biou = _box_iou(b, lb)
                    lcx, lcy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
                    norm_dist = ((cx - lcx) ** 2 + (cy - lcy) ** 2) ** 0.5 / max(bw, bh, 40.0)
                    sim = biou + (0.25 * max(0.0, 1.0 - norm_dist) if cn == tr["maj_cls"] else 0.0)
                    if (biou >= 0.15 or (cn == tr["maj_cls"] and norm_dist <= 0.85)) and sim > best_score:
                        best_score = sim
                        best_t = tr
                if best_t is None:
                    best_t = {"tid": next_tid, "obs": [], "last_box": b, "last_fpos": fpos, "cls_cnt": Counter(), "maj_cls": cn}
                    next_tid += 1
                    active_tracks.append(best_t)
                used_tids.add(best_t["tid"])
                best_t["obs"].append((fidx, cn, c, b))
                best_t["last_box"] = b
                best_t["last_fpos"] = fpos
                best_t["cls_cnt"][cn] += 1
                best_t["maj_cls"] = best_t["cls_cnt"].most_common(1)[0][0]

        eligible_tracks = []
        for tr in active_tracks:
            cn = tr["maj_cls"]
            elig = classify_coco_eligibility(cn, CatalogMode.PACKAGED_PRODUCTS)
            if not elig.is_catalog_candidate:
                continue
            max_min_dim = max(min(o[3][2] - o[3][0], o[3][3] - o[3][1]) for o in tr["obs"])
            max_c = max(o[2] for o in tr["obs"])
            if max_min_dim < 44.0:
                continue
            if len(frames) >= 6 and len(tr["obs"]) == 1 and max_c < 0.42:
                continue
            eligible_tracks.append({"tid": tr["tid"], "cls": cn, "len": len(tr["obs"]), "max_conf": round(max_c, 3), "box": [round(x, 1) for x in tr["obs"][0][3]]})

        out[vkey] = {
            "raw_boxes": raw_boxes,
            "raw_cls": dict(raw_cls),
            "eligible_tracks_count": len(eligible_tracks),
            "eligible_by_cls": dict(Counter(t["cls"] for t in eligible_tracks)),
            "eligible_tracks": eligible_tracks,
        }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _summarize_ultralytics_tracker(model_path: Path, videos: List[Tuple[str, Path]], tracker_yaml: str, imgsz: int, conf: float = 0.20, iou: float = 0.55) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out: Dict[str, Any] = {}
    for vkey, vpath in videos:
        frames = _sample_uniform_frames(vpath, 24)
        model = YOLO(str(model_path))
        by_tid: Dict[int, List[Tuple[int, str, float, Tuple[float, float, float, float]]]] = defaultdict(list)
        tracked_boxes = 0
        for fidx, frame in frames:
            res = model.track(
                source=frame, persist=True, tracker=tracker_yaml, conf=conf, iou=iou, agnostic_nms=True, imgsz=imgsz, device=device, verbose=False
            )[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cids = res.boxes.cls.cpu().numpy().astype(int)
            tids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else np.arange(len(boxes)) + 1000
            for i in range(len(boxes)):
                tracked_boxes += 1
                by_tid[int(tids[i])].append((fidx, str(model.names[int(cids[i])]), float(confs[i]), tuple(float(x) for x in boxes[i])))
        elig_tracks = []
        for tid, obs in by_tid.items():
            cn = Counter(o[1] for o in obs).most_common(1)[0][0]
            elig = classify_coco_eligibility(cn, CatalogMode.PACKAGED_PRODUCTS)
            if not elig.is_catalog_candidate:
                continue
            max_min_dim = max(min(o[3][2] - o[3][0], o[3][3] - o[3][1]) for o in obs)
            max_c = max(o[2] for o in obs)
            if max_min_dim < 44.0:
                continue
            if len(frames) >= 6 and len(obs) == 1 and max_c < 0.42:
                continue
            elig_tracks.append({"tid": tid, "cls": cn, "len": len(obs), "max_conf": round(max_c, 3)})
        out[vkey] = {
            "tracked_boxes": tracked_boxes,
            "eligible_tracks_count": len(elig_tracks),
            "eligible_by_cls": dict(Counter(t["cls"] for t in elig_tracks)),
        }
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main() -> None:
    TMP_CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    bt_sparse = TMP_CFG_DIR / "bytetrack_sparse.yaml"
    bt_sparse.write_text(
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.18\n"
        "track_low_thresh: 0.08\n"
        "new_track_thresh: 0.18\n"
        "track_buffer: 30\n"
        "match_thresh: 0.90\n"
        "fuse_score: True\n",
        encoding="utf-8",
    )
    bs_sparse = TMP_CFG_DIR / "botsort_sparse.yaml"
    bs_sparse.write_text(
        "tracker_type: botsort\n"
        "track_high_thresh: 0.18\n"
        "track_low_thresh: 0.08\n"
        "new_track_thresh: 0.18\n"
        "track_buffer: 30\n"
        "match_thresh: 0.90\n"
        "fuse_score: True\n"
        "gmc_method: sparseOptFlow\n"
        "proximity_thresh: 0.5\n"
        "appearance_thresh: 0.8\n"
        "with_reid: False\n",
        encoding="utf-8",
    )

    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"
    videos = [
        ("job69_whatsapp", whatsapp),
        ("bottle_1", lasot / "bottle-1.mp4"),
        ("bottle_2", lasot / "bottle-2.mp4"),
        ("cup_1", lasot / "cup-1.mp4"),
        ("cup_2", lasot / "cup-2.mp4"),
    ]

    y11s = PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"
    y11m = PROJECT_ROOT / "checkpoints" / "yolo11m-seg.pt"

    results = {
        "y11s_640_bytetrack_default": _summarize_ultralytics_tracker(y11s, videos, "bytetrack.yaml", 640),
        "y11s_640_bytetrack_sparse": _summarize_ultralytics_tracker(y11s, videos, str(bt_sparse), 640),
        "y11s_640_botsort_sparse": _summarize_ultralytics_tracker(y11s, videos, str(bs_sparse), 640),
        "y11s_800_bytetrack_sparse": _summarize_ultralytics_tracker(y11s, videos, str(bt_sparse), 800),
        "y11s_640_predict_sparse_iou": _summarize_predict_sparse_assoc(y11s, videos, 640),
        "y11s_800_predict_sparse_iou": _summarize_predict_sparse_assoc(y11s, videos, 800),
        "y11m_800_predict_sparse_iou": _summarize_predict_sparse_assoc(y11m, videos, 800),
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, res in results.items():
        row = " | ".join(f"{k[:6]}:{v['eligible_tracks_count']}{v['eligible_by_cls']}" for k, v in res.items())
        print(f"{name:30s} => {row}")


if __name__ == "__main__":
    main()
