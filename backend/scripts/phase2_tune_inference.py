"""
Phase 2: Controlled Staged Inference Parameter Optimization (`backend/scripts/phase2_tune_inference.py`).

Tests staged variations (instead of brute-force Cartesian product) across:
- Stage 2A: Video sampling (`12`, `24`, `36` frames via `uniform_coverage=True`)
- Stage 2B: Confidence thresholds (`0.15`, `0.20`, `0.25`, `0.30`, `0.35`)
- Stage 2C: NMS IoU thresholds (`0.45`, `0.55`, `0.65`, `0.70`)
- Stage 2D: Inference `imgsz` (`640`, `800`, `960`)

Measures detected products, false positives, duplicates, usable cutouts, processing time,
and peak CUDA VRAM (MB) on `job69_whatsapp`, `bottle-1.mp4`, `cup-1.mp4`, and `cup-2.mp4`
using isolated SQLite DBs & asset folders.
"""

from __future__ import annotations

from collections import Counter
import gc
import json
import os
from pathlib import Path
import shutil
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
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
import torch  # noqa: E402

from backend.app.config import settings  # noqa: E402
from backend.app.database import Base  # noqa: E402
from backend.app.models.entities import (  # noqa: E402
    DuplicateCandidate,
    JobStatus,
    Product,
    ProductObservation,
    VideoJob,
)
from backend.app.services.catalog_eligibility import CatalogMode  # noqa: E402
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.job_worker import PersistentVideoWorker  # noqa: E402
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService  # noqa: E402
from backend.app.services.yolo_service import YOLOSegmentationService  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase2_parameter_tuning.json"


def run_eval_trial(
    trial_name: str,
    model_label: str,
    weights_path: Path,
    detector_mode: str,
    videos: List[Tuple[str, Path]],
    max_sampled_frames: int,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    eval_root: Path,
) -> Dict[str, Any]:
    db_path = eval_root / f"{trial_name}.db"
    if db_path.exists():
        db_path.unlink()
    assets_dir = eval_root / f"assets_{trial_name}"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    for sub in ("frames", "crops", "cutouts_rgba", "masks", "verifications"):
        (assets_dir / sub).mkdir(parents=True, exist_ok=True)

    orig_storage = settings.storage_dir
    settings.storage_dir = assets_dir
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionEval = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    yolo_svc = YOLOSegmentationService(
        weights_path=weights_path,
        detector_mode=detector_mode,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    # Patch model.track imgsz for this trial without modifying production files during sweep
    orig_track = yolo_svc.model.track

    def _track_with_imgsz(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("imgsz", imgsz)
        return orig_track(*args, **kwargs)

    yolo_svc.model.track = _track_with_imgsz  # type: ignore[method-assign]

    worker = PersistentVideoWorker(
        session_factory=SessionEval,
        pipeline_factory=lambda: VideoExtractionPipelineService(yolo_service=yolo_svc),
    )

    video_metrics: Dict[str, Any] = {}
    try:
        for vkey, vpath in videos:
            # Determine target_fps high enough when sampling dense frames from 1.5s clips
            target_fps = 30.0 if vpath.parent.name == "videos" and "WhatsApp" not in vpath.name else 10.0
            proc_params = {
                "target_fps": target_fps,
                "max_sampled_frames": max_sampled_frames,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "only_product_candidates": True,
                "catalog_mode": CatalogMode.PACKAGED_PRODUCTS.value,
                "top_k_per_track": 2,
            }
            with SessionEval() as db:
                job = VideoJob(
                    filename=f"t_{vpath.name}",
                    original_filename=vpath.name,
                    file_path=str(vpath.resolve()),
                    file_size_bytes=vpath.stat().st_size,
                    status=JobStatus.PENDING,
                    current_stage="QUEUED",
                    processing_params_json=proc_params,
                )
                db.add(job)
                db.commit()
                db.refresh(job)
                jid = int(job.id)

            assert worker.claim_job(SessionEval(), jid, lock_owner=trial_name)
            # Execute with explicit iou_threshold passed cleanly through worker
            worker._ensure_services()
            orig_proc = worker._pipeline_svc.process_video

            def _proc_with_iou(*a: Any, **kw: Any) -> Any:
                kw["iou_threshold"] = iou_threshold
                return orig_proc(*a, **kw)

            worker._pipeline_svc.process_video = _proc_with_iou  # type: ignore[method-assign]
            try:
                worker.execute_claimed_job(jid)
            finally:
                worker._pipeline_svc.process_video = orig_proc  # type: ignore[method-assign]

            with SessionEval() as db:
                j = db.get(VideoJob, jid)
                obs = list(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == jid)).all())
                prods = list(
                    db.scalars(
                        select(Product).where(Product.primary_video_job_id == jid, Product.is_archived.is_(False))
                    ).all()
                )
                dups = list(db.scalars(select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == jid)).all())
                usable = 0
                for p in prods:
                    rep = db.get(ProductObservation, p.representative_observation_id) if p.representative_observation_id else None
                    rp = rep.rgba_asset_path if rep else p.representative_image_path
                    if rp and Path(rp).exists():
                        im = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
                        if im is not None and im.ndim >= 3 and im.shape[2] == 4:
                            val = HybridSegmentationService.evaluate_mask_validity(im[:, :, 3].astype(np.float32) / 255.0)
                            if val.is_valid and val.coverage_ratio >= 0.03:
                                usable += 1
                video_metrics[vkey] = {
                    "time_sec": j.processing_time_sec,
                    "sampled_frames": j.sampled_frames,
                    "raw_obs": len(obs),
                    "tracks": j.tracks_count,
                    "products": len(prods),
                    "usable_cutouts": usable,
                    "ambig_dups": sum(1 for d in dups if d.decision == "AMBIGUOUS_NEEDS_REVIEW"),
                    "auto_merged": sum(1 for d in dups if d.decision == "AUTO_MERGED"),
                    "categories": dict(Counter(p.category for p in prods)),
                    "names": [p.canonical_name for p in prods],
                }
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
    finally:
        settings.storage_dir = orig_storage
        engine.dispose()
        del yolo_svc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "trial_name": trial_name,
        "model": model_label,
        "params": {
            "max_sampled_frames": max_sampled_frames,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": imgsz,
        },
        "peak_vram_mb": peak_vram_mb,
        "total_time_sec": round(sum(v["time_sec"] for v in video_metrics.values()), 2),
        "videos": video_metrics,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    eval_root = PROJECT_ROOT / "outputs" / "verification" / "phase2_eval_tmp"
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

    det_mc = PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mC_3000.pt"
    coco_pt = PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"

    trials: List[Dict[str, Any]] = []

    # Stage 2A: Video sampling sweep (12, 24, 36) at baseline (conf=0.25, iou=0.45, imgsz=640)
    for sf in (12, 24, 36):
        trials.append(run_eval_trial(f"2A_coco_sf{sf}", "coco_seg", coco_pt, "coco_seg", videos, sf, 0.25, 0.45, 640, eval_root))
        trials.append(run_eval_trial(f"2A_detmC_sf{sf}", "det_v2_mC_3000", det_mc, "hybrid_detector_segmenter", videos, sf, 0.25, 0.45, 640, eval_root))

    # Stage 2B: Confidence threshold sweep (0.15, 0.20, 0.25, 0.30, 0.35) at sf=24, iou=0.45, imgsz=640
    for conf in (0.15, 0.20, 0.30, 0.35):
        trials.append(run_eval_trial(f"2B_coco_c{conf}", "coco_seg", coco_pt, "coco_seg", videos, 24, conf, 0.45, 640, eval_root))
        trials.append(run_eval_trial(f"2B_detmC_c{conf}", "det_v2_mC_3000", det_mc, "hybrid_detector_segmenter", videos, 24, conf, 0.45, 640, eval_root))

    # Stage 2C: NMS IoU sweep (0.55, 0.65, 0.70) [0.45 already covered] at sf=24, conf=0.25, imgsz=640
    for nms_iou in (0.55, 0.65, 0.70):
        trials.append(run_eval_trial(f"2C_coco_iou{nms_iou}", "coco_seg", coco_pt, "coco_seg", videos, 24, 0.25, nms_iou, 640, eval_root))
        trials.append(run_eval_trial(f"2C_detmC_iou{nms_iou}", "det_v2_mC_3000", det_mc, "hybrid_detector_segmenter", videos, 24, 0.25, nms_iou, 640, eval_root))

    # Stage 2D: Inference imgsz sweep (800, 960) [640 already covered] at sf=24, conf=0.25, iou=0.55
    for sz in (800, 960):
        trials.append(run_eval_trial(f"2D_coco_sz{sz}", "coco_seg", coco_pt, "coco_seg", videos, 24, 0.25, 0.55, sz, eval_root))
        trials.append(run_eval_trial(f"2D_detmC_sz{sz}", "det_v2_mC_3000", det_mc, "hybrid_detector_segmenter", videos, 24, 0.25, 0.55, sz, eval_root))

    OUT_PATH.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "trials": trials}, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {len(trials)} staged Phase 2 trials -> {OUT_PATH}")


if __name__ == "__main__":
    main()
