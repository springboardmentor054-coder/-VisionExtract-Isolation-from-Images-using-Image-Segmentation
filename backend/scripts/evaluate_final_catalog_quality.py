"""
Task 2 & Task 5 Final Evaluation Script (`backend/scripts/evaluate_final_catalog_quality.py`).

Evaluates the 4 candidate configurations identically across 5 genuine real-world videos:
- `job69_whatsapp` (WhatsApp room/desk video, 419 frames, 13.97s)
- `lasot_bottle_1` (LaSOT bottle-1.mp4, 45 frames, 1.5s)
- `lasot_bottle_2` (LaSOT bottle-2.mp4, 45 frames, 1.5s)
- `lasot_cup_1` (LaSOT retail shop counter cup-1.mp4, 45 frames, 1.5s)
- `lasot_cup_2` (LaSOT glass goblets cup-2.mp4, 45 frames, 1.5s)

Models compared identically with the Task 3 + Task 4 pipeline improvements active:
1. `det_v2/mB_2000` (hybrid_detector_segmenter)
2. `det_v2/mC_3000` (hybrid_detector_segmenter)
3. `seg_v2/mC_3000` (retail_seg)
4. `coco_seg` (pretrained yolov8n-seg.pt)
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
    AgentExecutionLog,
    AssetType,
    DuplicateCandidate,
    JobStatus,
    Product,
    ProductAsset,
    ProductObservation,
    VideoJob,
)
from backend.app.services.catalog_eligibility import CatalogMode  # noqa: E402
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.job_worker import PersistentVideoWorker  # noqa: E402
from backend.app.services.video_pipeline_service import VideoExtractionPipelineService  # noqa: E402
from backend.app.services.yolo_service import YOLOSegmentationService  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "final_task2_task5_report.json"


def run_config_across_videos(
    label: str,
    weights_path: Path,
    detector_mode: str,
    video_specs: List[Tuple[str, Path, Dict[str, Any]]],
    eval_root: Path,
) -> Dict[str, Any]:
    db_path = eval_root / f"eval_{label}.db"
    if db_path.exists():
        db_path.unlink()
    assets_dir = eval_root / f"assets_{label}"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    for sub in ("frames", "crops", "cutouts_rgba", "masks", "verifications"):
        (assets_dir / sub).mkdir(parents=True, exist_ok=True)

    orig_storage = settings.storage_dir
    settings.storage_dir = assets_dir
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionEval = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    yolo_svc = YOLOSegmentationService(weights_path=weights_path, detector_mode=detector_mode)
    worker = PersistentVideoWorker(
        session_factory=SessionEval,
        pipeline_factory=lambda: VideoExtractionPipelineService(yolo_service=yolo_svc),
    )
    videos_out: Dict[str, Any] = {}

    try:
        for vkey, vpath, proc_params in video_specs:
            if not vpath.exists():
                continue
            with SessionEval() as db:
                job = VideoJob(
                    filename=f"eval_{vpath.name}",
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

            assert worker.claim_job(SessionEval(), jid, lock_owner=f"eval-{label}")
            worker.execute_claimed_job(jid)

            with SessionEval() as db:
                j = db.get(VideoJob, jid)
                obs = list(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == jid)).all())
                prods = list(
                    db.scalars(
                        select(Product).where(
                            Product.primary_video_job_id == jid,
                            Product.is_archived.is_(False),
                        ).order_by(Product.id)
                    ).all()
                )
                dups = list(db.scalars(select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == jid)).all())
                logs = list(db.scalars(select(AgentExecutionLog).where(AgentExecutionLog.video_job_id == jid)).all())

                usable_rep_cutouts = 0
                prod_details = []
                for p in prods:
                    rep = db.get(ProductObservation, p.representative_observation_id) if p.representative_observation_id else None
                    rgba_p = rep.rgba_asset_path if rep else p.representative_image_path
                    alpha_cov = 0.0
                    border_leak = 1.0
                    is_usable = False
                    if rgba_p and Path(rgba_p).exists():
                        im = cv2.imread(rgba_p, cv2.IMREAD_UNCHANGED)
                        if im is not None and im.ndim >= 3 and im.shape[2] == 4:
                            val = HybridSegmentationService.evaluate_mask_validity(im[:, :, 3].astype(np.float32) / 255.0)
                            alpha_cov = val.coverage_ratio
                            border_leak = val.border_leakage_ratio
                            is_usable = bool(val.is_valid and alpha_cov >= 0.03)
                    if is_usable:
                        usable_rep_cutouts += 1
                    prod_details.append(
                        {
                            "id": p.id,
                            "canonical_name": p.canonical_name,
                            "category": p.category,
                            "source_tracks": p.source_track_ids_json,
                            "obs_count": p.observation_count,
                            "ocr_text": p.detected_text_summary,
                            "review_status": p.review_status.value,
                            "alpha_coverage": alpha_cov,
                            "border_leakage": border_leak,
                            "is_usable_cutout": is_usable,
                            "seg_model": rep.segmentation_model_used if rep else None,
                            "iou_agreement": rep.segmentation_iou_agreement if rep else None,
                        }
                    )

                videos_out[vkey] = {
                    "video_name": vpath.name,
                    "processing_time_sec": j.processing_time_sec,
                    "sampled_frames": j.sampled_frames,
                    "raw_detections": len(obs),
                    "eligible_obs": sum(1 for o in obs if o.is_coco_product_candidate),
                    "context_or_noise_obs": sum(1 for o in obs if not o.is_coco_product_candidate),
                    "unique_tracks": j.tracks_count,
                    "products_created": len(prods),
                    "usable_rep_cutouts": usable_rep_cutouts,
                    "needs_review_count": sum(1 for p in prods if p.review_status.value != "APPROVED"),
                    "duplicate_candidates": len(dups),
                    "auto_merged_pairs": sum(1 for d in dups if d.decision == "AUTO_MERGED"),
                    "ambiguous_dup_pairs": sum(1 for d in dups if d.decision == "AMBIGUOUS_NEEDS_REVIEW"),
                    "agent_steps": len(logs),
                    "ocr_nonempty_products": sum(1 for p in prods if (p.detected_text_summary or "").strip()),
                    "class_breakdown": dict(Counter(o.coco_class_name for o in obs)),
                    "products": prod_details,
                }
    finally:
        settings.storage_dir = orig_storage
        engine.dispose()
        del yolo_svc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "model_label": label,
        "detector_mode": detector_mode,
        "weights_path": str(weights_path),
        "videos": videos_out,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    eval_root = PROJECT_ROOT / "outputs" / "verification" / "final_t2_t5_eval"
    eval_root.mkdir(parents=True, exist_ok=True)

    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot_dir = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"

    long_params = {
        "target_fps": 2.0,
        "max_sampled_frames": 12,
        "conf_threshold": 0.25,
        "only_product_candidates": True,
        "catalog_mode": CatalogMode.PACKAGED_PRODUCTS.value,
        "top_k_per_track": 2,
    }
    short_lasot_params = {
        "sample_every_n_frames": 5,
        "max_sampled_frames": 12,
        "conf_threshold": 0.25,
        "only_product_candidates": True,
        "catalog_mode": CatalogMode.PACKAGED_PRODUCTS.value,
        "top_k_per_track": 2,
    }

    video_specs = [
        ("job69_whatsapp", whatsapp, long_params),
        ("lasot_bottle_1", lasot_dir / "bottle-1.mp4", short_lasot_params),
        ("lasot_bottle_2", lasot_dir / "bottle-2.mp4", short_lasot_params),
        ("lasot_cup_1", lasot_dir / "cup-1.mp4", short_lasot_params),
        ("lasot_cup_2", lasot_dir / "cup-2.mp4", short_lasot_params),
    ]

    configs = [
        ("det_v2_mB_2000", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mB_2000.pt", "hybrid_detector_segmenter"),
        ("det_v2_mC_3000", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mC_3000.pt", "hybrid_detector_segmenter"),
        ("seg_v2_mC_3000", PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2" / "mC_3000.pt", "retail_seg"),
        ("coco_seg", PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt", "coco_seg"),
    ]

    report: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": []}
    for label, w_path, mode in configs:
        print(f"[FINAL EVAL] Running {label} ({mode}) across 5 real videos...")
        report["models"].append(run_config_across_videos(label, w_path, mode, video_specs, eval_root))

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
