"""
Phase 7: Final Demonstration & Before/After Validation (`backend/scripts/phase7_final_validation.py`).

Processes all 5 real evaluation videos end-to-end using the final optimized backend defaults:
- `yolo11s-seg.pt` (`coco_seg`)
- `botsort_sparse.yaml` (`sparseOptFlow` camera motion compensation, `track_high=0.18`, `match=0.90`)
- Semantic role track splitting (context vs product isolation)
- Selective `sam2.1_b.pt` cutout refinement on representative observations
- `max_sampled_frames=24`, `conf=0.20`, `iou=0.55`, `uniform_coverage=True`

Records per-video metrics (raw detections, tracks, catalog products, false positives,
duplicates, usable cutouts, processing time, peak CUDA VRAM MB) and saves visual
cutout contact sheets to `outputs/verification/phase7_cutouts/` for visual inspection.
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

OUT_JSON = PROJECT_ROOT / "outputs" / "verification" / "phase7_final_validation.json"
EVAL_DIR = PROJECT_ROOT / "outputs" / "verification" / "phase7_eval_tmp"
CUTOUT_VIS_DIR = PROJECT_ROOT / "outputs" / "verification" / "phase7_cutouts"


def _make_checkerboard(h: int, w: int) -> np.ndarray:
    grid = np.indices((h, w)).sum(axis=0) // 12 % 2
    bg = np.where(grid[:, :, None] == 0, 235, 195).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def _export_cutout_sheet(vkey: str, records: List[Dict[str, Any]], out_path: Path) -> None:
    tiles = []
    tile_h, tile_w = 240, 200
    for rec in records[:10]:
        rp = rec.get("rgba_path")
        canvas = np.full((tile_h + 44, tile_w, 3), 24, dtype=np.uint8)
        if rp and Path(rp).exists():
            im = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim >= 3 and im.shape[2] == 4:
                ih, iw = im.shape[:2]
                scale = min((tile_w - 16) / max(1, iw), (tile_h - 16) / max(1, ih))
                nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
                resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
                alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
                fg_bgr = resized[:, :, :3].astype(np.float32)
                bg = _make_checkerboard(nh, nw).astype(np.float32)
                comp = np.clip(fg_bgr * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
                ox, oy = (tile_w - nw) // 2, (tile_h - nh) // 2
                canvas[oy:oy + nh, ox:ox + nw] = comp
        lbl = f"{rec['category']} ({rec['conf']:.2f})"
        mdl = f"{rec['seg_model'][:14]}"
        cv2.putText(canvas, lbl[:22], (6, tile_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1)
        cv2.putText(canvas, mdl, (6, tile_h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 220, 160), 1)
        tiles.append(canvas)
    if tiles:
        sheet = np.hstack(tiles)
        cv2.imwrite(str(out_path), sheet)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    CUTOUT_VIS_DIR.mkdir(parents=True, exist_ok=True)
    if EVAL_DIR.exists():
        shutil.rmtree(EVAL_DIR)
    for sub in ("frames", "crops", "cutouts_rgba", "masks", "verifications"):
        (EVAL_DIR / sub).mkdir(parents=True, exist_ok=True)

    db_path = EVAL_DIR / "phase7_final.db"
    orig_storage = settings.storage_dir
    settings.storage_dir = EVAL_DIR
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"
    videos = [
        ("job69_whatsapp", whatsapp),
        ("bottle_1", lasot / "bottle-1.mp4"),
        ("bottle_2", lasot / "bottle-2.mp4"),
        ("cup_1", lasot / "cup-1.mp4"),
        ("cup_2", lasot / "cup-2.mp4"),
    ]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    worker = PersistentVideoWorker(session_factory=SessionLocal)
    results: Dict[str, Any] = {}
    try:
        for vkey, vpath in videos:
            with SessionLocal() as db:
                job = VideoJob(
                    filename=f"p7_{vpath.name}",
                    original_filename=vpath.name,
                    file_path=str(vpath.resolve()),
                    file_size_bytes=vpath.stat().st_size,
                    status=JobStatus.PENDING,
                    current_stage="QUEUED",
                    processing_params_json={
                        "target_fps": 4.0,
                        "max_sampled_frames": settings.default_max_sampled_frames,
                        "conf_threshold": settings.yolo_default_conf,
                        "iou_threshold": settings.yolo_default_iou,
                        "only_product_candidates": True,
                        "catalog_mode": CatalogMode.PACKAGED_PRODUCTS.value,
                        "detector_mode": "coco_seg",
                        "top_k_per_track": 2,
                    },
                )
                db.add(job)
                db.commit()
                db.refresh(job)
                jid = int(job.id)

            assert worker.claim_job(SessionLocal(), jid, lock_owner="phase7-final")
            worker.execute_claimed_job(jid)

            with SessionLocal() as db:
                j = db.get(VideoJob, jid)
                obs = list(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == jid)).all())
                prods = list(
                    db.scalars(
                        select(Product).where(Product.primary_video_job_id == jid, Product.is_archived.is_(False))
                    ).all()
                )
                dups = list(db.scalars(select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == jid)).all())

                prod_details = []
                usable = 0
                for p in prods:
                    rep = db.get(ProductObservation, p.representative_observation_id) if p.representative_observation_id else None
                    rp = rep.rgba_asset_path if rep else p.representative_image_path
                    is_usable = False
                    cov = 0.0
                    if rp and Path(rp).exists():
                        im = cv2.imread(rp, cv2.IMREAD_UNCHANGED)
                        if im is not None and im.ndim >= 3 and im.shape[2] == 4:
                            val = HybridSegmentationService.evaluate_mask_validity(im[:, :, 3].astype(np.float32) / 255.0)
                            cov = val.coverage_ratio
                            if val.is_valid and val.coverage_ratio >= 0.03:
                                is_usable = True
                                usable += 1
                    prod_details.append(
                        {
                            "id": p.id,
                            "name": p.canonical_name,
                            "category": p.category,
                            "conf": round(float(p.overall_confidence), 3),
                            "review_status": p.review_status.value if hasattr(p.review_status, "value") else str(p.review_status),
                            "seg_model": rep.segmentation_model_used if rep else "unknown",
                            "usable_cutout": is_usable,
                            "mask_coverage": round(cov, 4),
                            "rgba_path": rp,
                        }
                    )

                sheet_path = CUTOUT_VIS_DIR / f"{vkey}_cutouts.png"
                _export_cutout_sheet(vkey, prod_details, sheet_path)

                results[vkey] = {
                    "job_id": jid,
                    "status": j.status.value if hasattr(j.status, "value") else str(j.status),
                    "sampled_frames": j.sampled_frames,
                    "raw_detections": len(obs),
                    "tracks": j.tracks_count,
                    "catalog_products": len(prods),
                    "usable_cutouts": usable,
                    "ambiguous_duplicates": sum(1 for d in dups if d.decision == "AMBIGUOUS_NEEDS_REVIEW"),
                    "auto_merged_duplicates": sum(1 for d in dups if d.decision == "AUTO_MERGED"),
                    "processing_time_sec": j.processing_time_sec,
                    "categories": dict(Counter(p.category for p in prods)),
                    "cutout_sheet": str(sheet_path),
                    "products": prod_details,
                }
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    finally:
        settings.storage_dir = orig_storage
        engine.dispose()
        del worker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "yolo_seg_checkpoint": str(settings.yolo_seg_checkpoint.name),
            "tracker_config": Path(settings.yolo_tracker_config).name,
            "sam2_checkpoint": str(settings.sam2_checkpoint.name),
            "enable_sam2_refinement": settings.enable_sam2_refinement,
            "max_sampled_frames": settings.default_max_sampled_frames,
            "conf_threshold": settings.yolo_default_conf,
            "iou_threshold": settings.yolo_default_iou,
        },
        "peak_vram_mb": peak_vram_mb,
        "videos": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[DONE] Phase 7 peak_vram_mb =", peak_vram_mb)
    for vk, rv in results.items():
        print(f"  {vk:16s} | frames={rv['sampled_frames']:2d} | raw={rv['raw_detections']:3d} | trk={rv['tracks']:2d} | prods={rv['catalog_products']:2d} | usable={rv['usable_cutouts']:2d} | amb={rv['ambiguous_duplicates']:2d} | t={rv['processing_time_sec']:5.2f}s | cats={rv['categories']}")


if __name__ == "__main__":
    main()
