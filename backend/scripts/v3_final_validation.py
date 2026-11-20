"""
VisionExtract V3 Final End-to-End Validation & Visual Audit Exporter
(`backend/scripts/v3_final_validation.py`).

Preserves all V2 baselines (`phase7_final_validation.json`, `phase8_visual_audit/`, historical DB)
and evaluates the V3 pipeline on all 5 real evaluation videos:
  1. `job69_whatsapp`
  2. `bottle-1.mp4`
  3. `bottle-2.mp4`
  4. `cup-1.mp4`
  5. `cup-2.mp4`

Outputs:
- `outputs/verification/v3_final_validation.json`
- `outputs/verification/v3_cutouts/<video>_cutouts.png`
- `outputs/verification/v3_visual_audit/<job>_audit_sheet.jpg` & `v3_visual_audit.json`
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
from typing import Any, Dict, List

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
    OCRResultRecord,
    Product,
    ProductObservation,
    VideoJob,
    JobStatus,
)
from backend.app.services.catalog_eligibility import CatalogMode  # noqa: E402
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.job_worker import PersistentVideoWorker  # noqa: E402

OUT_JSON = PROJECT_ROOT / "outputs" / "verification" / "v3_final_validation.json"
EVAL_DIR = PROJECT_ROOT / "outputs" / "verification" / "v3_eval_tmp"
CUTOUT_VIS_DIR = PROJECT_ROOT / "outputs" / "verification" / "v3_cutouts"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "verification" / "v3_visual_audit"


def _make_checkerboard(h: int, w: int) -> np.ndarray:
    grid = np.indices((h, w)).sum(axis=0) // 10 % 2
    bg = np.where(grid[:, :, None] == 0, 235, 195).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def _export_cutout_sheet(records: List[Dict[str, Any]], out_path: Path) -> None:
    tiles = []
    tile_h, tile_w = 240, 210
    for rec in records[:12]:
        rp = rec.get("rgba_path")
        canvas = np.full((tile_h + 56, tile_w, 3), 24, dtype=np.uint8)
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
        lbl = f"{rec['category'][:18]} ({rec['conf']:.2f})"
        mdl = f"{rec['seg_model'][:16]}"
        br = f"brand={rec.get('brand', 'unknown')}"[:22]
        cv2.putText(canvas, lbl, (6, tile_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)
        cv2.putText(canvas, mdl, (6, tile_h + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 220, 160), 1)
        cv2.putText(canvas, br, (6, tile_h + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 200, 255), 1)
        tiles.append(canvas)
    if tiles:
        sheet = np.hstack(tiles)
        cv2.imwrite(str(out_path), sheet)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    CUTOUT_VIS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if EVAL_DIR.exists():
        shutil.rmtree(EVAL_DIR)
    for sub in ("frames", "crops", "cutouts_rgba", "masks", "verifications"):
        (EVAL_DIR / sub).mkdir(parents=True, exist_ok=True)

    db_path = EVAL_DIR / "v3_final.db"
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
    audit_summary: Dict[str, Any] = {}
    palette = [
        (0, 220, 120), (255, 160, 40), (80, 180, 255), (255, 90, 210),
        (90, 255, 255), (255, 220, 50), (180, 120, 255), (100, 255, 170),
        (255, 130, 100), (140, 210, 255),
    ]

    try:
        for vkey, vpath in videos:
            with SessionLocal() as db:
                job = VideoJob(
                    filename=f"v3_{vpath.name}",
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

            assert worker.claim_job(SessionLocal(), jid, lock_owner="v3-final")
            worker.execute_claimed_job(jid)

            with SessionLocal() as db:
                j = db.get(VideoJob, jid)
                obs = list(db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == jid)).all())
                prods = list(
                    db.scalars(
                        select(Product)
                        .where(Product.primary_video_job_id == jid, Product.is_archived.is_(False))
                        .order_by(Product.id.asc())
                    ).all()
                )
                dups = list(db.scalars(select(DuplicateCandidate).where(DuplicateCandidate.video_job_id == jid)).all())

                prod_details = []
                usable = 0
                cards = []
                audit_items = []

                for idx, p in enumerate(prods):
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

                    ocr_rows = list(
                        db.scalars(select(OCRResultRecord).where(OCRResultRecord.product_id == p.id)).all()
                    )
                    ocr_summary = [f"{r.raw_text} ({r.confidence:.2f})" for r in ocr_rows]

                    prod_details.append(
                        {
                            "id": p.id,
                            "name": p.canonical_name,
                            "category": p.category,
                            "brand": p.brand,
                            "conf": round(float(p.overall_confidence), 3),
                            "review_status": p.review_status.value if hasattr(p.review_status, "value") else str(p.review_status),
                            "seg_model": rep.segmentation_model_used if rep else "unknown",
                            "usable_cutout": is_usable,
                            "mask_coverage": round(cov, 4),
                            "ocr_tokens": ocr_summary,
                            "detected_text_summary": p.detected_text_summary,
                            "rgba_path": rp,
                        }
                    )

                    if rep is not None and rep.source_frame_path and Path(rep.source_frame_path).exists():
                        color = palette[idx % len(palette)]
                        src_img = cv2.imread(str(rep.source_frame_path))
                        sh, sw = src_img.shape[:2]
                        x1, y1, x2, y2 = [int(round(v)) for v in (rep.bbox_x1, rep.bbox_y1, rep.bbox_x2, rep.bbox_y2)]
                        ann = src_img.copy()
                        cv2.rectangle(ann, (max(0, x1), max(0, y1)), (min(sw - 1, x2), min(sh - 1, y2)), color, 4)
                        for peer in obs:
                            if peer.frame_index == rep.frame_index and peer.id != rep.id:
                                px1, py1, px2, py2 = [int(round(v)) for v in (peer.bbox_x1, peer.bbox_y1, peer.bbox_x2, peer.bbox_y2)]
                                cv2.rectangle(ann, (px1, py1), (px2, py2), (160, 160, 160), 1)
                                cv2.putText(ann, f"{peer.coco_class_name}:{peer.processing_status[:4]}", (px1, max(14, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)
                        tag = f"P{p.id} T{rep.track_id} {p.category} ({rep.detection_confidence:.2f}) f={rep.frame_index} [{rep.segmentation_model_used}]"
                        cv2.putText(ann, tag, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                        th = 260
                        ann_w = int(round(sw * (th / max(1, sh))))
                        p1 = cv2.resize(ann, (ann_w, th), interpolation=cv2.INTER_AREA)
                        if rp and Path(rp).exists():
                            im4 = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
                            ih, iw = im4.shape[:2]
                            cw = max(80, int(round(iw * (th / max(1, ih)))))
                            r4 = cv2.resize(im4, (cw, th), interpolation=cv2.INTER_AREA)
                            a = r4[:, :, 3:4].astype(np.float32) / 255.0
                            comp = np.clip(r4[:, :, :3].astype(np.float32) * a + _make_checkerboard(th, cw).astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
                        else:
                            comp = np.zeros((th, 160, 3), dtype=np.uint8)
                        cards.append(np.hstack([p1, comp]))

                        trk_obs = sorted([o for o in obs if o.track_id == rep.track_id], key=lambda x: x.frame_index)
                        audit_items.append(
                            {
                                "product_id": p.id,
                                "name": p.canonical_name,
                                "category": p.category,
                                "brand": p.brand,
                                "track_id": rep.track_id,
                                "track_len": len(trk_obs),
                                "rep_frame": rep.frame_index,
                                "rep_conf": round(float(rep.detection_confidence), 3),
                                "seg_model": rep.segmentation_model_used,
                                "agreement_iou": rep.segmentation_iou_agreement,
                                "ocr": ocr_summary,
                                "track_classes": list({o.coco_class_name for o in trk_obs}),
                            }
                        )

                if cards:
                    max_w = max(c.shape[1] for c in cards)
                    padded = [
                        np.hstack([c, np.zeros((c.shape[0], max_w - c.shape[1], 3), dtype=np.uint8)]) if c.shape[1] < max_w else c
                        for c in cards
                    ]
                    cv2.imwrite(str(AUDIT_DIR / f"job{jid}_{vkey}_audit_sheet.jpg"), np.vstack(padded))

                sheet_path = CUTOUT_VIS_DIR / f"{vkey}_cutouts.png"
                _export_cutout_sheet(prod_details, sheet_path)

                audit_summary[vkey] = {
                    "job_id": jid,
                    "catalog_count": len(audit_items),
                    "products": audit_items,
                }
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
                    "ocr_products": sum(1 for pr in prod_details if pr["ocr_tokens"]),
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

    (AUDIT_DIR / "v3_visual_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "yolo_seg_checkpoint": str(settings.yolo_seg_checkpoint.name),
            "tracker_config": Path(settings.yolo_tracker_config).name,
            "sam2_checkpoint": str(settings.sam2_checkpoint.name),
            "enable_sam2_refinement": settings.enable_sam2_refinement,
            "enable_openvocab_fallback": settings.enable_openvocab_fallback,
            "openvocab_checkpoint": str(settings.openvocab_checkpoint.name),
            "openvocab_conf_threshold": settings.openvocab_conf_threshold,
            "enable_v3_reconciliation": settings.enable_v3_reconciliation,
            "max_sampled_frames": settings.default_max_sampled_frames,
            "conf_threshold": settings.yolo_default_conf,
            "iou_threshold": settings.yolo_default_iou,
        },
        "peak_vram_mb": peak_vram_mb,
        "videos": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[DONE] V3 Final Validation peak_vram_mb =", peak_vram_mb)
    for vk, rv in results.items():
        print(
            f"  {vk:16s} | frames={rv['sampled_frames']:2d} | raw={rv['raw_detections']:3d} | trk={rv['tracks']:2d} "
            f"| prods={rv['catalog_products']:2d} | usable={rv['usable_cutouts']:2d} | ocr_p={rv['ocr_products']:2d} "
            f"| amb={rv['ambiguous_duplicates']:2d} | merged={rv['auto_merged_duplicates']:2d} "
            f"| t={rv['processing_time_sec']:5.2f}s | cats={rv['categories']}"
        )


if __name__ == "__main__":
    main()
