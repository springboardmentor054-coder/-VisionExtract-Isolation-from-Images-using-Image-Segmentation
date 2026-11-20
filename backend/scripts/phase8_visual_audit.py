"""
Phase 8 CPU-only Visual Audit Exporter (`backend/scripts/phase8_visual_audit.py`).

Reads the persisted `phase7_final.db` catalog products and representative observations,
draws bounding boxes + track/category/confidence annotations directly onto the actual
source frames (plus side-by-side SAM 2 cutout tiles), and saves inspection sheets to
`outputs/verification/phase8_visual_audit/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from backend.app.models.entities import Product, ProductObservation, VideoJob  # noqa: E402

DB_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase7_eval_tmp" / "phase7_final.db"
OUT_DIR = PROJECT_ROOT / "outputs" / "verification" / "phase8_visual_audit"


def _checker(h: int, w: int) -> np.ndarray:
    grid = np.indices((h, w)).sum(axis=0) // 10 % 2
    bg = np.where(grid[:, :, None] == 0, 235, 195).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    audit_summary = {}
    palette = [
        (0, 220, 120), (255, 160, 40), (80, 180, 255), (255, 90, 210),
        (90, 255, 255), (255, 220, 50), (180, 120, 255), (100, 255, 170),
        (255, 130, 100), (140, 210, 255),
    ]

    with SessionLocal() as db:
        jobs = list(db.scalars(select(VideoJob).order_by(VideoJob.id.asc())).all())
        for job in jobs:
            prods = list(
                db.scalars(
                    select(Product)
                    .where(Product.primary_video_job_id == job.id, Product.is_archived.is_(False))
                    .order_by(Product.id.asc())
                ).all()
            )
            obs_all = list(
                db.scalars(select(ProductObservation).where(ProductObservation.video_job_id == job.id)).all()
            )
            items = []
            cards = []

            for idx, p in enumerate(prods):
                rep = db.get(ProductObservation, p.representative_observation_id) if p.representative_observation_id else None
                if rep is None:
                    continue
                color = palette[idx % len(palette)]
                box = [float(rep.bbox_x1), float(rep.bbox_y1), float(rep.bbox_x2), float(rep.bbox_y2)]
                src_path = Path(rep.source_frame_path) if rep.source_frame_path else None
                rgba_path = Path(rep.rgba_asset_path) if rep.rgba_asset_path else None

                # Build side-by-side card: [annotated source frame | tight crop | SAM2 cutout]
                if src_path and src_path.exists():
                    src_img = cv2.imread(str(src_path))
                    sh, sw = src_img.shape[:2]
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    ann = src_img.copy()
                    cv2.rectangle(ann, (max(0, x1), max(0, y1)), (min(sw - 1, x2), min(sh - 1, y2)), color, 4)
                    # Draw other peer detections on that exact frame in thin gray for context
                    for peer in obs_all:
                        if peer.frame_index == rep.frame_index and peer.id != rep.id:
                            px1, py1, px2, py2 = [int(round(v)) for v in (peer.bbox_x1, peer.bbox_y1, peer.bbox_x2, peer.bbox_y2)]
                            cv2.rectangle(ann, (px1, py1), (px2, py2), (160, 160, 160), 1)
                            cv2.putText(ann, f"{peer.coco_class_name}:{peer.processing_status[:4]}", (px1, max(14, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)
                    tag = f"P{p.id} T{rep.track_id} {p.category} ({rep.detection_confidence:.2f}) f={rep.frame_index} [{rep.segmentation_model_used}]"
                    cv2.putText(ann, tag, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2)
                    cv2.imwrite(str(OUT_DIR / f"job{job.id}_{job.original_filename}_P{p.id}_{p.category.replace(' ', '_')}_src.jpg"), ann)

                    # Compact comparison tile (height=260)
                    th = 260
                    ann_w = int(round(sw * (th / max(1, sh))))
                    p1 = cv2.resize(ann, (ann_w, th), interpolation=cv2.INTER_AREA)

                    if rgba_path and rgba_path.exists():
                        im4 = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
                        ih, iw = im4.shape[:2]
                        cw = max(80, int(round(iw * (th / max(1, ih)))))
                        r4 = cv2.resize(im4, (cw, th), interpolation=cv2.INTER_AREA)
                        a = r4[:, :, 3:4].astype(np.float32) / 255.0
                        comp = np.clip(r4[:, :, :3].astype(np.float32) * a + _checker(th, cw).astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
                    else:
                        comp = np.zeros((th, 160, 3), dtype=np.uint8)
                    card = np.hstack([p1, comp])
                    cards.append(card)

                # Inspect track history for this product
                trk_obs = sorted([o for o in obs_all if o.track_id == rep.track_id], key=lambda x: x.frame_index)
                items.append(
                    {
                        "product_id": p.id,
                        "name": p.canonical_name,
                        "category": p.category,
                        "track_id": rep.track_id,
                        "track_len": len(trk_obs),
                        "rep_frame": rep.frame_index,
                        "rep_conf": round(float(rep.detection_confidence), 3),
                        "rep_bbox": [round(v, 1) for v in box],
                        "seg_model": rep.segmentation_model_used,
                        "agreement_iou": rep.segmentation_iou_agreement,
                        "needs_review": rep.needs_review,
                        "review_reason": rep.review_reason,
                        "ocr": rep.ocr_raw_text,
                        "track_classes": list({o.coco_class_name for o in trk_obs}),
                        "track_frames": [o.frame_index for o in trk_obs],
                    }
                )

            if cards:
                max_w = max(c.shape[1] for c in cards)
                padded = []
                for c in cards:
                    if c.shape[1] < max_w:
                        pad = np.zeros((c.shape[0], max_w - c.shape[1], 3), dtype=np.uint8)
                        c = np.hstack([c, pad])
                    padded.append(c)
                sheet = np.vstack(padded)
                cv2.imwrite(str(OUT_DIR / f"job{job.id}_{Path(job.original_filename).stem}_audit_sheet.jpg"), sheet)

            audit_summary[job.original_filename] = {
                "job_id": job.id,
                "catalog_count": len(items),
                "context_or_noise_tracks": [
                    {
                        "track_id": tid,
                        "status": next(o.processing_status for o in obs_all if o.track_id == tid),
                        "classes": list({o.coco_class_name for o in obs_all if o.track_id == tid}),
                        "count": sum(1 for o in obs_all if o.track_id == tid),
                        "max_conf": round(max(o.detection_confidence for o in obs_all if o.track_id == tid), 3),
                        "reason": next((o.review_reason for o in obs_all if o.track_id == tid and o.review_reason), None),
                    }
                    for tid in sorted({o.track_id for o in obs_all if o.track_id not in {it["track_id"] for it in items}})
                ],
                "products": items,
            }

    (OUT_DIR / "phase8_visual_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print("[DONE] Exported visual audit sheets ->", OUT_DIR)


if __name__ == "__main__":
    main()
