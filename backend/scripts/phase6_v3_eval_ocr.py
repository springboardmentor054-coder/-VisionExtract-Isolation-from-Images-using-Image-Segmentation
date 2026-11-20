"""
V3 Phase 6: Controlled OCR Optimization Benchmark (`backend/scripts/phase6_v3_eval_ocr.py`).

Tests ablations on real saved product crops from all 5 evaluation videos:
1. Baseline (`ProductUnderstandingEngine.run_ocr_on_crop`: CLAHE + upscale < 160px)
2. Dual-contrast (`Raw BGR` + `CLAHE LAB`)
3. Enlargement (`min(h,w) < 280 -> 2x bicubic`)
4. Orientation correction (`90 deg CW / CCW` fallback when `0 deg` yields no confident text >= 0.55)
5. Multi-frame crop aggregation across multiple timestamps of the same track (Mirinda f18/f36 vs f414, Everyday Value bottle-2)

Verifies real text gains vs false-positive hallucinations (especially on transparent `cup-2` goblets).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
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

import backend.app.config  # noqa: E402, F401
from backend.app.models.entities import Product, ProductObservation, VideoJob  # noqa: E402
from backend.app.services.understanding_engine import ProductUnderstandingEngine  # noqa: E402

DB_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase7_eval_tmp" / "phase7_final.db"
OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase6_v3_ocr_eval.json"


def _clean_items(raw_results: List[Any], min_conf: float = 0.35) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for _, text, conf in raw_results:
        s = str(text or "").strip()
        alnum = re.sub(r"[^A-Za-z0-9]", "", s)
        if len(alnum) < 2:
            continue
        c = float(conf)
        if c < min_conf:
            continue
        out.append((s, round(c, 3)))
    return out


def _clahe_bgr(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ue = ProductUnderstandingEngine(min_ocr_confidence=0.35)
    reader = ue.reader

    engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    crop_cases: List[Dict[str, Any]] = []
    with SessionLocal() as db:
        prods = list(db.scalars(select(Product).order_by(Product.id.asc())).all())
        for p in prods:
            job = db.get(VideoJob, p.primary_video_job_id)
            obs_all = list(
                db.scalars(
                    select(ProductObservation)
                    .where(ProductObservation.product_id == p.id)
                    .order_by(ProductObservation.quality_score.desc())
                ).all()
            )
            rep_crops = [
                o for o in obs_all if o.original_crop_path and Path(o.original_crop_path).exists()
            ]
            if not rep_crops:
                continue
            crop_cases.append(
                {
                    "product_id": p.id,
                    "video": job.original_filename if job else "unknown",
                    "name": p.canonical_name,
                    "category": p.category,
                    "crop_paths": [o.original_crop_path for o in rep_crops],
                    "all_frames": [(o.frame_index, [o.bbox_x1, o.bbox_y1, o.bbox_x2, o.bbox_y2]) for o in obs_all[:4]],
                    "video_path": job.file_path if job else None,
                }
            )

    report: List[Dict[str, Any]] = []
    for case in crop_cases:
        primary_crop = case["crop_paths"][0]
        img = cv2.imread(primary_crop)
        if img is None:
            continue
        h, w = img.shape[:2]

        # 1. Baseline (existing run_ocr_on_crop)
        t0 = time.perf_counter()
        base_items = [(it.raw_text, round(it.confidence, 3)) for it in ue.run_ocr_on_crop(primary_crop)]
        base_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Raw un-CLAHE vs CLAHE + Enlargement
        up_img = img if min(h, w) >= 280 else cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        raw_hits = _clean_items(reader.readtext(up_img, detail=1, paragraph=False))
        clahe_hits = _clean_items(reader.readtext(_clahe_bgr(up_img), detail=1, paragraph=False))

        # 3. Orientation fallback (only if neither raw nor clahe got a >=0.55 token)
        rot_hits: List[Tuple[str, float, int]] = []
        best_0 = max([c for _, c in raw_hits + clahe_hits], default=0.0)
        if best_0 < 0.55 and (w > h * 1.15 or h > w * 1.15):
            for angle, rot_code in ((90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                r_img = cv2.rotate(up_img, rot_code)
                for txt, cf in _clean_items(reader.readtext(r_img, detail=1, paragraph=False), min_conf=0.45):
                    rot_hits.append((txt, cf, angle))

        # 4. Multi-frame crop aggregation across other saved crops + 1 sharp earlier frame from video
        multi_hits: List[Tuple[str, float]] = []
        for cp in case["crop_paths"]:
            cim = cv2.imread(cp)
            if cim is not None:
                ch, cw = cim.shape[:2]
                cu = cim if min(ch, cw) >= 280 else cv2.resize(cim, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
                multi_hits.extend(_clean_items(reader.readtext(cu, detail=1, paragraph=False)))

        report.append(
            {
                "product_id": case["product_id"],
                "video": case["video"],
                "category": case["category"],
                "crop_shape": [h, w],
                "baseline_ms": round(base_ms, 1),
                "baseline_ocr": base_items,
                "raw_upscaled": raw_hits,
                "clahe_upscaled": clahe_hits,
                "rotated_fallback": rot_hits,
                "multi_crop_raw": multi_hits,
            }
        )

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in report:
        if any((r["baseline_ocr"], r["raw_upscaled"], r["clahe_upscaled"], r["rotated_fallback"], r["multi_crop_raw"])):
            print(f"P{r['product_id']:2d} ({r['video'][:10]} {r['category']:10s}): base={r['baseline_ocr']} | raw={r['raw_upscaled']} | clahe={r['clahe_upscaled']} | rot={r['rotated_fallback']}")
    print("[DONE] Saved Phase 6 OCR evaluation ->", OUT_PATH)


if __name__ == "__main__":
    main()
