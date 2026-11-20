"""
V3 Ablation Script for Phase 3 (Semantic Proxy Clarification), Phase 4 (YOLO vs SAM 2.1 Mask Quality),
and Phase 6 (OCR Preprocessing & Multi-Frame Frame Selection).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402

import backend.app.config  # noqa: E402, F401
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402
from backend.app.services.understanding_engine import ProductUnderstandingEngine  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase3_4_6_v3_ablation.json"


def _boundary_grad(img_bgr: np.ndarray, mask_bin: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    edge = cv2.morphologyEx(mask_bin.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return round(float(np.mean(grad[edge])), 4) if np.any(edge) else 0.0


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Phase 3 Ablation: Crop-level zero-shot semantic clarification using GroundingDINO vs YOLOE ---
    # Test specifically on P4 (INDIA OPTICALS eyewear case -> COCO 'remote'),
    # P9 (bottle_2 leather coaster -> COCO 'cell phone'),
    # P17 (cup_1 retail blister pack -> COCO 'cell phone'),
    # P1 (Mirinda bottle), P3 (thermos bottle)
    crop_dir = PROJECT_ROOT / "outputs" / "verification" / "phase7_eval_tmp" / "crops"
    test_crops = sorted([
        ("wa_P1_bottle_mirinda", crop_dir / "job1_obs31_t2_f414_crop.png", "bottle"),
        ("wa_P3_bottle_thermos", crop_dir / "job1_obs36_t4_f18_crop.png", "bottle"),
        ("wa_P4_eyewear_case", crop_dir / "job1_obs77_t10_f72_crop.png", "remote"),
        ("wa_P6_keyboard", crop_dir / "job1_obs96_t31_f360_crop.png", "keyboard"),
        ("b2_P9_coaster", crop_dir / "job3_obs188_t5_f22_crop.png", "cell phone"),
        ("c1_P17_blister_pack", crop_dir / "job4_obs444_t13_f10_crop.png", "cell phone"),
        ("c1_P10_off_mug", crop_dir / "job4_obs262_t2_f22_crop.png", "cup"),
    ])

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    gd_id = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to(device)
    gd.eval()

    # Semantic candidate sets tailored per suspicious proxy class
    proxy_prompts = {
        "cell phone": "cell phone. smartphone. coaster. leather mat. packaged retail product. phone case box.",
        "remote": "tv remote control. eyewear case. glasses case. charger. power adapter.",
        "mouse": "computer mouse. eyewear case. glasses case. charger. power adapter.",
        "bottle": "water bottle. soda bottle. thermos flask.",
        "cup": "coffee mug. ceramic cup.",
        "keyboard": "computer keyboard.",
    }
    phase3_results = []
    for name, cpath, coco_cls in test_crops:
        if not cpath.exists():
            continue
        pil = Image.open(cpath).convert("RGB")
        txt = proxy_prompts.get(coco_cls, f"{coco_cls}. product.")
        t0 = time.perf_counter()
        inp = proc(images=pil, text=txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inp)
        parsed = proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.22, text_threshold=0.22, target_sizes=torch.tensor([pil.size[::-1]], device=device)
        )[0]
        dt = (time.perf_counter() - t0) * 1000.0
        lbls = parsed.get("text_labels", parsed.get("labels", []))
        hits = [(str(l), round(float(s), 3)) for l, s in zip(lbls, parsed["scores"].tolist())]
        phase3_results.append({"name": name, "coco_cls": coco_cls, "ms": round(dt, 1), "gdino_crop_hits": hits})

    del gd, proc
    torch.cuda.empty_cache()

    # --- Phase 6 Ablation: Test sharp front-facing video frames vs rep crops for OCR ---
    ue = ProductUnderstandingEngine(min_ocr_confidence=0.35)
    reader = ue.reader
    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"

    ocr_probe_frames = [
        ("WA_mirinda_f36", whatsapp, 36, [463, 0, 644, 529]),
        ("WA_eyewear_f72", whatsapp, 72, [221, 424, 409, 565]),
        ("b2_bottle_f38", lasot / "bottle-2.mp4", 38, [400, 304, 1279, 634]),
        ("c1_off_mug_f22", lasot / "cup-1.mp4", 22, [580, 506, 730, 712]),
    ]
    phase6_results = []
    for key, vp, fi, box in ocr_probe_frames:
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            continue
        x1, y1, x2, y2 = box
        crop = fr[max(0, y1):y2, max(0, x1):x2]
        h, w = crop.shape[:2]

        # Test: 1) Raw, 2) 2x Bicubic Raw, 3) 2x + CLAHE, 4) 2x + 90 deg rotations
        r_raw = [(t, round(float(c), 3)) for _, t, c in reader.readtext(crop, detail=1, paragraph=False) if c >= 0.35]
        up = crop if min(h, w) >= 320 else cv2.resize(crop, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        r_up = [(t, round(float(c), 3)) for _, t, c in reader.readtext(up, detail=1, paragraph=False) if c >= 0.35]

        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        clahe_img = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        r_clahe = [(t, round(float(c), 3)) for _, t, c in reader.readtext(clahe_img, detail=1, paragraph=False) if c >= 0.35]

        # Slight unsharp mask on upscaled image for slightly blurry angled text (INDIA OPTICALS)
        blur = cv2.GaussianBlur(up, (0, 0), 1.2)
        sharp = cv2.addWeighted(up, 1.5, blur, -0.5, 0)
        r_sharp = [(t, round(float(c), 3)) for _, t, c in reader.readtext(sharp, detail=1, paragraph=False) if c >= 0.35]

        r_rot = []
        for ang, rc in ((90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            rm = cv2.rotate(up, rc)
            hits = [(t, round(float(c), 3), ang) for _, t, c in reader.readtext(rm, detail=1, paragraph=False) if c >= 0.45]
            r_rot.extend(hits)

        phase6_results.append({
            "key": key,
            "crop_shape": [h, w],
            "raw": r_raw,
            "up_2x": r_up,
            "up_clahe": r_clahe,
            "up_unsharp": r_sharp,
            "rot_90_270": r_rot,
        })

    # --- Phase 4 Ablation: Compare YOLO11s-seg vs SAM 2.1-b multi-mask & padded-prompt on tricky masks ---
    from ultralytics import SAM, YOLO
    y11 = YOLO(str(PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"))
    sam = SAM(str(PROJECT_ROOT / "checkpoints" / "sam2.1_b.pt"))

    seg_cases = [
        ("bottle1_f8_clear", lasot / "bottle-1.mp4", 8),
        ("cup2_f20_glass", lasot / "cup-2.mp4", 20),
        ("wa_f36_mirinda_thermos", whatsapp, 36),
        ("wa_f360_keyboard_border", whatsapp, 360),
    ]
    phase4_results = []
    for skey, vp, fi in seg_cases:
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            continue
        H, W = fr.shape[:2]
        yr = y11.predict(fr, conf=0.20, iou=0.55, agnostic_nms=True, imgsz=640, device=device, verbose=False, retina_masks=True)[0]
        if yr.boxes is None or yr.masks is None:
            continue
        for i in range(len(yr.boxes)):
            cn = str(y11.names[int(yr.boxes.cls[i].item())])
            if cn in {"person", "couch", "dining table", "laptop"}:
                continue
            bx = yr.boxes.xyxy[i].cpu().numpy().tolist()
            ym = cv2.resize(yr.masks.data[i].cpu().numpy().astype(np.float32), (W, H)) >= 0.5
            x1, y1, x2, y2 = [int(round(v)) for v in bx]
            rx1, ry1 = max(0, x1 - 4), max(0, y1 - 4)
            rx2, ry2 = min(W, x2 + 4), min(H, y2 + 4)

            sr = sam.predict(source=fr, bboxes=[bx], verbose=False)[0]
            if sr.masks is None or len(sr.masks.data) == 0:
                continue
            sm = cv2.resize(sr.masks.data[0].cpu().numpy().astype(np.float32), (W, H)) >= 0.5

            ym_roi = ym[ry1:ry2, rx1:rx2]
            sm_roi = sm[ry1:ry2, rx1:rx2]
            y_val = HybridSegmentationService.evaluate_mask_validity(ym_roi.astype(np.float32))
            s_val = HybridSegmentationService.evaluate_mask_validity(sm_roi.astype(np.float32))
            iou_ys = HybridSegmentationService.compute_binary_iou(ym_roi.astype(np.float32), sm_roi.astype(np.float32))
            phase4_results.append({
                "case": skey,
                "class": cn,
                "yolo_valid": y_val.is_valid,
                "yolo_cov": y_val.coverage_ratio,
                "yolo_border": y_val.border_leakage_ratio,
                "yolo_grad": _boundary_grad(fr[ry1:ry2, rx1:rx2], ym_roi),
                "sam_valid": s_val.is_valid,
                "sam_cov": s_val.coverage_ratio,
                "sam_border": s_val.border_leakage_ratio,
                "sam_grad": _boundary_grad(fr[ry1:ry2, rx1:rx2], sm_roi),
                "yolo_sam_iou": round(iou_ys, 4),
            })

    OUT_PATH.write_text(
        json.dumps({"phase3_semantic_crops": phase3_results, "phase4_yolo_vs_sam2": phase4_results, "phase6_ocr": phase6_results}, indent=2),
        encoding="utf-8",
    )
    print("=== PHASE 3 ===")
    for p3 in phase3_results:
        print(" ", p3["name"], p3["coco_cls"], "->", p3["gdino_crop_hits"])
    print("=== PHASE 6 ===")
    for p6 in phase6_results:
        print(" ", p6["key"], "raw=", p6["raw"], "| 2x=", p6["up_2x"], "| clahe=", p6["up_clahe"], "| sharp=", p6["up_unsharp"], "| rot=", p6["rot_90_270"])
    print("[DONE] Saved ->", OUT_PATH)


if __name__ == "__main__":
    main()
