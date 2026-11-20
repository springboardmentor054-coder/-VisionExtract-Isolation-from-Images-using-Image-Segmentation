"""
V3 Phase 2: Open-Vocabulary Detector Feasibility & Benchmark (`backend/scripts/phase2_v3_eval_openvocab.py`).

Evaluates on identical representative keyframes across all 5 real videos:
- A. Existing `YOLO11s-seg` (`checkpoints/yolo11s-seg.pt`)
- B1. `YOLOE-11s-seg` (`checkpoints/yoloe-11s-seg.pt`, MobileCLIP-B-LT text encoder)
- B2. `Grounding DINO Tiny` (`IDEA-Research/grounding-dino-tiny` via `transformers`)
- C. Hybrid `YOLO11s-seg` + targeted open-vocabulary fallback on unresolved keyframes / semantic clarification

Measures per-frame inference latency (ms), peak CUDA VRAM (MB), target product recovery
(`electric kettle`, `power adapter`, `eyewear case`, `bottle-1`, `bottle-2`, `cup-1`, `cup-2`),
new false positives (e.g., leather coaster), localization clarity, and downstream SAM 2.1-b mask validity.
"""

from __future__ import annotations

import gc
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
from ultralytics import SAM, YOLO, YOLOE  # noqa: E402
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService  # noqa: E402

OUT_PATH = PROJECT_ROOT / "outputs" / "verification" / "phase2_v3_openvocab_eval.json"
VIS_DIR = PROJECT_ROOT / "outputs" / "verification" / "phase2_v3_openvocab_visuals"

OPEN_VOCAB_PROMPTS: List[str] = [
    "bottle",
    "water bottle",
    "thermos flask",
    "cup",
    "mug",
    "wine glass",
    "electric kettle",
    "power adapter",
    "charger",
    "eyewear case",
    "glasses case",
    "coaster",
    "cosmetic container",
    "packaged product",
    "retail box",
    "backpack",
    "keyboard",
    "mouse",
    "laptop",
    "dining table",
    "couch",
    "chair",
    "person",
]

TARGET_PRODUCT_PROMPTS: List[str] = [
    "electric kettle",
    "kettle",
    "power adapter",
    "charger",
    "eyewear case",
    "glasses case",
    "coaster",
    "bottle",
    "water bottle",
    "thermos bottle",
    "cup",
    "mug",
    "wine glass",
    "cosmetic container",
    "packaged snack",
    "retail package",
]


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _load_frames() -> List[Tuple[str, Path, int, np.ndarray]]:
    whatsapp = PROJECT_ROOT / "storage" / "videos" / "1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4"
    lasot = PROJECT_ROOT / "data" / "external" / "lasot" / "videos"
    specs = [
        ("wa_f36", whatsapp, 36),
        ("wa_f72", whatsapp, 72),
        ("wa_f342", whatsapp, 342),
        ("bottle1_f8", lasot / "bottle-1.mp4", 8),
        ("bottle2_f22", lasot / "bottle-2.mp4", 22),
        ("bottle2_f38", lasot / "bottle-2.mp4", 38),
        ("cup1_f22", lasot / "cup-1.mp4", 22),
        ("cup2_f20", lasot / "cup-2.mp4", 20),
    ]
    out = []
    for key, vp, fi in specs:
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            out.append((key, vp, fi, fr))
    return out


def _annotate(frame: np.ndarray, dets: List[Dict[str, Any]], title: str) -> np.ndarray:
    canvas = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        lbl = f"{d['label']} {d['conf']:.2f}"
        color = (0, 220, 120) if d.get("source", "primary") == "primary" else (255, 160, 40)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    frames = _load_frames()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # A. Existing YOLO11s-seg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    y11 = YOLO(str(PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"))
    res_a: Dict[str, Any] = {}
    t_a_list = []
    for key, _, _, fr in frames:
        t0 = time.perf_counter()
        r = y11.predict(fr, conf=0.20, iou=0.55, agnostic_nms=True, imgsz=640, device=device, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000.0
        t_a_list.append(dt)
        dets = []
        if r.boxes is not None:
            for c, cf, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                dets.append({"label": str(y11.names[int(c)]), "conf": round(float(cf), 3), "bbox": [round(x, 1) for x in b], "source": "primary"})
        res_a[key] = {"latency_ms": round(dt, 1), "detections": dets}
    vram_a = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del y11
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # B1. YOLOE-11s-seg
    yoloe_w = PROJECT_ROOT / "checkpoints" / "yoloe-11s-seg.pt"
    res_b1: Dict[str, Any] = {}
    vram_b1 = 0.0
    t_b1_list: List[float] = []
    if yoloe_w.exists():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        ye = YOLOE(str(yoloe_w))
        t_pe0 = time.perf_counter()
        pe_cache = PROJECT_ROOT / "checkpoints" / "yoloe_retail_pe.pt"
        # Resolve MobileCLIPTS locally from checkpoints/mobileclip_blt.ts cleanly offline
        import ultralytics.utils.downloads as _dl
        _orig_dl = _dl.attempt_download_asset
        _dl.attempt_download_asset = lambda file, *a, **kw: (
            str(PROJECT_ROOT / "checkpoints" / Path(str(file)).name)
            if (PROJECT_ROOT / "checkpoints" / Path(str(file)).name).exists()
            else _orig_dl(file, *a, **kw)
        )
        text_pe = ye.get_text_pe(OPEN_VOCAB_PROMPTS)
        torch.save({"classes": OPEN_VOCAB_PROMPTS, "pe": text_pe.cpu()}, pe_cache)
        ye.set_classes(OPEN_VOCAB_PROMPTS, text_pe)
        pe_ms = (time.perf_counter() - t_pe0) * 1000.0
        for key, _, _, fr in frames:
            t0 = time.perf_counter()
            r = ye.predict(fr, conf=0.18, iou=0.55, agnostic_nms=True, imgsz=640, device=device, verbose=False)[0]
            dt = (time.perf_counter() - t0) * 1000.0
            t_b1_list.append(dt)
            dets = []
            if r.boxes is not None:
                for c, cf, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                    dets.append({"label": str(OPEN_VOCAB_PROMPTS[int(c)]), "conf": round(float(cf), 3), "bbox": [round(x, 1) for x in b], "source": "yoloe"})
            res_b1[key] = {"latency_ms": round(dt, 1), "detections": dets}
            cv2.imwrite(str(VIS_DIR / f"{key}_yoloe.jpg"), _annotate(fr, dets, f"YOLOE-11s-seg ({len(dets)})"))
        vram_b1 = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        # Also evaluate a clean non-COCO targeted fallback prompt set (no competing 'thermos flask' or 'cup')
        targeted_prompts = ["electric kettle", "power adapter", "charger", "eyewear case", "glasses case", "cosmetic container", "retail package"]
        ye_targeted = YOLOE(str(yoloe_w))
        t_pe_tgt = ye_targeted.get_text_pe(targeted_prompts)
        torch.save({"classes": targeted_prompts, "pe": t_pe_tgt.cpu()}, PROJECT_ROOT / "checkpoints" / "yoloe_targeted_fallback_pe.pt")
        ye_targeted.set_classes(targeted_prompts, t_pe_tgt)
        for key, _, _, fr in frames:
            r_t = ye_targeted.predict(fr, conf=0.25, iou=0.55, agnostic_nms=True, imgsz=640, device=device, verbose=False)[0]
            tdets = []
            if r_t.boxes is not None:
                for c, cf, b in zip(r_t.boxes.cls.tolist(), r_t.boxes.conf.tolist(), r_t.boxes.xyxy.tolist()):
                    tdets.append({"label": str(targeted_prompts[int(c)]), "conf": round(float(cf), 3), "bbox": [round(x, 1) for x in b], "source": "yoloe_targeted"})
            res_b1[key]["targeted_detections"] = tdets
            cv2.imwrite(str(VIS_DIR / f"{key}_yoloe_targeted.jpg"), _annotate(fr, tdets, f"YOLOE-targeted ({len(tdets)})"))
        del ye_targeted, ye
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        pe_ms = 0.0

    # B2. Grounding DINO Tiny (`IDEA-Research/grounding-dino-tiny`)
    res_b2: Dict[str, Any] = {}
    vram_b2 = 0.0
    t_b2_list: List[float] = []
    gd_error = None
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model_id = "IDEA-Research/grounding-dino-tiny"
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=True).to(device)
        gd_model.eval()
        prompt_text = ". ".join(TARGET_PRODUCT_PROMPTS) + "."

        for key, _, _, fr in frames:
            rgb_pil = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            inputs = processor(images=rgb_pil, text=prompt_text, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = gd_model(**inputs)
            target_sizes = torch.tensor([rgb_pil.size[::-1]], device=device)
            parsed = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.28, text_threshold=0.25, target_sizes=target_sizes
            )[0]
            dt = (time.perf_counter() - t0) * 1000.0
            t_b2_list.append(dt)
            dets = []
            raw_labels = parsed.get("text_labels", parsed.get("labels", []))
            for score, label, box in zip(parsed["scores"].tolist(), raw_labels, parsed["boxes"].tolist()):
                dets.append({"label": str(label), "conf": round(float(score), 3), "bbox": [round(x, 1) for x in box], "source": "grounding_dino"})
            res_b2[key] = {"latency_ms": round(dt, 1), "detections": dets}
            cv2.imwrite(str(VIS_DIR / f"{key}_gdino.jpg"), _annotate(fr, dets, f"GroundingDINO-tiny ({len(dets)})"))
        vram_b2 = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        del gd_model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        gd_error = str(exc)

    # C. Selective Fallback Simulation (YOLO11s-seg + Open-Vocab only on uncovered non-overlapping product hits + SAM2 check)
    sam = SAM(str(PROJECT_ROOT / "checkpoints" / "sam2.1_b.pt"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res_c: Dict[str, Any] = {}
    for key, _, _, fr in frames:
        h, w = fr.shape[:2]
        prim = list(res_a[key]["detections"])
        # Check whether YOLOE or GroundingDINO adds high-value non-overlapping open-vocab products
        added_ye = []
        for d in res_b1.get(key, {}).get("targeted_detections", []):
            if d["label"] in {"electric kettle", "kettle", "power adapter", "charger", "eyewear case", "glasses case", "cosmetic container"}:
                if max((_box_iou(d["bbox"], p["bbox"]) for p in prim if p["label"] not in {"laptop", "dining table", "couch", "chair", "person"}), default=0.0) < 0.35:
                    # Validate SAM2 mask on recovered open-vocab bbox
                    sr = sam.predict(source=fr, bboxes=[d["bbox"]], verbose=False)[0]
                    ok_sam = False
                    if sr.masks is not None and len(sr.masks.data) > 0:
                        sm = sr.masks.data[0].cpu().numpy().astype(np.float32)
                        if sm.shape != (h, w):
                            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
                        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                        crop_m = sm[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        ok_sam = HybridSegmentationService.evaluate_mask_validity(crop_m).is_valid
                    added_ye.append({**d, "sam2_valid": ok_sam})
        added_gd = []
        for d in res_b2.get(key, {}).get("detections", []):
            if any(tok in d["label"].lower() for tok in ("kettle", "adapter", "charger", "eyewear", "glasses case")):
                if max((_box_iou(d["bbox"], p["bbox"]) for p in prim if p["label"] not in {"laptop", "dining table", "couch", "chair", "person"}), default=0.0) < 0.35:
                    sr = sam.predict(source=fr, bboxes=[d["bbox"]], verbose=False)[0]
                    ok_sam = False
                    if sr.masks is not None and len(sr.masks.data) > 0:
                        sm = sr.masks.data[0].cpu().numpy().astype(np.float32)
                        if sm.shape != (h, w):
                            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
                        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                        crop_m = sm[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        ok_sam = HybridSegmentationService.evaluate_mask_validity(crop_m).is_valid
                    added_gd.append({**d, "sam2_valid": ok_sam})
        res_c[key] = {"primary": prim, "fallback_yoloe_new": added_ye, "fallback_gdino_new": added_gd}

    vram_c_sam = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del sam
    gc.collect()

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "yolo11s_avg_ms": round(sum(t_a_list) / max(1, len(t_a_list)), 1),
            "yolo11s_peak_vram_mb": vram_a,
            "yoloe_avg_ms": round(sum(t_b1_list) / max(1, len(t_b1_list)), 1) if t_b1_list else None,
            "yoloe_text_pe_ms": round(pe_ms, 1) if t_b1_list else None,
            "yoloe_peak_vram_mb": vram_b1,
            "gdino_avg_ms": round(sum(t_b2_list) / max(1, len(t_b2_list)), 1) if t_b2_list else None,
            "gdino_peak_vram_mb": vram_b2,
            "gdino_error": gd_error,
            "sam2_check_peak_vram_mb": vram_c_sam,
        },
        "A_yolo11s_seg": res_a,
        "B1_yoloe_11s_seg": res_b1,
        "B2_grounding_dino_tiny": res_b2,
        "C_fallback_recovery": res_c,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[DONE] Phase 2 V3 open-vocab summary:", json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
