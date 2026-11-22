"""
Reproducible V3 Checkpoint & EasyOCR Manifest, Verifier & Fetcher
(`backend/scripts/prepare_v3_checkpoints.py`).

Verifies SHA-256 checksums for all frozen V3 runtime checkpoints and EasyOCR weights.
With `--download-missing`, reproducibly fetches:
1. Official Ultralytics weights (`yolo11s-seg.pt`, `yoloe-11s-seg.pt`, `sam2.1_b.pt`)
2. External/hosted `best_model.pth` & prebuilt `yoloe_targeted_fallback_pe.pt` from:
   - `VISIONEXTRACT_BEST_MODEL_URL` / `VISIONEXTRACT_YOLOE_PE_URL`, OR
   - `VISIONEXTRACT_HF_MODEL_REPO` (e.g. `Biswajeet111/visionextract-v3-weights`,
     resolved via `https://huggingface.co/<repo>/resolve/main/<filename>`, using
     optional `HF_TOKEN` if the model repo is gated/private)
   - Falls back to local `YOLOE.get_text_pe(...)` for `yoloe_targeted_fallback_pe.pt` if `clip` is installed.
3. EasyOCR English CRAFT/CRNN weights (`.cache/easyocr/craft_mlt_25k.pth`, `english_g2.pth`)
   when `--include-easyocr` is specified.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import urllib.request
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.app.config  # noqa: E402, F401 - ensures local .cache/ultralytics before importing ultralytics

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EASYOCR_DIR = PROJECT_ROOT / ".cache" / "easyocr"
OPENVOCAB_CLASSES: List[str] = [
    "electric kettle",
    "power adapter",
    "phone charger",
    "eyewear case",
]

V3_CHECKPOINT_MANIFEST: Dict[str, Dict[str, str]] = {
    "yolo11s-seg.pt": {
        "path": "checkpoints/yolo11s-seg.pt",
        "role": "V3 primary detector + instance segmenter (COCO-80)",
        "sha256": "1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3",
        "source": "ultralytics:yolo11s-seg.pt",
    },
    "yoloe-11s-seg.pt": {
        "path": "checkpoints/yoloe-11s-seg.pt",
        "role": "V3 selective open-vocabulary fallback probe",
        "sha256": "8E439445C87338B79D9CE21DEC109F4621E26DF67E94D26EA1A98C1E64DCE3E3",
        "source": "ultralytics:yoloe-11s-seg.pt",
    },
    "sam2.1_b.pt": {
        "path": "checkpoints/sam2.1_b.pt",
        "role": "V3 selective representative cutout refiner",
        "sha256": "F1A9CF2DD69D84BB463B5AD98246D03E2D47A130A9295DB0EC967E6CD95E2E47",
        "source": "ultralytics:sam2.1_b.pt",
    },
    "yoloe_targeted_fallback_pe.pt": {
        "path": "checkpoints/yoloe_targeted_fallback_pe.pt",
        "role": "V3 offline YOLOE prompt-embedding cache (shape=(1, 4, 512))",
        "sha256": "7A4F57B0636D48B14895BDFACA7AAB3CB9A233460BB1DBFEB3BD5444F1A91D0F",
        "source": "VISIONEXTRACT_YOLOE_PE_URL or VISIONEXTRACT_HF_MODEL_REPO",
    },
    "best_model.pth": {
        "path": "checkpoints/best_model.pth",
        "role": "Preserved ResNet34-U-Net + 512-D embedding backbone (Val IoU=0.6299)",
        "sha256": "E10F8BEB906424813A74DDCB2C017E3A3565CC2AD9E0F3EB8679D557D5677B79",
        "source": "VISIONEXTRACT_BEST_MODEL_URL or VISIONEXTRACT_HF_MODEL_REPO",
    },
}

EASYOCR_MANIFEST: Dict[str, Dict[str, str]] = {
    "craft_mlt_25k.pth": {
        "path": ".cache/easyocr/craft_mlt_25k.pth",
        "role": "EasyOCR CRAFT text detector weights",
        "sha256": "4A5EFBFB48B4081100544E75E1E2B57F8DE3D84F213004B14B85FD4B3748DB17",
        "source": "easyocr:Reader(['en'], download_enabled=True)",
    },
    "english_g2.pth": {
        "path": ".cache/easyocr/english_g2.pth",
        "role": "EasyOCR English CRNN recognizer weights",
        "sha256": "E2272681D9D67A04E2DFF396B6E95077BC19001F8F6D3593C307B9852E1C29E8",
        "source": "easyocr:Reader(['en'], download_enabled=True)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _download_url(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url)
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok and "huggingface.co" in url:
        req.add_header("Authorization", f"Bearer {hf_tok}")
    print(f"[FETCH] Downloading {dst.name} from {url}...")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_dst.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 1024)
    tmp_dst.replace(dst)


def _resolve_external_url(fname: str, explicit_env: str, hf_repo: str) -> str:
    url = os.environ.get(explicit_env, "").strip()
    if url:
        return url
    if hf_repo:
        clean_repo = hf_repo.strip().strip("/")
        return f"https://huggingface.co/{clean_repo}/resolve/main/{fname}"
    return ""


def download_missing_assets(
    include_easyocr: bool = False,
    hf_model_repo: str = "",
    allow_missing_external: bool = False,
) -> None:
    from ultralytics import SAM, YOLO, YOLOE

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    hf_repo = (hf_model_repo or os.environ.get("VISIONEXTRACT_HF_MODEL_REPO", "")).strip()

    loaders = {
        "yolo11s-seg.pt": YOLO,
        "yoloe-11s-seg.pt": YOLOE,
        "sam2.1_b.pt": SAM,
    }
    for fname, cls in loaders.items():
        dst = CHECKPOINTS_DIR / fname
        if dst.exists():
            continue
        print(f"[FETCH] Downloading {fname} via Ultralytics...")
        cls(str(dst))
        if not dst.exists() and Path(fname).exists():
            shutil.move(fname, str(dst))

    pe_path = CHECKPOINTS_DIR / "yoloe_targeted_fallback_pe.pt"
    if not pe_path.exists():
        pe_url = _resolve_external_url("yoloe_targeted_fallback_pe.pt", "VISIONEXTRACT_YOLOE_PE_URL", hf_repo)
        if pe_url:
            _download_url(pe_url, pe_path)
        else:
            try:
                import clip  # noqa: F401
                import torch

                print(f"[BUILD] Generating offline YOLOE PE cache at {pe_path}...")
                model = YOLOE(str(CHECKPOINTS_DIR / "yoloe-11s-seg.pt"))
                pe = model.get_text_pe(OPENVOCAB_CLASSES)
                torch.save({"classes": OPENVOCAB_CLASSES, "pe": pe.detach().cpu()}, pe_path)
            except ImportError as exc:
                msg = (
                    "yoloe_targeted_fallback_pe.pt missing and neither VISIONEXTRACT_HF_MODEL_REPO / "
                    "VISIONEXTRACT_YOLOE_PE_URL nor CLIP package is available."
                )
                if allow_missing_external:
                    print(f"[WARN] {msg} Will retry on container startup.")
                else:
                    raise RuntimeError(msg) from exc

    best_path = CHECKPOINTS_DIR / "best_model.pth"
    if not best_path.exists():
        best_url = _resolve_external_url("best_model.pth", "VISIONEXTRACT_BEST_MODEL_URL", hf_repo)
        if best_url:
            _download_url(best_url, best_path)
        elif allow_missing_external:
            print("[WARN] best_model.pth missing at build time; must be supplied via VISIONEXTRACT_HF_MODEL_REPO or VISIONEXTRACT_BEST_MODEL_URL at startup.")

    if include_easyocr:
        user_net = EASYOCR_DIR / "user_network"
        EASYOCR_DIR.mkdir(parents=True, exist_ok=True)
        user_net.mkdir(parents=True, exist_ok=True)
        if not ((EASYOCR_DIR / "craft_mlt_25k.pth").exists() and (EASYOCR_DIR / "english_g2.pth").exists()):
            import easyocr

            print(f"[FETCH] Pre-baking EasyOCR English weights into {EASYOCR_DIR}...")
            easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(EASYOCR_DIR),
                user_network_directory=str(user_net),
                download_enabled=True,
                verbose=False,
            )


def verify_all(include_easyocr: bool = False, allow_missing_external: bool = False) -> bool:
    manifest = dict(V3_CHECKPOINT_MANIFEST)
    if include_easyocr:
        manifest.update(EASYOCR_MANIFEST)

    all_ok = True
    for fname, meta in manifest.items():
        path = PROJECT_ROOT / meta["path"]
        is_external = fname in ("best_model.pth", "yoloe_targeted_fallback_pe.pt")
        if not path.exists():
            print(f"[MISS] {fname:32s} | MISSING ({meta['source']})")
            if not (allow_missing_external and is_external):
                all_ok = False
            continue
        actual = sha256_file(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        expected = meta["sha256"]
        if actual == expected:
            print(f"[ OK ] {fname:32s} | {size_mb:6.2f} MB | SHA256={actual[:16]}... | {meta['role']}")
        else:
            print(f"[WARN] {fname:32s} | {size_mb:6.2f} MB | SHA256 MISMATCH actual={actual[:16]}... expected={expected[:16]}...")
            if fname != "yoloe_targeted_fallback_pe.pt":
                all_ok = False
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or fetch VisionExtract V3 checkpoints and EasyOCR weights.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing checkpoints.")
    parser.add_argument("--download-missing", action="store_true", help="Fetch missing weights.")
    parser.add_argument("--include-easyocr", action="store_true", help="Also verify/fetch .cache/easyocr/*.pth.")
    parser.add_argument("--hf-model-repo", default="", help="HF Model repo (e.g. Biswajeet111/visionextract-v3-weights).")
    parser.add_argument("--allow-missing-external", action="store_true", help="Used during Docker build when best_model.pth is fetched at startup.")
    args = parser.parse_args()

    if args.download_missing:
        download_missing_assets(
            include_easyocr=args.include_easyocr,
            hf_model_repo=args.hf_model_repo,
            allow_missing_external=args.allow_missing_external,
        )

    ok = verify_all(
        include_easyocr=args.include_easyocr,
        allow_missing_external=args.allow_missing_external,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
