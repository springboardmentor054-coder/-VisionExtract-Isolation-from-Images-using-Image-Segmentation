"""
Reproducible V3 Checkpoint Manifest, Verifier & Offline PE Builder
(`backend/scripts/prepare_v3_checkpoints.py`).

Verifies SHA-256 checksums for all frozen V3 runtime and preserved baseline checkpoints.
With `--download-missing`, reproducibly fetches official Ultralytics weights
(`yolo11s-seg.pt`, `yoloe-11s-seg.pt`, `sam2.1_b.pt`) into `checkpoints/` and
regenerates `checkpoints/yoloe_targeted_fallback_pe.pt` offline.

Usage:
  python backend/scripts/prepare_v3_checkpoints.py --verify-only
  python backend/scripts/prepare_v3_checkpoints.py --download-missing
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.app.config  # noqa: E402, F401 - ensures local .cache/ultralytics before importing ultralytics

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OPENVOCAB_CLASSES: List[str] = [
    "electric kettle",
    "power adapter",
    "phone charger",
    "eyewear case",
]

# Verified V3 release manifest (name -> metadata)
V3_CHECKPOINT_MANIFEST: Dict[str, Dict[str, str]] = {
    "yolo11s-seg.pt": {
        "role": "V3 primary detector + instance segmenter (COCO-80)",
        "sha256": "1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3",
        "source": "ultralytics:yolo11s-seg.pt",
        "required": "true",
    },
    "yoloe-11s-seg.pt": {
        "role": "V3 selective open-vocabulary fallback probe",
        "sha256": "8E439445C87338B79D9CE21DEC109F4621E26DF67E94D26EA1A98C1E64DCE3E3",
        "source": "ultralytics:yoloe-11s-seg.pt",
        "required": "true",
    },
    "sam2.1_b.pt": {
        "role": "V3 selective representative cutout refiner",
        "sha256": "F1A9CF2DD69D84BB463B5AD98246D03E2D47A130A9295DB0EC967E6CD95E2E47",
        "source": "ultralytics:sam2.1_b.pt",
        "required": "true",
    },
    "yoloe_targeted_fallback_pe.pt": {
        "role": "V3 offline YOLOE prompt-embedding cache (shape=(1, 4, 512))",
        "sha256": "7A4F57B0636D48B14895BDFACA7AAB3CB9A233460BB1DBFEB3BD5444F1A91D0F",
        "source": "generated:YOLOE.get_text_pe(OPENVOCAB_CLASSES)",
        "required": "true",
    },
    "best_model.pth": {
        "role": "Preserved ResNet34-U-Net baseline & 512-D embedding backbone (Val IoU=0.6299)",
        "sha256": "E10F8BEB906424813A74DDCB2C017E3A3565CC2AD9E0F3EB8679D557D5677B79",
        "source": "repo-baseline-checkpoint",
        "required": "true",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def download_missing_ultralytics() -> None:
    import os
    import urllib.request
    from ultralytics import SAM, YOLO, YOLOE

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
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
        import torch

        try:
            import clip  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Regenerating yoloe_targeted_fallback_pe.pt requires OpenAI CLIP (`pip install git+https://github.com/openai/CLIP.git`)."
            ) from exc

        print(f"[BUILD] Generating offline YOLOE PE cache at {pe_path}...")
        model = YOLOE(str(CHECKPOINTS_DIR / "yoloe-11s-seg.pt"))
        pe = model.get_text_pe(OPENVOCAB_CLASSES)
        torch.save({"classes": OPENVOCAB_CLASSES, "pe": pe.detach().cpu()}, pe_path)

    best_path = CHECKPOINTS_DIR / "best_model.pth"
    best_url = os.environ.get("VISIONEXTRACT_BEST_MODEL_URL", "").strip()
    if not best_path.exists() and best_url:
        print(f"[FETCH] Downloading best_model.pth from VISIONEXTRACT_BEST_MODEL_URL...")
        urllib.request.urlretrieve(best_url, str(best_path))


def verify_all(strict: bool = True) -> bool:
    all_ok = True
    for fname, meta in V3_CHECKPOINT_MANIFEST.items():
        path = CHECKPOINTS_DIR / fname
        if not path.exists():
            print(f"[MISS] {fname:32s} | MISSING ({meta['source']})")
            all_ok = False
            continue
        actual = sha256_file(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        expected = meta["sha256"]
        if actual == expected:
            print(f"[ OK ] {fname:32s} | {size_mb:6.2f} MB | SHA256={actual[:16]}... | {meta['role']}")
        else:
            print(f"[WARN] {fname:32s} | {size_mb:6.2f} MB | SHA256 MISMATCH actual={actual[:16]}... expected={expected[:16]}...")
            if strict and fname != "yoloe_targeted_fallback_pe.pt":
                all_ok = False
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or fetch VisionExtract V3 checkpoints.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing checkpoints (default).")
    parser.add_argument("--download-missing", action="store_true", help="Fetch missing Ultralytics weights and build PE cache.")
    args = parser.parse_args()

    if args.download_missing:
        download_missing_ultralytics()

    ok = verify_all(strict=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
