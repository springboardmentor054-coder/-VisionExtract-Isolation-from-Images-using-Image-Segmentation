"""
Controlled progressive fine-tuning runner for VisionExtract 2.0:
- Detection milestones: `mA_1000` -> `mB_2000` -> `mC_3000` starting from `checkpoints/yolov8n.pt`
- Segmentation milestones: `mA_1000` -> `mB_2000` -> `mC_3000` starting from `checkpoints/yolov8n-seg.pt`

Preserves all original baseline checkpoints and records reproducible configs,
GPU peak VRAM, training duration, validation metrics, and held-out test metrics
in `model_registry.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DET_ROOT = PROJECT_ROOT / "data" / "training" / "retail_detection_v2"
SEG_ROOT = PROJECT_ROOT / "data" / "training" / "retail_segmentation_v2"

DET_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2"
SEG_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2"
RUNS_DIR = PROJECT_ROOT / "runs" / "experiments"


def extract_metrics(val_res: Any, task: str) -> Dict[str, float]:
    out: Dict[str, float] = {
        "box_precision": round(float(val_res.box.mp), 4),
        "box_recall": round(float(val_res.box.mr), 4),
        "box_mAP50": round(float(val_res.box.map50), 4),
        "box_mAP50_95": round(float(val_res.box.map), 4),
    }
    if task == "seg" and hasattr(val_res, "seg") and val_res.seg is not None:
        out.update(
            {
                "mask_precision": round(float(val_res.seg.mp), 4),
                "mask_recall": round(float(val_res.seg.mr), 4),
                "mask_mAP50": round(float(val_res.seg.map50), 4),
                "mask_mAP50_95": round(float(val_res.seg.map), 4),
            }
        )
    return out


def run_single_experiment(
    task: str,
    milestone: str,
    train_count: int,
    yaml_path: Path,
    base_weights: Path,
    ckpt_dir: Path,
    epochs: int,
    batch: int,
    imgsz: int,
    patience: int,
    force: bool = False,
) -> Dict[str, Any]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    registry_path = ckpt_dir / "model_registry.json"
    registry: Dict[str, Any] = (
        json.loads(registry_path.read_text(encoding="utf-8"))
        if registry_path.exists()
        else {"task": task, "base_weights": str(base_weights), "experiments": {}}
    )

    out_ckpt = ckpt_dir / f"{milestone}_{train_count}.pt"
    if not force and out_ckpt.exists() and milestone in registry["experiments"]:
        print(f"[SKIP] {task}/{milestone} already trained -> {out_ckpt}")
        return registry["experiments"][milestone]

    device = 0 if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    exp_project = RUNS_DIR / (f"retail_detection_v2" if task == "det" else "retail_segmentation_v2")
    run_name = f"{milestone}_{train_count}"
    run_weights_dir = exp_project / run_name / "weights"
    last_pt = run_weights_dir / "last.pt"
    best_pt = run_weights_dir / "best.pt"
    t0 = time.perf_counter()

    resumed_completed = False
    if not force and last_pt.exists():
        try:
            ckpt_meta = torch.load(last_pt, map_location="cpu", weights_only=False)
            last_epoch_idx = int(ckpt_meta.get("epoch", -1))
        except Exception:
            last_epoch_idx = -1
        if last_epoch_idx >= 0:
            print(
                f"[RESUME] task={task} milestone={milestone} resuming from epoch {last_epoch_idx + 1} "
                f"via checkpoint {last_pt}"
            )
            model = YOLO(str(last_pt))
            model.train(resume=True, device=device, workers=0, save_period=1, exist_ok=True)
        else:
            print(
                f"[RECOVER] task={task} milestone={milestone} already finished training at {last_pt}; "
                "finalizing registry & evaluation."
            )
            resumed_completed = True
            model = None
    else:
        print(
            f"[TRAIN START] task={task} milestone={milestone} imgs={train_count} "
            f"epochs={epochs} batch={batch} imgsz={imgsz} device={device}"
        )
        model = YOLO(str(base_weights))
        model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=0,
            amp=True,
            cos_lr=True,
            patience=patience,
            seed=42,
            save_period=1,
            project=str(exp_project),
            name=run_name,
            exist_ok=True,
            verbose=True,
            plots=True,
        )
    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available() and not resumed_completed
        else 0.0
    )

    chosen_pt = best_pt if best_pt.exists() else last_pt
    shutil.copy2(chosen_pt, out_ckpt)

    # Evaluate cleanly on shared val & held-out test splits
    eval_model = YOLO(str(out_ckpt))
    val_res = eval_model.val(
        data=str(yaml_path), split="val", imgsz=imgsz, batch=batch, workers=0, device=device, verbose=False
    )
    test_res = eval_model.val(
        data=str(yaml_path), split="test", imgsz=imgsz, batch=batch, workers=0, device=device, verbose=False
    )

    entry = {
        "milestone": milestone,
        "train_images": train_count,
        "yaml_path": str(yaml_path.resolve()),
        "checkpoint_path": str(out_ckpt.resolve()),
        "base_weights": str(base_weights.resolve()),
        "hyperparams": {
            "epochs_max": epochs,
            "patience": patience,
            "batch": batch,
            "imgsz": imgsz,
            "amp": True,
            "cos_lr": True,
            "seed": 42,
        },
        "train_seconds": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "val_metrics": extract_metrics(val_res, task),
        "test_metrics": extract_metrics(test_res, task),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    registry["experiments"][milestone] = entry
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"[TRAIN DONE] {task}/{milestone} in {train_sec}s | peak_vram={peak_vram_mb}MB | test={entry['test_metrics']}")

    del model, eval_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["det", "seg", "all"], default="all")
    parser.add_argument("--milestone", choices=["mA", "mB", "mC", "all"], default="all")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    milestones: List[tuple[str, int, int, int]] = [
        ("mA", 1000, 15, 5),
        ("mB", 2000, 15, 5),
        ("mC", 3000, 20, 6),
    ]
    selected_m = [m for m in milestones if args.milestone in ("all", m[0])]

    if args.task in ("det", "all"):
        base_det = PROJECT_ROOT / "checkpoints" / "yolov8n.pt"
        for m_name, count, epochs, patience in selected_m:
            run_single_experiment(
                task="det",
                milestone=m_name,
                train_count=count,
                yaml_path=DET_ROOT / f"det_{count}.yaml",
                base_weights=base_det,
                ckpt_dir=DET_CKPT_DIR,
                epochs=epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                patience=patience,
                force=args.force,
            )

    if args.task in ("seg", "all"):
        base_seg = PROJECT_ROOT / "checkpoints" / "yolov8n-seg.pt"
        for m_name, count, epochs, patience in selected_m:
            run_single_experiment(
                task="seg",
                milestone=m_name,
                train_count=count,
                yaml_path=SEG_ROOT / f"seg_{count}.yaml",
                base_weights=base_seg,
                ckpt_dir=SEG_CKPT_DIR,
                epochs=epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                patience=patience,
                force=args.force,
            )


if __name__ == "__main__":
    main()
