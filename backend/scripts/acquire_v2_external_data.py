"""
Acquire expanded real retail detection training/validation/test datasets
(RPC multi-object checkout + RPC studio exemplars + SKU-110K crowded shelves)
via HTTP Range Parquet reads from Hugging Face into `data/external/expanded_raw/`.

Guarantees:
- Strictly excludes SHA-256 hashes already present in baseline subsets
  (`data/external/rpc`, `data/external/sku110k`, `data/external/coco_retail_subset`).
- Reads exact row groups to minimize network bandwidth while obtaining
  genuinely distinct real-world retail images and annotations.
- Verifies image decoding (`cv2.imread`), valid bounding boxes (`x, y, w, h`),
  and deduplicates globally by image SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import cv2
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.external_datasets import HttpRangeFile  # noqa: E402

OUT_ROOT = PROJECT_ROOT / "data" / "external" / "expanded_raw"


def collect_existing_sha256s(dirs: List[Path]) -> Set[str]:
    hashes: Set[str] = set()
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return hashes


def clamp_xywh_boxes(
    boxes: List[Any], cats: List[Any], w: int, h: int
) -> List[Dict[str, Any]]:
    valid: List[Dict[str, Any]] = []
    for box, cid in zip(boxes, cats):
        x, y, bw, bh = [float(v) for v in box]
        x1 = max(0.0, x)
        y1 = max(0.0, y)
        x2 = min(float(w), x + bw)
        y2 = min(float(h), y + bh)
        cw = x2 - x1
        ch = y2 - y1
        if cw < 3.0 or ch < 3.0:
            continue
        valid.append(
            {
                "bbox_xywh": [round(x1, 2), round(y1, 2), round(cw, 2), round(ch, 2)],
                "category_id": int(cid),
            }
        )
    return valid


def extract_from_parquet_row_groups(
    url: str,
    row_group_indices: List[int],
    dest_img_dir: Path,
    prefix: str,
    target_count: int,
    seen_hashes: Set[str],
    step_within_rg: int = 1,
    max_per_rg: int | None = None,
) -> List[Dict[str, Any]]:
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    existing_json = dest_img_dir.parent / f"{dest_img_dir.name}_records.json"
    if existing_json.exists():
        cached = json.loads(existing_json.read_text(encoding="utf-8"))
        if len(cached) >= target_count:
            all_ok = all((OUT_ROOT / rec["rel_path"]).exists() for rec in cached[:target_count])
            if all_ok:
                for rec in cached[:target_count]:
                    seen_hashes.add(rec["sha256"])
                print(f"[CACHE] {prefix}: reusing {target_count} verified images from {existing_json}")
                return cached[:target_count]

    t0 = time.perf_counter()
    print(f"[FETCH] Opening Parquet header: {url}")
    rf = HttpRangeFile(url)
    pf = pq.ParquetFile(rf)

    records: List[Dict[str, Any]] = []
    for rg_idx in row_group_indices:
        if rg_idx >= pf.num_row_groups or len(records) >= target_count:
            break
        rg_table = pf.read_row_group(rg_idx)
        rows = rg_table.to_pylist()
        if step_within_rg > 1:
            rows = rows[::step_within_rg]
        if max_per_rg is not None:
            rows = rows[:max_per_rg]

        for local_i, row in enumerate(rows):
            if len(records) >= target_count:
                break
            img_bytes = row["image"]["bytes"]
            if not img_bytes:
                continue
            digest = hashlib.sha256(img_bytes).hexdigest()
            if digest in seen_hashes:
                continue

            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                continue
            h, w = decoded.shape[:2]

            objs = row["objects"]
            valid_anns = clamp_xywh_boxes(objs["bbox"], objs["category"], w, h)
            if not valid_anns:
                continue

            fname = f"{prefix}_rg{rg_idx:02d}_{local_i:03d}_{digest[:8]}.jpg"
            out_path = dest_img_dir / fname
            out_path.write_bytes(img_bytes)

            seen_hashes.add(digest)
            records.append(
                {
                    "file_name": fname,
                    "rel_path": out_path.relative_to(OUT_ROOT).as_posix(),
                    "width": int(w),
                    "height": int(h),
                    "sha256": digest,
                    "source": prefix,
                    "num_objects": len(valid_anns),
                    "annotations": valid_anns,
                }
            )
        print(f"  {prefix} rg={rg_idx}: collected {len(records)}/{target_count} ({time.perf_counter()-t0:.1f}s)")

    existing_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    baseline_dirs = [
        PROJECT_ROOT / "data" / "external" / "rpc",
        PROJECT_ROOT / "data" / "external" / "sku110k",
        PROJECT_ROOT / "data" / "external" / "coco_retail_subset",
    ]
    seen_hashes = collect_existing_sha256s(baseline_dirs)
    print(f"[INIT] Loaded {len(seen_hashes)} baseline SHA-256 hashes to exclude.")

    # 1. RPC multi-object checkout: validation/0.parquet rg 1..15 -> 1000 train + 100 val
    rpc_val_url = "https://huggingface.co/api/datasets/benjamintli/retail-product-checkout/parquet/default/validation/0.parquet"
    rpc_train_checkout = extract_from_parquet_row_groups(
        url=rpc_val_url,
        row_group_indices=list(range(1, 13)),
        dest_img_dir=OUT_ROOT / "rpc" / "train_checkout",
        prefix="rpc_chk_train",
        target_count=1000,
        seen_hashes=seen_hashes,
    )
    rpc_val = extract_from_parquet_row_groups(
        url=rpc_val_url,
        row_group_indices=[13, 14, 15],
        dest_img_dir=OUT_ROOT / "rpc" / "val",
        prefix="rpc_chk_val",
        target_count=100,
        seen_hashes=seen_hashes,
    )

    # 2. RPC studio single-SKU exemplars (train/0.parquet sampled across distant SKU groups) -> 200 train
    rpc_train_url = "https://huggingface.co/api/datasets/benjamintli/retail-product-checkout/parquet/default/train/0.parquet"
    rpc_train_exemplar = extract_from_parquet_row_groups(
        url=rpc_train_url,
        row_group_indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        dest_img_dir=OUT_ROOT / "rpc" / "train_exemplar",
        prefix="rpc_ex_train",
        target_count=200,
        seen_hashes=seen_hashes,
        step_within_rg=4,
        max_per_rg=22,
    )

    # 3. RPC held-out test (test/0.parquet rg 1..3) -> 100 test
    rpc_test_url = "https://huggingface.co/api/datasets/benjamintli/retail-product-checkout/parquet/default/test/0.parquet"
    rpc_test = extract_from_parquet_row_groups(
        url=rpc_test_url,
        row_group_indices=[1, 2, 3],
        dest_img_dir=OUT_ROOT / "rpc" / "test",
        prefix="rpc_chk_test",
        target_count=100,
        seen_hashes=seen_hashes,
    )

    # 4. SKU-110K crowded shelves: train/0.parquet + train/1.parquet -> 600 train
    sku_train0_url = "https://huggingface.co/api/datasets/benjamintli/sku110k/parquet/default/train/0.parquet"
    sku_train1_url = "https://huggingface.co/api/datasets/benjamintli/sku110k/parquet/default/train/1.parquet"
    sku_train_0 = extract_from_parquet_row_groups(
        url=sku_train0_url,
        row_group_indices=[0, 1, 2, 3, 4],
        dest_img_dir=OUT_ROOT / "sku110k" / "train_part0",
        prefix="sku_train0",
        target_count=260,
        seen_hashes=seen_hashes,
    )
    sku_train_1 = extract_from_parquet_row_groups(
        url=sku_train1_url,
        row_group_indices=[0, 1, 2],
        dest_img_dir=OUT_ROOT / "sku110k" / "train_part1",
        prefix="sku_train1",
        target_count=270,
        seen_hashes=seen_hashes,
    )
    need_part2 = max(0, 600 - len(sku_train_0) - len(sku_train_1))
    sku_train_2 = extract_from_parquet_row_groups(
        url=sku_train1_url,
        row_group_indices=[3, 4],
        dest_img_dir=OUT_ROOT / "sku110k" / "train_part2",
        prefix="sku_train2",
        target_count=need_part2,
        seen_hashes=seen_hashes,
    )

    # 5. SKU-110K val (validation/0.parquet rg 1..2) -> 100 val
    sku_val_url = "https://huggingface.co/api/datasets/benjamintli/sku110k/parquet/default/validation/0.parquet"
    sku_val = extract_from_parquet_row_groups(
        url=sku_val_url,
        row_group_indices=[1, 2, 3],
        dest_img_dir=OUT_ROOT / "sku110k" / "val",
        prefix="sku_val",
        target_count=100,
        seen_hashes=seen_hashes,
    )

    # 6. SKU-110K test (test/1.parquet rg 0..1 - completely disjoint shard from baseline test) -> 100 test
    sku_test1_url = "https://huggingface.co/api/datasets/benjamintli/sku110k/parquet/default/test/1.parquet"
    sku_test = extract_from_parquet_row_groups(
        url=sku_test1_url,
        row_group_indices=[0, 1],
        dest_img_dir=OUT_ROOT / "sku110k" / "test",
        prefix="sku_test",
        target_count=100,
        seen_hashes=seen_hashes,
    )

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "counts": {
            "rpc_train_checkout": len(rpc_train_checkout),
            "rpc_train_exemplar": len(rpc_train_exemplar),
            "rpc_val": len(rpc_val),
            "rpc_test": len(rpc_test),
            "sku_train_0": len(sku_train_0),
            "sku_train_1": len(sku_train_1),
            "sku_train_2": len(sku_train_2),
            "sku_val": len(sku_val),
            "sku_test": len(sku_test),
        },
        "total_unique_hashes": len(seen_hashes),
    }
    (OUT_ROOT / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[DONE] Acquisition manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
