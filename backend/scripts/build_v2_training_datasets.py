"""
Build clean, versioned, leakage-free training datasets for VisionExtract 2.0:
1. `data/training/retail_segmentation_v2/` (3,000 train [1k/2k/3k] + 300 val + 300 test)
   - Balanced 16 consumer-product COCO classes with verified polygon masks.
2. `data/training/retail_detection_v2/` (3,000 train [1k/2k/3k] + 300 val + 300 test)
   - Multi-domain mix of RPC checkout & exemplars + SKU-110K crowded shelves
     + disjoint COCO cluttered tabletop consumer-product scenes (17 unified classes).

Strict guarantees:
- Excludes all baseline images (`mvtec_d2s/coco_retail_subset`, `rpc`, `sku110k`).
- Disjoint COCO image IDs and SHA-256 hashes across ALL splits & both datasets.
- Stratified class sampling so rare product classes (`bottle`, `cup`, `mouse`,
  `toothbrush`, `scissors`, `remote`, etc.) are strongly represented in 1k/2k/3k.
- Nested training milestones: train_1000 subset of train_2000 subset of train_3000.
- Full post-build verification written to `dataset_manifest.json` & `integrity_report.json`.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COCO_ANN_PATH = PROJECT_ROOT / "data" / "annotations" / "instances_train2017.json"
COCO_IMG_DIR = PROJECT_ROOT / "data" / "train2017"
EXPANDED_RAW_ROOT = PROJECT_ROOT / "data" / "external" / "expanded_raw"

SEG_V2_ROOT = PROJECT_ROOT / "data" / "training" / "retail_segmentation_v2"
DET_V2_ROOT = PROJECT_ROOT / "data" / "training" / "retail_detection_v2"

RETAIL_CLASSES = [
    "bottle",      # 0
    "cup",         # 1
    "wine glass",  # 2
    "bowl",        # 3
    "vase",        # 4
    "book",        # 5
    "clock",       # 6
    "handbag",     # 7
    "backpack",    # 8
    "suitcase",    # 9
    "cell phone",  # 10
    "keyboard",    # 11
    "mouse",       # 12
    "remote",      # 13
    "scissors",    # 14
    "toothbrush",  # 15
]

DET_CLASSES = RETAIL_CLASSES + ["packaged_retail_product"]  # 16

SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_baseline_exclusions() -> Tuple[Set[str], Set[str]]:
    """Collect baseline SHA-256 digests and image stems so zero leakage occurs."""
    hashes: Set[str] = set()
    stems: Set[str] = set()
    for d in [
        PROJECT_ROOT / "data" / "external" / "mvtec_d2s",
        PROJECT_ROOT / "data" / "external" / "rpc",
        PROJECT_ROOT / "data" / "external" / "sku110k",
    ]:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                hashes.add(sha256_file(p))
                stems.add(p.stem)
    return hashes, stems


def polygon_norm_area(coords_norm: List[float]) -> float:
    pts = np.asarray(coords_norm, dtype=np.float32).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def parse_coco_retail_candidates(excluded_stems: Set[str]) -> List[Dict[str, Any]]:
    print(f"[COCO] Loading {COCO_ANN_PATH} ...")
    t0 = time.perf_counter()
    coco = json.loads(COCO_ANN_PATH.read_text(encoding="utf-8"))
    print(f"[COCO] Loaded JSON in {time.perf_counter() - t0:.1f}s")

    cat_id_to_target: Dict[int, int] = {}
    name_to_target = {name: i for i, name in enumerate(RETAIL_CLASSES)}
    for cat in coco["categories"]:
        if cat["name"] in name_to_target:
            cat_id_to_target[int(cat["id"])] = name_to_target[cat["name"]]

    img_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for ann in coco["annotations"]:
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        cid = int(ann["category_id"])
        if cid not in cat_id_to_target:
            continue
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            continue
        # Keep the largest valid polygon for YOLO polygon label format
        best_poly: List[float] | None = None
        best_area = 0.0
        img_meta = img_by_id.get(int(ann["image_id"]))
        if not img_meta:
            continue
        w = float(img_meta["width"])
        h = float(img_meta["height"])
        if w < 64 or h < 64:
            continue

        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        if bw < 8.0 or bh < 8.0:
            continue

        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                continue
            norm_poly: List[float] = []
            for idx, val in enumerate(poly):
                denom = w if idx % 2 == 0 else h
                norm_poly.append(float(np.clip(float(val) / denom, 0.0, 1.0)))
            area = polygon_norm_area(norm_poly)
            if area > best_area:
                best_area = area
                best_poly = norm_poly

        if best_poly is None or best_area < 0.0005:
            continue

        cx = float(np.clip((bx + 0.5 * bw) / w, 0.0, 1.0))
        cy = float(np.clip((by + 0.5 * bh) / h, 0.0, 1.0))
        nw = float(np.clip(bw / w, 0.0, 1.0))
        nh = float(np.clip(bh / h, 0.0, 1.0))

        anns_by_img[int(ann["image_id"])].append(
            {
                "cls_id": cat_id_to_target[cid],
                "bbox_yolo": [cx, cy, nw, nh],
                "poly_yolo": best_poly,
            }
        )

    candidates: List[Dict[str, Any]] = []
    for img_id, anns in anns_by_img.items():
        if not anns:
            continue
        meta = img_by_id[img_id]
        stem = Path(meta["file_name"]).stem
        if stem in excluded_stems or f"coco_{stem}" in excluded_stems:
            continue
        img_path = COCO_IMG_DIR / meta["file_name"]
        if not img_path.exists():
            continue
        cls_set = sorted({a["cls_id"] for a in anns})
        candidates.append(
            {
                "image_id": img_id,
                "file_name": meta["file_name"],
                "src_path": str(img_path),
                "width": int(meta["width"]),
                "height": int(meta["height"]),
                "classes": cls_set,
                "annotations": anns,
                "source": "coco_2017",
            }
        )

    print(f"[COCO] Eligible filtered images: {len(candidates)}")
    return candidates


def stratified_round_robin_sample(
    candidates: List[Dict[str, Any]],
    total_needed: int,
    num_classes: int,
    rng: random.Random,
    used_ids: Set[int],
) -> List[Dict[str, Any]]:
    """
    Pick balanced images by iterating rarest-class-first round robin so rare
    consumer objects are well covered across every split and milestone.
    """
    class_buckets: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    available = [c for c in candidates if c["image_id"] not in used_ids]
    rng.shuffle(available)

    cls_freq: Counter[int] = Counter()
    for c in available:
        for cid in c["classes"]:
            cls_freq[cid] += 1

    for c in available:
        rarest_cls = min(c["classes"], key=lambda cid: cls_freq[cid])
        class_buckets[rarest_cls].append(c)

    selected: List[Dict[str, Any]] = []
    cls_order = sorted(range(num_classes), key=lambda cid: len(class_buckets[cid]))
    bucket_idx = {cid: 0 for cid in range(num_classes)}

    while len(selected) < total_needed:
        added_in_round = False
        for cid in cls_order:
            bucket = class_buckets[cid]
            while bucket_idx[cid] < len(bucket) and bucket[bucket_idx[cid]]["image_id"] in used_ids:
                bucket_idx[cid] += 1
            if bucket_idx[cid] < len(bucket):
                item = bucket[bucket_idx[cid]]
                bucket_idx[cid] += 1
                used_ids.add(item["image_id"])
                selected.append(item)
                added_in_round = True
                if len(selected) >= total_needed:
                    break
        if not added_in_round:
            # Top up from any remaining unused items
            for c in available:
                if c["image_id"] not in used_ids:
                    used_ids.add(c["image_id"])
                    selected.append(c)
                    if len(selected) >= total_needed:
                        break
            break

    return selected


def copy_and_write_labels(
    items: List[Dict[str, Any]],
    dataset_root: Path,
    split_name: str,
    task: str,
    seen_hashes: Set[str],
    prefix_override: str | None = None,
) -> Tuple[List[Dict[str, Any]], Counter[int]]:
    img_dir = dataset_root / "images" / split_name
    lbl_dir = dataset_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    written: List[Dict[str, Any]] = []
    cls_counts: Counter[int] = Counter()

    for idx, item in enumerate(items):
        src = Path(item["src_path"])
        raw_bytes = src.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_hashes:
            continue
        decoded = cv2.imread(str(src))
        if decoded is None or decoded.size == 0:
            continue

        seen_hashes.add(digest)
        prefix = prefix_override or item["source"]
        out_stem = f"{prefix}_{split_name}_{idx:05d}_{digest[:8]}"
        out_img = img_dir / f"{out_stem}.jpg"
        out_lbl = lbl_dir / f"{out_stem}.txt"

        shutil.copy2(src, out_img)
        lines: List[str] = []
        for ann in item["annotations"]:
            cid = int(ann["cls_id"])
            cls_counts[cid] += 1
            if task == "seg":
                coords = " ".join(f"{v:.6f}" for v in ann["poly_yolo"])
                lines.append(f"{cid} {coords}")
            else:
                cx, cy, nw, nh = ann["bbox_yolo"]
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        out_lbl.write_text("\n".join(lines), encoding="utf-8")
        written.append(
            {
                "file_name": out_img.name,
                "img_rel": out_img.relative_to(dataset_root).as_posix(),
                "lbl_rel": out_lbl.relative_to(dataset_root).as_posix(),
                "sha256": digest,
                "source": item["source"],
                "num_annotations": len(lines),
                "width": int(decoded.shape[1]),
                "height": int(decoded.shape[0]),
            }
        )

    return written, cls_counts


def verify_dataset_integrity(
    dataset_root: Path,
    task: str,
    num_classes: int,
    baseline_hashes: Set[str],
    split_records: Dict[str, List[Dict[str, Any]]],
    milestone_files: Dict[str, Path],
) -> Dict[str, Any]:
    split_hashes: Dict[str, Set[str]] = {}
    corrupt_images = 0
    invalid_labels = 0
    total_boxes_or_polys = 0

    for split_name, recs in split_records.items():
        s_hashes: Set[str] = set()
        for r in recs:
            img_p = dataset_root / r["img_rel"]
            lbl_p = dataset_root / r["lbl_rel"]
            if not img_p.exists() or not lbl_p.exists():
                corrupt_images += 1
                continue
            s_hashes.add(r["sha256"])
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if cid < 0 or cid >= num_classes:
                    invalid_labels += 1
                elif task == "seg":
                    if len(coords) < 6 or len(coords) % 2 != 0 or any(v < 0.0 or v > 1.0 for v in coords):
                        invalid_labels += 1
                    else:
                        total_boxes_or_polys += 1
                else:
                    if len(coords) != 4 or any(v < 0.0 or v > 1.0 for v in coords):
                        invalid_labels += 1
                    else:
                        total_boxes_or_polys += 1
        split_hashes[split_name] = s_hashes

    train_h = split_hashes["train"]
    val_h = split_hashes["val"]
    test_h = split_hashes["test"]
    leakage_train_val = len(train_h & val_h)
    leakage_train_test = len(train_h & test_h)
    leakage_val_test = len(val_h & test_h)
    leakage_baseline = len((train_h | val_h | test_h) & baseline_hashes)

    # Verify milestone nesting
    m_counts = {
        k: len([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
        for k, p in milestone_files.items()
    }

    return {
        "corrupt_images": corrupt_images,
        "invalid_labels": invalid_labels,
        "total_verified_annotations": total_boxes_or_polys,
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "milestone_train_counts": m_counts,
        "leakage": {
            "train_val_overlap": leakage_train_val,
            "train_test_overlap": leakage_train_test,
            "val_test_overlap": leakage_val_test,
            "baseline_overlap": leakage_baseline,
            "zero_leakage": (
                leakage_train_val == 0
                and leakage_train_test == 0
                and leakage_val_test == 0
                and leakage_baseline == 0
            ),
        },
    }


def write_milestone_yamls_and_lists(
    dataset_root: Path,
    train_records: List[Dict[str, Any]],
    milestones: List[Tuple[str, int]],
    class_names: List[str],
    prefix: str,
) -> Dict[str, Path]:
    milestone_paths: Dict[str, Path] = {}
    for m_name, count in milestones:
        subset = train_records[:count]
        txt_path = dataset_root / f"train_{count}.txt"
        txt_path.write_text(
            "\n".join((dataset_root / r["img_rel"]).resolve().as_posix() for r in subset),
            encoding="utf-8",
        )
        yaml_path = dataset_root / f"{prefix}_{count}.yaml"
        cfg = {
            "path": dataset_root.resolve().as_posix(),
            "train": txt_path.resolve().as_posix(),
            "val": "images/val",
            "test": "images/test",
            "names": {i: n for i, n in enumerate(class_names)},
        }
        yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        milestone_paths[m_name] = txt_path
    return milestone_paths


def build_segmentation_v2(
    coco_candidates: List[Dict[str, Any]],
    used_coco_ids: Set[int],
    baseline_hashes: Set[str],
    rng: random.Random,
) -> Dict[str, Any]:
    if SEG_V2_ROOT.exists():
        shutil.rmtree(SEG_V2_ROOT)
    SEG_V2_ROOT.mkdir(parents=True, exist_ok=True)

    # Sample val (300), test (300), and train (3000 + small buffer for dedup safety)
    val_items = stratified_round_robin_sample(coco_candidates, 300, len(RETAIL_CLASSES), rng, used_coco_ids)
    test_items = stratified_round_robin_sample(coco_candidates, 300, len(RETAIL_CLASSES), rng, used_coco_ids)
    # Build train in nested chunks (1000, +1000, +1000) so EACH milestone A/B/C is class-stratified!
    train_a = stratified_round_robin_sample(coco_candidates, 1020, len(RETAIL_CLASSES), rng, used_coco_ids)
    train_b = stratified_round_robin_sample(coco_candidates, 1020, len(RETAIL_CLASSES), rng, used_coco_ids)
    train_c = stratified_round_robin_sample(coco_candidates, 1020, len(RETAIL_CLASSES), rng, used_coco_ids)

    seen_hashes = set(baseline_hashes)
    val_recs, val_cls = copy_and_write_labels(val_items[:300], SEG_V2_ROOT, "val", "seg", seen_hashes, "coco_seg")
    test_recs, test_cls = copy_and_write_labels(test_items[:300], SEG_V2_ROOT, "test", "seg", seen_hashes, "coco_seg")

    recs_a, cls_a = copy_and_write_labels(train_a, SEG_V2_ROOT, "train", "seg", seen_hashes, "coco_seg_a")
    recs_a = recs_a[:1000]
    recs_b, cls_b = copy_and_write_labels(train_b, SEG_V2_ROOT, "train", "seg", seen_hashes, "coco_seg_b")
    recs_b = recs_b[:1000]
    recs_c, cls_c = copy_and_write_labels(train_c, SEG_V2_ROOT, "train", "seg", seen_hashes, "coco_seg_c")
    recs_c = recs_c[:1000]
    train_recs = recs_a + recs_b + recs_c

    train_cls = cls_a + cls_b + cls_c
    split_records = {"train": train_recs, "val": val_recs, "test": test_recs}
    milestone_files = write_milestone_yamls_and_lists(
        SEG_V2_ROOT,
        train_recs,
        [("milestone_a_1000", 1000), ("milestone_b_2000", 2000), ("milestone_c_3000", 3000)],
        RETAIL_CLASSES,
        "seg",
    )

    integrity = verify_dataset_integrity(
        SEG_V2_ROOT, "seg", len(RETAIL_CLASSES), baseline_hashes, split_records, milestone_files
    )
    manifest = {
        "dataset_name": "retail_segmentation_v2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "COCO 2017 Train (disjoint from coco_retail_subset & retail_detection_v2)",
        "classes": {i: n for i, n in enumerate(RETAIL_CLASSES)},
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "class_instance_counts": {
            "train_3000": {RETAIL_CLASSES[k]: int(v) for k, v in sorted(train_cls.items())},
            "val_300": {RETAIL_CLASSES[k]: int(v) for k, v in sorted(val_cls.items())},
            "test_300": {RETAIL_CLASSES[k]: int(v) for k, v in sorted(test_cls.items())},
        },
        "yamls": {
            "1000": str((SEG_V2_ROOT / "seg_1000.yaml").resolve()),
            "2000": str((SEG_V2_ROOT / "seg_2000.yaml").resolve()),
            "3000": str((SEG_V2_ROOT / "seg_3000.yaml").resolve()),
        },
    }
    (SEG_V2_ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (SEG_V2_ROOT / "integrity_report.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    print("[SEG_V2] Done:", json.dumps(integrity, indent=2))
    return {"manifest": manifest, "integrity": integrity}


def load_expanded_raw_records(json_rel: str, cls_id: int) -> List[Dict[str, Any]]:
    raw = json.loads((EXPANDED_RAW_ROOT / json_rel).read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = []
    for rec in raw:
        w = float(rec["width"])
        h = float(rec["height"])
        anns = []
        for ann in rec["annotations"]:
            bx, by, bw, bh = [float(v) for v in ann["bbox_xywh"]]
            cx = float(np.clip((bx + 0.5 * bw) / w, 0.0, 1.0))
            cy = float(np.clip((by + 0.5 * bh) / h, 0.0, 1.0))
            nw = float(np.clip(bw / w, 0.0, 1.0))
            nh = float(np.clip(bh / h, 0.0, 1.0))
            anns.append({"cls_id": cls_id, "bbox_yolo": [cx, cy, nw, nh]})
        if anns:
            items.append(
                {
                    "src_path": str((EXPANDED_RAW_ROOT / rec["rel_path"]).resolve()),
                    "width": rec["width"],
                    "height": rec["height"],
                    "annotations": anns,
                    "source": rec["source"],
                }
            )
    return items


def build_detection_v2(
    coco_candidates: List[Dict[str, Any]],
    used_coco_ids: Set[int],
    baseline_hashes: Set[str],
    rng: random.Random,
) -> Dict[str, Any]:
    if DET_V2_ROOT.exists():
        shutil.rmtree(DET_V2_ROOT)
    DET_V2_ROOT.mkdir(parents=True, exist_ok=True)

    # Disjoint COCO detection images: 100 val, 100 test, 1200 train (3 x 400 nested chunks)
    coco_val = stratified_round_robin_sample(coco_candidates, 100, len(RETAIL_CLASSES), rng, used_coco_ids)
    coco_test = stratified_round_robin_sample(coco_candidates, 100, len(RETAIL_CLASSES), rng, used_coco_ids)
    coco_tr_a = stratified_round_robin_sample(coco_candidates, 410, len(RETAIL_CLASSES), rng, used_coco_ids)
    coco_tr_b = stratified_round_robin_sample(coco_candidates, 410, len(RETAIL_CLASSES), rng, used_coco_ids)
    coco_tr_c = stratified_round_robin_sample(coco_candidates, 410, len(RETAIL_CLASSES), rng, used_coco_ids)

    # Expanded external RPC (class 16) and SKU-110K (class 16)
    rpc_train_chk = load_expanded_raw_records("rpc/train_checkout_records.json", 16)
    rpc_train_ex = load_expanded_raw_records("rpc/train_exemplar_records.json", 16)
    rpc_val = load_expanded_raw_records("rpc/val_records.json", 16)
    rpc_test = load_expanded_raw_records("rpc/test_records.json", 16)

    sku_train = (
        load_expanded_raw_records("sku110k/train_part0_records.json", 16)
        + load_expanded_raw_records("sku110k/train_part1_records.json", 16)
        + load_expanded_raw_records("sku110k/train_part2_records.json", 16)
    )
    sku_val = load_expanded_raw_records("sku110k/val_records.json", 16)
    sku_test = load_expanded_raw_records("sku110k/test_records.json", 16)

    rng.shuffle(rpc_train_chk)
    rng.shuffle(rpc_train_ex)
    rng.shuffle(sku_train)

    # Per milestone chunk (400 COCO + 333 rpc_chk + 67 rpc_ex + 200 sku = 1,000 per milestone chunk)
    rpc_chk_a, rpc_chk_b, rpc_chk_c = rpc_train_chk[:334], rpc_train_chk[334:667], rpc_train_chk[667:1000]
    rpc_ex_a, rpc_ex_b, rpc_ex_c = rpc_train_ex[:66], rpc_train_ex[66:133], rpc_train_ex[133:200]
    sku_a, sku_b, sku_c = sku_train[:200], sku_train[200:400], sku_train[400:600]

    chunk_a = coco_tr_a[:400] + rpc_chk_a + rpc_ex_a + sku_a
    chunk_b = coco_tr_b[:400] + rpc_chk_b + rpc_ex_b + sku_b
    chunk_c = coco_tr_c[:400] + rpc_chk_c + rpc_ex_c + sku_c
    rng.shuffle(chunk_a)
    rng.shuffle(chunk_b)
    rng.shuffle(chunk_c)

    val_items = coco_val[:100] + rpc_val[:100] + sku_val[:100]
    test_items = coco_test[:100] + rpc_test[:100] + sku_test[:100]

    seen_hashes = set(baseline_hashes)
    val_recs, val_cls = copy_and_write_labels(val_items, DET_V2_ROOT, "val", "det", seen_hashes)
    test_recs, test_cls = copy_and_write_labels(test_items, DET_V2_ROOT, "test", "det", seen_hashes)

    recs_a, cls_a = copy_and_write_labels(chunk_a, DET_V2_ROOT, "train", "det", seen_hashes, "det_mA")
    recs_b, cls_b = copy_and_write_labels(chunk_b, DET_V2_ROOT, "train", "det", seen_hashes, "det_mB")
    recs_c, cls_c = copy_and_write_labels(chunk_c, DET_V2_ROOT, "train", "det", seen_hashes, "det_mC")

    recs_a = recs_a[:1000]
    recs_b = recs_b[:1000]
    recs_c = recs_c[:1000]
    train_recs = recs_a + recs_b + recs_c
    train_cls = cls_a + cls_b + cls_c

    split_records = {"train": train_recs, "val": val_recs, "test": test_recs}
    milestone_files = write_milestone_yamls_and_lists(
        DET_V2_ROOT,
        train_recs,
        [("milestone_a_1000", 1000), ("milestone_b_2000", 2000), ("milestone_c_3000", 3000)],
        DET_CLASSES,
        "det",
    )

    integrity = verify_dataset_integrity(
        DET_V2_ROOT, "det", len(DET_CLASSES), baseline_hashes, split_records, milestone_files
    )
    src_breakdown = {
        s_name: dict(Counter(r["source"] for r in recs))
        for s_name, recs in split_records.items()
    }
    manifest = {
        "dataset_name": "retail_detection_v2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sources": ["RPC (checkout + exemplar)", "SKU-110K", "COCO 2017 Train retail scenes"],
        "classes": {i: n for i, n in enumerate(DET_CLASSES)},
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "source_breakdown": src_breakdown,
        "class_instance_counts": {
            "train_3000": {DET_CLASSES[k]: int(v) for k, v in sorted(train_cls.items())},
            "val_300": {DET_CLASSES[k]: int(v) for k, v in sorted(val_cls.items())},
            "test_300": {DET_CLASSES[k]: int(v) for k, v in sorted(test_cls.items())},
        },
        "yamls": {
            "1000": str((DET_V2_ROOT / "det_1000.yaml").resolve()),
            "2000": str((DET_V2_ROOT / "det_2000.yaml").resolve()),
            "3000": str((DET_V2_ROOT / "det_3000.yaml").resolve()),
        },
    }
    (DET_V2_ROOT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DET_V2_ROOT / "integrity_report.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    print("[DET_V2] Done:", json.dumps(integrity, indent=2))
    return {"manifest": manifest, "integrity": integrity}


def main() -> None:
    rng = random.Random(SEED)
    baseline_hashes, excluded_stems = collect_baseline_exclusions()
    print(f"[INIT] Baseline exclusions: {len(baseline_hashes)} hashes, {len(excluded_stems)} stems")

    coco_candidates = parse_coco_retail_candidates(excluded_stems)
    used_coco_ids: Set[int] = set()

    build_segmentation_v2(coco_candidates, used_coco_ids, baseline_hashes, rng)
    build_detection_v2(coco_candidates, used_coco_ids, baseline_hashes, rng)


if __name__ == "__main__":
    main()
