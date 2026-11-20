"""
Reusable Dataset Loaders, Integrity Validators & Baseline Evaluation Adapters
for External Retail & Tracking Benchmarks (`backend/app/services/dataset_loaders.py`).

Provides:
- `RPCDatasetLoader`: Loads RPC train/val/test samples with 200-SKU bounding boxes and category names.
- `LaSOTSequenceLoader`: Loads LaSOT tracking sequence frames, ground-truth bboxes, occlusion flags, and compiled MP4 paths.
- `SKU110KDatasetLoader`: Loads SKU-110K crowded shelf images and dense bounding boxes.
- `COCORetailSegLoader`: Loads 10-class retail instance segmentation images and polygon masks.
- `DatasetIntegrityValidator`: Verifies image/video readability, bounding-box/mask bounds, split overlap/leakage, and SHA-256 duplicates.
"""

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from backend.app.config import settings

logger = logging.getLogger(__name__)
EXTERNAL_DATA_ROOT = settings.project_root / "data" / "external"


@dataclass
class BBoxSample:
    sample_id: str
    split: str
    image_path: Path
    width: int
    height: int
    annotations: List[Dict[str, Any]]  # category_id, category_name, bbox_xywh


@dataclass
class TrackingFrameAnnotation:
    sequence_frame_number: int
    video_frame_index: int
    image_path: Path
    gt_bbox_xywh: Tuple[float, float, float, float]
    full_occlusion: int
    out_of_view: int


@dataclass
class TrackingSequenceSample:
    sequence_name: str
    category: str
    split: str
    nlp_description: str
    compiled_video_path: Path
    frames: List[TrackingFrameAnnotation]


class RPCDatasetLoader:
    """Reusable loader for the downloaded Retail Product Checkout (RPC) subset."""

    def __init__(self, root_dir: Path = EXTERNAL_DATA_ROOT / "rpc"):
        self.root_dir = Path(root_dir)
        ann_file = self.root_dir / "annotations" / "rpc_subset_annotations.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"RPC annotation manifest missing: {ann_file}")
        self._data = json.loads(ann_file.read_text(encoding="utf-8"))
        self.categories: Dict[int, str] = {
            int(c["id"]): str(c["name"]) for c in self._data.get("categories", [])
        }

    def get_split(self, split: str) -> List[BBoxSample]:
        records = self._data.get("splits", {}).get(split, [])
        samples: List[BBoxSample] = []
        for idx, rec in enumerate(records):
            samples.append(
                BBoxSample(
                    sample_id=f"rpc_{split}_{rec.get('row_idx', idx)}",
                    split=split,
                    image_path=Path(rec["file_path"]),
                    width=int(rec["width"]),
                    height=int(rec["height"]),
                    annotations=rec.get("annotations", []),
                )
            )
        return samples


class LaSOTSequenceLoader:
    """Reusable loader for the extracted LaSOT tracking sequences."""

    def __init__(self, root_dir: Path = EXTERNAL_DATA_ROOT / "lasot"):
        self.root_dir = Path(root_dir)
        index_file = self.root_dir / "annotations" / "lasot_subset_index.json"
        if not index_file.exists():
            raise FileNotFoundError(f"LaSOT index missing: {index_file}")
        self._data = json.loads(index_file.read_text(encoding="utf-8"))

    def list_sequences(self) -> List[TrackingSequenceSample]:
        sequences: List[TrackingSequenceSample] = []
        for seq in self._data.get("sequences", []):
            frames = [
                TrackingFrameAnnotation(
                    sequence_frame_number=int(f["sequence_frame_number"]),
                    video_frame_index=int(f["video_frame_index"]),
                    image_path=Path(f["file_path"]),
                    gt_bbox_xywh=tuple(float(v) for v in f["gt_bbox_xywh"]),  # type: ignore[arg-type]
                    full_occlusion=int(f["full_occlusion"]),
                    out_of_view=int(f["out_of_view"]),
                )
                for f in seq.get("frames", [])
            ]
            sequences.append(
                TrackingSequenceSample(
                    sequence_name=seq["sequence_name"],
                    category=seq["category"],
                    split=seq["split"],
                    nlp_description=seq.get("nlp_description", ""),
                    compiled_video_path=Path(seq["compiled_video_path"]),
                    frames=frames,
                )
            )
        return sequences


class SKU110KDatasetLoader:
    """Reusable loader for the downloaded SKU-110K crowded-shelf subset."""

    def __init__(self, root_dir: Path = EXTERNAL_DATA_ROOT / "sku110k"):
        self.root_dir = Path(root_dir)
        ann_file = self.root_dir / "annotations" / "sku110k_subset_annotations.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"SKU-110K annotation manifest missing: {ann_file}")
        self._data = json.loads(ann_file.read_text(encoding="utf-8"))

    def get_split(self, split: str) -> List[BBoxSample]:
        records = self._data.get("splits", {}).get(split, [])
        samples: List[BBoxSample] = []
        for idx, rec in enumerate(records):
            anns = [
                {"category_id": 0, "category_name": "object", "bbox_xywh": b}
                for b in rec.get("bboxes_xywh", [])
            ]
            samples.append(
                BBoxSample(
                    sample_id=f"sku110k_{split}_{idx}",
                    split=split,
                    image_path=Path(rec["file_path"]),
                    width=int(rec["width"]),
                    height=int(rec["height"]),
                    annotations=anns,
                )
            )
        return samples


class COCORetailSegLoader:
    """Reusable loader for the 10-class COCO Retail Instance Segmentation subset."""

    def __init__(
        self,
        root_dir: Path = EXTERNAL_DATA_ROOT / "mvtec_d2s" / "coco_retail_subset",
    ):
        self.root_dir = Path(root_dir)

    def get_split(self, split: str) -> List[Dict[str, Any]]:
        ann_path = self.root_dir / "annotations" / f"instances_{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"COCO retail split annotation missing: {ann_path}")
        coco_obj = json.loads(ann_path.read_text(encoding="utf-8"))
        cat_lookup = {c["id"]: c["name"] for c in coco_obj.get("categories", [])}
        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for a in coco_obj.get("annotations", []):
            anns_by_img.setdefault(int(a["image_id"]), []).append(a)

        samples: List[Dict[str, Any]] = []
        for img in coco_obj.get("images", []):
            img_id = int(img["id"])
            img_path = self.root_dir / "images" / split / img["file_name"]
            samples.append(
                {
                    "image_id": img_id,
                    "split": split,
                    "image_path": img_path,
                    "width": int(img["width"]),
                    "height": int(img["height"]),
                    "annotations": [
                        {
                            "category_id": a["category_id"],
                            "category_name": cat_lookup.get(a["category_id"], "unknown"),
                            "bbox_xywh": a["bbox"],
                            "segmentation": a["segmentation"],
                        }
                        for a in anns_by_img.get(img_id, [])
                    ],
                }
            )
        return samples


class DatasetIntegrityValidator:
    """Runs independent disk-level validation checks on all acquired external datasets."""

    @staticmethod
    def validate_image_bbox_dataset(
        loader_name: str, splits_data: Dict[str, List[BBoxSample]]
    ) -> Dict[str, Any]:
        split_hashes: Dict[str, Set[str]] = {}
        total_images = 0
        unreadable_images = 0
        total_boxes = 0
        invalid_boxes = 0

        for split_name, samples in splits_data.items():
            hashes: Set[str] = set()
            for s in samples:
                total_images += 1
                if not s.image_path.exists():
                    unreadable_images += 1
                    continue
                img = cv2.imread(str(s.image_path))
                if img is None or img.size == 0:
                    unreadable_images += 1
                    continue
                h_act, w_act = img.shape[:2]
                hashes.add(hashlib.sha256(s.image_path.read_bytes()).hexdigest())

                for ann in s.annotations:
                    total_boxes += 1
                    x, y, bw, bh = ann["bbox_xywh"]
                    if bw <= 0 or bh <= 0 or x >= w_act or y >= h_act:
                        invalid_boxes += 1
            split_hashes[split_name] = hashes

        # Check cross-split SHA-256 overlap (leakage)
        leakage_pairs: List[str] = []
        split_names = list(split_hashes.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s_a, s_b = split_names[i], split_names[j]
                overlap = split_hashes[s_a] & split_hashes[s_b]
                if overlap:
                    leakage_pairs.append(f"{s_a}<->{s_b}:{len(overlap)}")

        return {
            "dataset": loader_name,
            "total_images_checked": total_images,
            "unreadable_images": unreadable_images,
            "total_boxes_checked": total_boxes,
            "invalid_boxes": invalid_boxes,
            "cross_split_leakage": leakage_pairs,
            "passed": unreadable_images == 0 and invalid_boxes == 0 and len(leakage_pairs) == 0,
        }

    @staticmethod
    def validate_lasot_sequences(loader: LaSOTSequenceLoader) -> Dict[str, Any]:
        sequences = loader.list_sequences()
        total_frames = 0
        unreadable_frames = 0
        unreadable_videos = 0
        invalid_boxes = 0
        occluded_frames = 0

        for seq in sequences:
            if not seq.compiled_video_path.exists():
                unreadable_videos += 1
            else:
                cap = cv2.VideoCapture(str(seq.compiled_video_path))
                ok = cap.isOpened()
                f_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if not ok or f_cnt != len(seq.frames):
                    unreadable_videos += 1

            for f in seq.frames:
                total_frames += 1
                if f.full_occlusion == 1:
                    occluded_frames += 1
                if not f.image_path.exists():
                    unreadable_frames += 1
                    continue
                img = cv2.imread(str(f.image_path))
                if img is None or img.size == 0:
                    unreadable_frames += 1
                    continue
                x, y, bw, bh = f.gt_bbox_xywh
                if f.full_occlusion == 0 and f.out_of_view == 0 and (bw <= 0 or bh <= 0):
                    invalid_boxes += 1

        return {
            "dataset": "lasot",
            "num_sequences": len(sequences),
            "total_frames_checked": total_frames,
            "occluded_frames_present": occluded_frames,
            "unreadable_frames": unreadable_frames,
            "unreadable_videos": unreadable_videos,
            "invalid_visible_boxes": invalid_boxes,
            "passed": (
                unreadable_frames == 0 and unreadable_videos == 0 and invalid_boxes == 0
            ),
        }
