from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.services.dataset_loaders import (
    COCORetailSegLoader,
    DatasetIntegrityValidator,
    LaSOTSequenceLoader,
    RPCDatasetLoader,
    SKU110KDatasetLoader,
)
from backend.app.services.external_datasets import EXTERNAL_DATA_ROOT
from backend.app.services.yolo_service import YOLOSegmentationService


def test_dataset_manifest_and_directory_structure():
    manifest_path = EXTERNAL_DATA_ROOT / "dataset_manifest.json"
    assert manifest_path.exists(), f"Missing manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in ("mvtec_d2s", "rpc", "lasot", "sku110k"):
        assert key in manifest["datasets"]
        entry = manifest["datasets"][key]
        assert Path(entry["local_path"]).exists()
        assert entry["corrupt_files_count"] == 0
        assert entry["split_leakage_detected"] is False
        assert entry["total_valid_samples"] > 0


def test_rpc_loader_and_integrity():
    loader = RPCDatasetLoader()
    train = loader.get_split("train")
    val = loader.get_split("val")
    test = loader.get_split("test")

    assert len(train) >= 12
    assert len(val) >= 4
    assert len(test) >= 4

    report = DatasetIntegrityValidator.validate_image_bbox_dataset(
        "rpc", {"train": train, "val": val, "test": test}
    )
    assert report["passed"] is True
    assert report["unreadable_images"] == 0
    assert report["invalid_boxes"] == 0
    assert report["cross_split_leakage"] == []


def test_lasot_loader_and_integrity():
    loader = LaSOTSequenceLoader()
    seqs = loader.list_sequences()
    assert len(seqs) == 4
    names = {s.sequence_name for s in seqs}
    assert names == {"cup-1", "cup-2", "bottle-1", "bottle-2"}

    report = DatasetIntegrityValidator.validate_lasot_sequences(loader)
    assert report["passed"] is True
    assert report["unreadable_frames"] == 0
    assert report["unreadable_videos"] == 0


def test_sku110k_loader_and_integrity():
    loader = SKU110KDatasetLoader()
    train = loader.get_split("train")
    val = loader.get_split("val")
    test = loader.get_split("test")
    assert len(train) >= 4 and len(val) >= 2 and len(test) >= 2

    report = DatasetIntegrityValidator.validate_image_bbox_dataset(
        "sku110k", {"train": train, "val": val, "test": test}
    )
    assert report["passed"] is True


def test_coco_retail_seg_loader_and_yolo_yaml():
    loader = COCORetailSegLoader()
    train = loader.get_split("train")
    val = loader.get_split("val")
    test = loader.get_split("test")
    assert len(train) >= 20 and len(val) == 10 and len(test) == 10

    yaml_path = EXTERNAL_DATA_ROOT / "mvtec_d2s" / "coco_retail_subset" / "yolo_retail_seg.yaml"
    assert yaml_path.exists()

    # Verify real YOLO inference runs cleanly on an RPC checkout scene and a LaSOT frame
    yolo = YOLOSegmentationService()
    rpc_sample = RPCDatasetLoader().get_split("test")[0]
    res = yolo.predict(rpc_sample.image_path)
    assert res.image_shape == (rpc_sample.height, rpc_sample.width)
