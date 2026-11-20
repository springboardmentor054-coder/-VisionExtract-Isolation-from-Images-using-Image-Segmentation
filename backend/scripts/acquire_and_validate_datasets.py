"""
Acquisition, Integrity Validation & Baseline Inference Verification Script
for VisionExtract 2.0 External Datasets.

Run with:
  .\venv\Scripts\python.exe backend\scripts\acquire_and_validate_datasets.py
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np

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
from backend.app.services.external_datasets import (
    EXTERNAL_DATA_ROOT,
    acquire_and_prepare_lasot_subset,
    acquire_and_prepare_mvtec_d2s_and_retail_seg,
    acquire_and_prepare_rpc_subset,
    acquire_and_prepare_sku110k_subset,
)
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.identity_engine import ProductIdentityEngine
from backend.app.services.understanding_engine import ProductUnderstandingEngine
from backend.app.services.yolo_service import YOLOSegmentationService


def compute_iou_xyxy(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def run_baseline_verification() -> Dict[str, Any]:
    """
    Execute real baseline inference using pretrained YOLOv8n-seg, ResNet34-UNet,
    EasyOCR, and ProductIdentityEngine across the acquired external dataset samples.
    """
    yolo = YOLOSegmentationService()
    unet_hybrid = HybridSegmentationService()
    understanding = ProductUnderstandingEngine()
    identity = ProductIdentityEngine(unet_pipeline=unet_hybrid.unet_pipeline)
    validator = DatasetIntegrityValidator()

    out_dir = PROJECT_ROOT / "outputs" / "verification" / "dataset_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Integrity Validation
    # ------------------------------------------------------------------
    rpc_loader = RPCDatasetLoader()
    sku_loader = SKU110KDatasetLoader()
    lasot_loader = LaSOTSequenceLoader()
    coco_retail_loader = COCORetailSegLoader()

    rpc_val_res = validator.validate_image_bbox_dataset(
        "rpc",
        {s: rpc_loader.get_split(s) for s in ("train", "val", "test")},
    )
    sku_val_res = validator.validate_image_bbox_dataset(
        "sku110k",
        {s: sku_loader.get_split(s) for s in ("train", "val", "test")},
    )
    lasot_val_res = validator.validate_lasot_sequences(lasot_loader)

    # Validate COCO retail subset readability and polygons
    coco_samples_all = (
        coco_retail_loader.get_split("train")
        + coco_retail_loader.get_split("val")
        + coco_retail_loader.get_split("test")
    )
    coco_unreadable = sum(1 for s in coco_samples_all if cv2.imread(str(s["image_path"])) is None)
    coco_retail_val_res = {
        "dataset": "coco_retail_subset",
        "total_images_checked": len(coco_samples_all),
        "unreadable_images": coco_unreadable,
        "total_polygon_annotations": sum(len(s["annotations"]) for s in coco_samples_all),
        "passed": coco_unreadable == 0 and len(coco_samples_all) == 40,
    }

    # ------------------------------------------------------------------
    # 2. Baseline Inference on RPC (Checkout Detection, OCR & Visual Similarity)
    # ------------------------------------------------------------------
    rpc_train = rpc_loader.get_split("train")
    rpc_test = rpc_loader.get_split("test")

    # Group train exemplars by SKU category to measure same-SKU vs different-SKU embedding similarity
    emb_by_sku: Dict[int, List[np.ndarray]] = {}
    ocr_nonempty_count = 0
    for sample in rpc_train[:12]:
        img_bgr = cv2.imread(str(sample.image_path))
        x, y, bw, bh = sample.annotations[0]["bbox_xywh"]
        sku_id = int(sample.annotations[0]["category_id"])
        ix1, iy1 = max(0, int(x)), max(0, int(y))
        ix2, iy2 = min(sample.width, int(x + bw)), min(sample.height, int(y + bh))
        crop = img_bgr[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            continue
        emb = identity.extract_visual_embedding(crop)
        emb_by_sku.setdefault(sku_id, []).append(emb)
        ocr_items = understanding.run_ocr_on_crop(crop)
        if ocr_items:
            ocr_nonempty_count += 1

    same_sku_sims: List[float] = []
    diff_sku_sims: List[float] = []
    sku_keys = sorted(emb_by_sku.keys())
    for sk in sku_keys:
        if len(emb_by_sku[sk]) >= 2:
            same_sku_sims.append(identity.cosine_similarity(emb_by_sku[sk][0], emb_by_sku[sk][1]))
    for i in range(len(sku_keys)):
        for j in range(i + 1, len(sku_keys)):
            diff_sku_sims.append(
                identity.cosine_similarity(emb_by_sku[sku_keys[i]][0], emb_by_sku[sku_keys[j]][0])
            )

    # Run pretrained COCO-80 YOLO on RPC checkout test scenes
    rpc_gt_total = 0
    rpc_yolo_det_total = 0
    rpc_yolo_matched_gt = 0
    for sample in rpc_test:
        res = yolo.predict(
            sample.image_path,
            only_product_candidates=True,
            save_visualization_path=out_dir / f"rpc_yolo_{sample.sample_id}.png",
        )
        rpc_yolo_det_total += res.num_detections
        gt_boxes = [
            (a["bbox_xywh"][0], a["bbox_xywh"][1], a["bbox_xywh"][0] + a["bbox_xywh"][2], a["bbox_xywh"][1] + a["bbox_xywh"][3])
            for a in sample.annotations
        ]
        rpc_gt_total += len(gt_boxes)
        for gt_b in gt_boxes:
            if any(compute_iou_xyxy(gt_b, d.bbox_xyxy) >= 0.50 for d in res.detections):
                rpc_yolo_matched_gt += 1

    # ------------------------------------------------------------------
    # 3. Baseline Inference on COCO Retail Seg Subset (Segmentation IoU vs Ground-Truth Masks)
    # ------------------------------------------------------------------
    from pycocotools import mask as coco_mask_util

    coco_val_samples = coco_retail_loader.get_split("val")
    yolo_gt_ious: List[float] = []
    unet_roi_gt_ious: List[float] = []
    cross_model_agreements: List[float] = []

    for sample in coco_val_samples[:6]:
        img_bgr = cv2.imread(str(sample["image_path"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = img_bgr.shape[:2]
        yolo_res = yolo.predict(img_bgr, only_product_candidates=True)

        for ann in sample["annotations"][:2]:
            rle = coco_mask_util.frPyObjects(ann["segmentation"], h_img, w_img)
            gt_mask = coco_mask_util.decode(coco_mask_util.merge(rle)).astype(np.float32)

            gx, gy, gbw, gbh = ann["bbox_xywh"]
            gt_xyxy = (gx, gy, gx + gbw, gy + gbh)
            rx1, ry1, rx2, ry2 = unet_hybrid.compute_padded_roi(gt_xyxy, w_img, h_img)

            # Evaluate ResNet34-UNet ROI mask against ground-truth mask inside ROI
            roi_rgb = img_rgb[ry1:ry2, rx1:rx2]
            if roi_rgb.size == 0:
                continue
            _, unet_roi_mask = unet_hybrid.unet_pipeline.segment_array(roi_rgb, refinement=True)
            gt_roi_mask = gt_mask[ry1:ry2, rx1:rx2]
            unet_iou = HybridSegmentationService.compute_binary_iou(unet_roi_mask, gt_roi_mask)
            unet_roi_gt_ious.append(unet_iou)

            # Evaluate best matching YOLO instance mask against GT mask
            best_yolo_det = None
            best_box_iou = 0.0
            for d in yolo_res.detections:
                bi = compute_iou_xyxy(gt_xyxy, d.bbox_xyxy)
                if bi > best_box_iou:
                    best_box_iou = bi
                    best_yolo_det = d
            if best_yolo_det is not None and best_box_iou >= 0.30:
                y_roi = best_yolo_det.instance_mask[ry1:ry2, rx1:rx2].astype(np.float32)
                yolo_gt_ious.append(HybridSegmentationService.compute_binary_iou(y_roi, gt_roi_mask))
                cross_model_agreements.append(
                    HybridSegmentationService.compute_binary_iou(y_roi, unet_roi_mask)
                )

    # ------------------------------------------------------------------
    # 4. Baseline Inference on LaSOT Real Video Sequences (YOLO + ByteTrack vs GT BBox)
    # ------------------------------------------------------------------
    from backend.app.services.video_service import VideoProcessingService

    vid_svc = VideoProcessingService()
    lasot_eval: List[Dict[str, Any]] = []
    for seq in lasot_loader.list_sequences():
        sampled = list(vid_svc.iter_sampled_frames(seq.compiled_video_path, sample_every_n_frames=1))
        track_res = yolo.track_video_frames(sampled, only_product_candidates=True)
        # Measure localization IoU@0.5 against LaSOT frame ground truth on visible frames
        visible_gt = 0
        matched_gt = 0
        matched_tids: Set[int] = set()

        gt_by_fidx = {f.video_frame_index: f for f in seq.frames}
        for fr in track_res.frame_results:
            gt_f = gt_by_fidx.get(fr.frame_index)
            if gt_f is None or gt_f.full_occlusion == 1 or gt_f.out_of_view == 1:
                continue
            gx, gy, gw, gh = gt_f.gt_bbox_xywh
            if gw <= 0 or gh <= 0:
                continue
            visible_gt += 1
            gt_xyxy = (gx, gy, gx + gw, gy + gh)
            best_det = None
            best_iou = 0.0
            for d in fr.detections:
                ov = compute_iou_xyxy(gt_xyxy, d.bbox_xyxy)
                if ov > best_iou:
                    best_iou = ov
                    best_det = d
            if best_det is not None and best_iou >= 0.30:
                matched_gt += 1
                if best_det.track_id is not None:
                    matched_tids.add(best_det.track_id)

        lasot_eval.append(
            {
                "sequence_name": seq.sequence_name,
                "category": seq.category,
                "frames_evaluated": track_res.frames_processed,
                "visible_gt_frames": visible_gt,
                "matched_frames_iou_ge_0_30": matched_gt,
                "target_track_fragments_observed": len(matched_tids),
                "total_tracks_in_scene": len(track_res.tracks),
                "processing_time_sec": track_res.processing_time_sec,
            }
        )

    # ------------------------------------------------------------------
    # 5. Baseline Inference on SKU-110K Crowded Shelf Images
    # ------------------------------------------------------------------
    sku_test = sku_loader.get_split("test")
    sku_gt_total = 0
    sku_det_total = 0
    for sample in sku_test:
        res = yolo.predict(
            sample.image_path,
            only_product_candidates=True,
            save_visualization_path=out_dir / f"sku110k_yolo_{sample.sample_id}.png",
        )
        sku_gt_total += len(sample.annotations)
        sku_det_total += res.num_detections

    return {
        "integrity_validation": {
            "rpc": rpc_val_res,
            "sku110k": sku_val_res,
            "lasot": lasot_val_res,
            "coco_retail_subset": coco_retail_val_res,
        },
        "baseline_inference": {
            "rpc_checkout_and_reid": {
                "train_exemplars_evaluated": len(rpc_train[:12]),
                "same_sku_pairs_evaluated": len(same_sku_sims),
                "mean_same_sku_embedding_cos_sim": round(float(np.mean(same_sku_sims)), 4)
                if same_sku_sims
                else None,
                "diff_sku_pairs_evaluated": len(diff_sku_sims),
                "mean_diff_sku_embedding_cos_sim": round(float(np.mean(diff_sku_sims)), 4)
                if diff_sku_sims
                else None,
                "exemplars_with_ocr_text_detected": ocr_nonempty_count,
                "test_checkout_images": len(rpc_test),
                "test_gt_product_boxes": rpc_gt_total,
                "pretrained_coco_yolo_detections": rpc_yolo_det_total,
                "pretrained_coco_yolo_box_recall_at_iou05": round(
                    rpc_yolo_matched_gt / max(1, rpc_gt_total), 4
                ),
                "note": "Zero-shot pretrained COCO-80 YOLO is not trained on Chinese/retail SKU boxes; this measures the domain gap justifying fine-tuning.",
            },
            "coco_retail_segmentation": {
                "roi_masks_evaluated": len(unet_roi_gt_ious),
                "resnet34_unet_roi_mean_iou_vs_gt": round(float(np.mean(unet_roi_gt_ious)), 4)
                if unet_roi_gt_ious
                else None,
                "yolov8n_seg_mean_iou_vs_gt": round(float(np.mean(yolo_gt_ious)), 4)
                if yolo_gt_ious
                else None,
                "cross_model_mask_agreement_iou": round(
                    float(np.mean(cross_model_agreements)), 4
                )
                if cross_model_agreements
                else None,
            },
            "lasot_video_tracking": lasot_eval,
            "sku110k_crowded_shelf": {
                "test_images_evaluated": len(sku_test),
                "gt_shelf_item_boxes": sku_gt_total,
                "pretrained_coco_yolo_detections": sku_det_total,
                "detection_coverage_ratio": round(sku_det_total / max(1, sku_gt_total), 4),
                "note": "Illustrates severe domain gap of generic COCO-80 YOLO on dense 100+ item retail shelves.",
            },
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    EXTERNAL_DATA_ROOT.mkdir(parents=True, exist_ok=True)

    print("1/4 Preparing MVTec D2S metadata/blocker + COCO Retail Instance Segmentation subset...")
    mvtec_entry = acquire_and_prepare_mvtec_d2s_and_retail_seg()

    print("2/4 Acquiring Retail Product Checkout (RPC) multi-split subset...")
    rpc_entry = acquire_and_prepare_rpc_subset()

    print("3/4 Extracting LaSOT real video tracking sequence subsets (cup-1, cup-2, bottle-1, bottle-2)...")
    lasot_entry = acquire_and_prepare_lasot_subset()

    print("4/4 Acquiring SKU-110K crowded-shelf detection subset...")
    sku_entry = acquire_and_prepare_sku110k_subset()

    print("Running integrity validation & baseline inference verification...")
    baseline_results = run_baseline_verification()

    manifest = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_acquisition_and_validation_sec": round(time.perf_counter() - t0, 2),
        "datasets": {
            "mvtec_d2s": asdict(mvtec_entry),
            "rpc": asdict(rpc_entry),
            "lasot": asdict(lasot_entry),
            "sku110k": asdict(sku_entry),
        },
        "validation_and_baseline": baseline_results,
    }

    manifest_path = EXTERNAL_DATA_ROOT / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
