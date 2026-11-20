"""
Re-evaluate LaSOT tracking across:
1. Baseline pretrained `yolov8n-seg.pt` (`coco_seg`)
2. Fine-tuned SKU-110K shelf detector `sku110k_yolov8n_best.pt` (`retail_detector`)
3. Fine-tuned COCO Retail Seg `coco_retail_yolov8n_seg_best.pt` (`retail_seg`)

Run:
  .\venv\Scripts\python.exe -u backend\scripts\reevaluate_tracking_and_compare.py
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.services.dataset_loaders import LaSOTSequenceLoader
from backend.app.services.video_service import VideoProcessingService
from backend.app.services.yolo_service import YOLOSegmentationService


def compute_iou_xyxy(
    box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_tracker_on_lasot(
    detector_mode: str,
    sequences: List[Any],
    vid_svc: VideoProcessingService,
) -> List[Dict[str, Any]]:
    svc = YOLOSegmentationService(detector_mode=detector_mode)
    # Only filter non-product COCO classes when using an 80-class COCO detector
    only_prod = detector_mode in ("coco_seg", "retail_seg")
    out: List[Dict[str, Any]] = []

    for seq in sequences:
        sampled = list(
            vid_svc.iter_sampled_frames(seq.compiled_video_path, sample_every_n_frames=1)
        )
        track_res = svc.track_video_frames(sampled, only_product_candidates=only_prod)
        gt_by_fidx = {f.video_frame_index: f for f in seq.frames}

        visible_gt = 0
        matched_gt = 0
        missed_frames = 0
        matched_tids: Set[int] = set()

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
            else:
                missed_frames += 1

        out.append(
            {
                "detector_mode": detector_mode,
                "weights": svc.weights_path.name,
                "sequence_name": seq.sequence_name,
                "category": seq.category,
                "frames_evaluated": track_res.frames_processed,
                "visible_gt_frames": visible_gt,
                "localized_frames_iou_ge_0_30": matched_gt,
                "missed_frames": missed_frames,
                "target_track_fragments": len(matched_tids),
                "total_tracks_in_scene": len(track_res.tracks),
                "processing_time_sec": track_res.processing_time_sec,
            }
        )
    return out


def main() -> None:
    lasot_loader = LaSOTSequenceLoader()
    sequences = lasot_loader.list_sequences()
    vid_svc = VideoProcessingService()

    results = {}
    for mode in ("coco_seg", "retail_detector", "retail_seg"):
        print(f"Evaluating LaSOT tracking with detector_mode={mode}...")
        results[mode] = evaluate_tracker_on_lasot(mode, sequences, vid_svc)

    out_path = PROJECT_ROOT / "outputs" / "verification" / "tracking_comparison_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Tracking comparison report saved to {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
