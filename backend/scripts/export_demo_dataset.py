"""
Export sanitized real VisionExtract V4 5-video evaluation outputs for static Demo Mode.

Reads `outputs/verification/v3_eval_tmp/v3_final.db` and copies:
- All persisted product visual assets -> `frontend/public/demo/assets/asset_<id><ext>`
- All 5 evaluation videos -> `frontend/public/demo/videos/job_<id>.mp4`
- Complete sanitized JSON dataset -> `frontend/src/data/demoDataset.json`

Removes all local filesystem paths, personal/WhatsApp filenames, and sensitive metadata.
Does not invent or modify any detections, OCR results, confidence scores, or agent logs.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "outputs" / "verification" / "v3_eval_tmp" / "v3_final.db"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
OUT_JSON = FRONTEND_DIR / "src" / "data" / "demoDataset.json"
OUT_ASSETS_DIR = FRONTEND_DIR / "public" / "demo" / "assets"
OUT_VIDEOS_DIR = FRONTEND_DIR / "public" / "demo" / "videos"

SANITIZED_FILENAMES = {
    1: "retail_desk_scan_01.mp4",
    2: "bottle-1.mp4",
    3: "bottle-2.mp4",
    4: "cup-1.mp4",
    5: "cup-2.mp4",
}


def _parse_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


def _sanitize_nested(obj: Any) -> Any:
    """Recursively strip any local Windows/POSIX paths from JSON blobs."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(v, str) and (":\\" in v or "/outputs/" in v or "\\outputs\\" in v or "\\storage\\" in v):
                out[k] = Path(v).name
            else:
                out[k] = _sanitize_nested(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_nested(x) for x in obj]
    if isinstance(obj, str) and (":\\" in obj or "\\storage\\" in obj or "\\outputs\\" in obj):
        return Path(obj).name
    return obj


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Evaluation database not found at {DB_PATH}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if OUT_ASSETS_DIR.exists():
        shutil.rmtree(OUT_ASSETS_DIR)
    OUT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    if OUT_VIDEOS_DIR.exists():
        shutil.rmtree(OUT_VIDEOS_DIR)
    OUT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # 1. Export VideoJobs & copy evaluation videos
    raw_jobs = [dict(r) for r in cur.execute("SELECT * FROM video_jobs ORDER BY id ASC").fetchall()]
    jobs: List[Dict[str, Any]] = []
    video_urls: Dict[str, str] = {}
    for j in raw_jobs:
        jid = int(j["id"])
        clean_name = SANITIZED_FILENAMES.get(jid, f"demo_video_{jid}.mp4")
        src_video = Path(j["file_path"]) if j.get("file_path") else None
        public_video_url = None
        if src_video and src_video.exists():
            dst_video = OUT_VIDEOS_DIR / f"job_{jid}.mp4"
            shutil.copy2(src_video, dst_video)
            public_video_url = f"/demo/videos/job_{jid}.mp4"
            video_urls[str(jid)] = public_video_url

        jobs.append(
            {
                "id": jid,
                "filename": clean_name,
                "original_filename": clean_name,
                "file_path": public_video_url or "",
                "file_size_bytes": int(j["file_size_bytes"] or 0),
                "sha256_hash": j["sha256_hash"],
                "mime_type": j["mime_type"] or "video/mp4",
                "duration_sec": j["duration_sec"],
                "fps": j["fps"],
                "width": j["width"],
                "height": j["height"],
                "total_frames": j["total_frames"],
                "sampled_frames": int(j["sampled_frames"] or 0),
                "detections_count": int(j["detections_count"] or 0),
                "tracks_count": int(j["tracks_count"] or 0),
                "processing_time_sec": j["processing_time_sec"],
                "status": j["status"],
                "current_stage": j["current_stage"] or "COMPLETED",
                "progress_percent": float(j["progress_percent"] or 100.0),
                "error_message": j["error_message"],
                "retry_count": int(j["retry_count"] or 0),
                "max_retries": int(j["max_retries"] or 3),
                "worker_lock_id": "recorded-v4-pipeline",
                "processing_params_json": _sanitize_nested(_parse_json(j["processing_params_json"], {})),
                "started_at": j["started_at"],
                "completed_at": j["completed_at"],
                "created_at": j["created_at"],
                "updated_at": j["updated_at"],
            }
        )

    # 2. Export ProductAssets & copy image files
    raw_assets = [dict(r) for r in cur.execute("SELECT * FROM product_assets ORDER BY id ASC").fetchall()]
    assets: List[Dict[str, Any]] = []
    asset_urls: Dict[str, str] = {}
    asset_path_to_public: Dict[str, str] = {}
    copied_assets = 0
    missing_assets = 0

    for a in raw_assets:
        aid = int(a["id"])
        src_path = Path(a["file_path"]) if a.get("file_path") else None
        public_url = ""
        if src_path and src_path.exists():
            ext = src_path.suffix.lower() or ".png"
            dst_path = OUT_ASSETS_DIR / f"asset_{aid}{ext}"
            shutil.copy2(src_path, dst_path)
            public_url = f"/demo/assets/asset_{aid}{ext}"
            asset_urls[str(aid)] = public_url
            asset_path_to_public[str(src_path)] = public_url
            copied_assets += 1
        else:
            missing_assets += 1

        assets.append(
            {
                "id": aid,
                "product_id": a["product_id"],
                "observation_id": a["observation_id"],
                "video_job_id": a["video_job_id"],
                "asset_type": a["asset_type"],
                "file_path": public_url,
                "width": int(a["width"] or 0),
                "height": int(a["height"] or 0),
                "channels": int(a["channels"] or 4),
                "has_alpha_channel": bool(a["has_alpha_channel"]),
                "file_size_bytes": int(a["file_size_bytes"] or 0),
                "sha256_hash": a["sha256_hash"],
                "quality_score": float(a["quality_score"] or 0.0),
                "is_primary": bool(a["is_primary"]),
                "source_timestamp_sec": a["source_timestamp_sec"],
                "created_at": a["created_at"],
            }
        )

    assets_by_product: Dict[int, List[Dict[str, Any]]] = {}
    for a in assets:
        if a["product_id"] is not None:
            assets_by_product.setdefault(int(a["product_id"]), []).append(a)

    # 3. Export Products
    raw_products = [dict(r) for r in cur.execute("SELECT * FROM products ORDER BY id ASC").fetchall()]
    products: List[Dict[str, Any]] = []
    product_embedding_dims: Dict[str, Dict[str, int]] = {}
    for p in raw_products:
        pid = int(p["id"])
        vis_emb = _parse_json(p.get("visual_embedding_json"), [])
        col_hist = _parse_json(p.get("color_histogram_json"), [])
        product_embedding_dims[str(pid)] = {
            "visual_embedding_dim": len(vis_emb) if isinstance(vis_emb, list) else 0,
            "color_histogram_dim": len(col_hist) if isinstance(col_hist, list) else 0,
        }
        rep_img = asset_path_to_public.get(str(p["representative_image_path"] or ""), None)
        products.append(
            {
                "id": pid,
                "sku_code": p["sku_code"],
                "canonical_name": p["canonical_name"],
                "category": p["category"],
                "subcategory": p["subcategory"] or "unknown",
                "brand": p["brand"] or "unknown",
                "description": p["description"] or "",
                "primary_color": p["primary_color"] or "unknown",
                "secondary_color": p["secondary_color"] or "unknown",
                "size_or_weight": p["size_or_weight"] or "unknown",
                "variant": p["variant"] or "unknown",
                "barcode_value": p["barcode_value"] or "unknown",
                "is_verified_identity": bool(p["is_verified_identity"]),
                "detected_text_summary": p["detected_text_summary"] or "",
                "attributes_json": _sanitize_nested(_parse_json(p["attributes_json"], {})),
                "source_track_ids_json": _parse_json(p["source_track_ids_json"], []),
                "representative_observation_id": p["representative_observation_id"],
                "representative_image_path": rep_img,
                "identity_evidence_json": _sanitize_nested(_parse_json(p["identity_evidence_json"], {})),
                "quality_summary_json": _sanitize_nested(_parse_json(p["quality_summary_json"], {})),
                "review_status": p["review_status"],
                "review_reason": p["review_reason"],
                "overall_confidence": float(p["overall_confidence"] or 0.0),
                "identity_confidence": float(p["identity_confidence"] or 0.0),
                "ocr_confidence": float(p["ocr_confidence"] or 0.0),
                "segmentation_quality_score": float(p["segmentation_quality_score"] or 0.0),
                "primary_video_job_id": p["primary_video_job_id"],
                "observation_count": int(p["observation_count"] or 0),
                "is_archived": bool(p["is_archived"]),
                "approved_by": p["approved_by"],
                "approved_at": p["approved_at"],
                "approval_source": p["approval_source"] or "NONE",
                "ai_initial_attributes_json": _sanitize_nested(_parse_json(p["ai_initial_attributes_json"], {})),
                "version": int(p["version"] or 1),
                "created_at": p["created_at"],
                "updated_at": p["updated_at"],
                "assets": assets_by_product.get(pid, []),
                "correction_history": [],
            }
        )

    # 4. Export ProductObservations (without heavy raw embedding float lists)
    raw_obs = [dict(r) for r in cur.execute("SELECT * FROM product_observations ORDER BY id ASC").fetchall()]
    observations: List[Dict[str, Any]] = []
    for o in raw_obs:
        observations.append(
            {
                "id": int(o["id"]),
                "video_job_id": int(o["video_job_id"]),
                "product_id": o["product_id"],
                "track_id": o["track_id"],
                "frame_index": int(o["frame_index"]),
                "timestamp_sec": float(o["timestamp_sec"] or 0.0),
                "bbox_x1": float(o["bbox_x1"]),
                "bbox_y1": float(o["bbox_y1"]),
                "bbox_x2": float(o["bbox_x2"]),
                "bbox_y2": float(o["bbox_y2"]),
                "coco_class_id": o["coco_class_id"],
                "coco_class_name": o["coco_class_name"] or "unknown",
                "is_coco_product_candidate": bool(o["is_coco_product_candidate"]),
                "detection_confidence": float(o["detection_confidence"] or 0.0),
                "sharpness_score": float(o["sharpness_score"] or 0.0),
                "exposure_score": float(o["exposure_score"] or 0.0),
                "truncation_score": float(o["truncation_score"] or 1.0),
                "visible_area_ratio": float(o["visible_area_ratio"] or 0.0),
                "visibility_score": float(o["visibility_score"] or 1.0),
                "occlusion_score": float(o["occlusion_score"] or 0.0),
                "quality_score": float(o["quality_score"] or 0.0),
                "segmentation_iou_agreement": o["segmentation_iou_agreement"],
                "mask_coverage_ratio": o["mask_coverage_ratio"],
                "mask_is_valid": None if o["mask_is_valid"] is None else bool(o["mask_is_valid"]),
                "segmentation_model_used": o["segmentation_model_used"] or "unknown",
                "source_frame_path": asset_path_to_public.get(str(o["source_frame_path"] or ""), None),
                "original_crop_path": asset_path_to_public.get(str(o["original_crop_path"] or ""), None),
                "segmentation_mask_path": asset_path_to_public.get(str(o["segmentation_mask_path"] or ""), None),
                "rgba_asset_path": asset_path_to_public.get(str(o["rgba_asset_path"] or ""), None),
                "processing_status": o["processing_status"] or "PROCESSED",
                "review_reason": o["review_reason"],
                "ocr_raw_text": o["ocr_raw_text"],
                "ocr_confidence": float(o["ocr_confidence"] or 0.0),
                "is_representative_frame": bool(o["is_representative_frame"]),
                "needs_review": bool(o["needs_review"]),
                "created_at": o["created_at"],
            }
        )

    # 5. Export OCRResults
    raw_ocr = [dict(r) for r in cur.execute("SELECT * FROM ocr_results ORDER BY id ASC").fetchall()]
    ocr_results = [
        {
            "id": int(r["id"]),
            "observation_id": int(r["observation_id"]),
            "product_id": r["product_id"],
            "raw_text": r["raw_text"],
            "normalized_text": r["normalized_text"],
            "confidence": float(r["confidence"] or 0.0),
            "bbox_polygon_json": _parse_json(r["bbox_polygon_json"], []),
            "is_barcode": bool(r["is_barcode"]),
            "source_timestamp_sec": r["source_timestamp_sec"],
            "created_at": r["created_at"],
        }
        for r in raw_ocr
    ]

    # 6. Export ProductAttributes
    raw_attrs = [dict(r) for r in cur.execute("SELECT * FROM product_attributes ORDER BY id ASC").fetchall()]
    attributes = [
        {
            "id": int(r["id"]),
            "product_id": int(r["product_id"]),
            "source_observation_id": r["source_observation_id"],
            "attribute_name": r["attribute_name"],
            "attribute_value": r["attribute_value"],
            "is_known": bool(r["is_known"]),
            "is_verified_identity": bool(r["is_verified_identity"]),
            "confidence_score": float(r["confidence_score"] or 0.0),
            "extraction_method": r["extraction_method"],
            "evidence_text": r["evidence_text"],
            "source_timestamp_sec": r["source_timestamp_sec"],
            "has_conflict": bool(r["has_conflict"]),
            "conflict_details_json": _sanitize_nested(_parse_json(r["conflict_details_json"], None)),
            "created_at": r["created_at"],
        }
        for r in raw_attrs
    ]

    # 7. Export DuplicateCandidates
    raw_dups = [dict(r) for r in cur.execute("SELECT * FROM duplicate_candidates ORDER BY id ASC").fetchall()]
    duplicate_candidates = [
        {
            "id": int(r["id"]),
            "product_a_id": r["product_a_id"],
            "product_b_id": r["product_b_id"],
            "video_job_id": r["video_job_id"],
            "track_a_id": r["track_a_id"],
            "track_b_id": r["track_b_id"],
            "embedding_similarity": float(r["embedding_similarity"] or 0.0),
            "color_similarity": float(r["color_similarity"] or 0.0),
            "ocr_similarity": float(r["ocr_similarity"] or 0.0),
            "spatial_temporal_score": float(r["spatial_temporal_score"] or 0.0),
            "composite_similarity": float(r["composite_similarity"] or 0.0),
            "decision": r["decision"],
            "review_status": r["review_status"],
            "reason": r["reason"],
            "evidence_json": _sanitize_nested(_parse_json(r["evidence_json"], {})),
            "resolution_action": r["resolution_action"],
            "resolved_by": r["resolved_by"],
            "resolved_at": r["resolved_at"],
            "merged_into_product_id": r["merged_into_product_id"],
            "created_at": r["created_at"],
        }
        for r in raw_dups
    ]

    # 8. Export AgentExecutionLogs
    raw_logs = [dict(r) for r in cur.execute("SELECT * FROM agent_execution_logs ORDER BY id ASC").fetchall()]
    agent_logs = [
        {
            "id": int(r["id"]),
            "video_job_id": int(r["video_job_id"]),
            "product_id": r["product_id"],
            "step_index": int(r["step_index"]),
            "state_before": r["state_before"],
            "state_after": r["state_after"],
            "selected_action": r["selected_action"],
            "tool_name": r["tool_name"],
            "tool_input_json": _sanitize_nested(_parse_json(r["tool_input_json"], {})),
            "tool_output_json": _sanitize_nested(_parse_json(r["tool_output_json"], {})),
            "decision_reason": r["decision_reason"],
            "evidence_snapshot_json": _sanitize_nested(_parse_json(r["evidence_snapshot_json"], {})),
            "retry_number": int(r["retry_number"] or 0),
            "succeeded": bool(r["succeeded"]),
            "error_message": r["error_message"],
            "duration_ms": float(r["duration_ms"] or 0.0),
            "created_at": r["created_at"],
        }
        for r in raw_logs
    ]

    conn.close()

    dataset = {
        "metadata": {
            "version": "4.0.0-demo",
            "source": "VisionExtract V4 Five-Video Real GPU Evaluation (RTX 4050)",
            "jobs_count": len(jobs),
            "products_count": len(products),
            "observations_count": len(observations),
            "assets_count": len(assets),
            "copied_assets_count": copied_assets,
            "missing_assets_count": missing_assets,
            "ocr_results_count": len(ocr_results),
            "duplicate_candidates_count": len(duplicate_candidates),
            "agent_logs_count": len(agent_logs),
        },
        "asset_urls": asset_urls,
        "video_urls": video_urls,
        "product_embedding_dims": product_embedding_dims,
        "jobs": jobs,
        "products": products,
        "observations": observations,
        "assets": assets,
        "ocr_results": ocr_results,
        "attributes": attributes,
        "duplicate_candidates": duplicate_candidates,
        "agent_logs": agent_logs,
    }

    serialized = json.dumps(dataset, indent=2)
    # Privacy & filesystem sanitization guard
    for forbidden in ("BISWAJEET", "C:\\", "F:\\", "WhatsApp"):
        if forbidden.lower() in serialized.lower():
            raise RuntimeError(f"Sanitization check failed: found forbidden token '{forbidden}' in demoDataset.json")

    OUT_JSON.write_text(serialized, encoding="utf-8")
    print(
        f"Exported demo dataset successfully: {OUT_JSON} ({len(serialized) / 1024:.1f} KB) | "
        f"jobs={len(jobs)}, products={len(products)}, obs={len(observations)}, "
        f"assets={copied_assets}/{len(assets)}, ocr={len(ocr_results)}, dups={len(duplicate_candidates)}, logs={len(agent_logs)}"
    )


if __name__ == "__main__":
    main()
