"""
Catalog JSON, CSV & ZIP Asset Export Endpoints (`backend/app/api/exports.py`).
"""

import csv
import io
import json
from typing import Any, Dict, List, Optional
import zipfile

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.api.security import require_asset_or_export_auth, resolve_safe_asset_path
from backend.app.database import get_db
from backend.app.models.entities import AssetType, Product, ReviewStatus

router = APIRouter(prefix="/api/v1/exports", tags=["Catalog Exports"])


def _query_export_products(
    db: Session,
    review_status: Optional[ReviewStatus] = None,
    video_job_id: Optional[int] = None,
) -> List[Product]:
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(Product.is_archived.is_(False))
        .order_by(Product.id.asc())
    )
    if review_status is not None:
        stmt = stmt.where(Product.review_status == review_status)
    if video_job_id is not None:
        stmt = stmt.where(Product.primary_video_job_id == video_job_id)
    return list(db.scalars(stmt).all())


def _serialize_product_export(p: Product) -> Dict[str, Any]:
    primary_rgba = next(
        (a for a in p.assets if a.asset_type == AssetType.RGBA_CUTOUT and a.is_primary),
        next((a for a in p.assets if a.asset_type == AssetType.RGBA_CUTOUT), None),
    )
    return {
        "id": p.id,
        "sku_code": p.sku_code,
        "canonical_name": p.canonical_name,
        "category": p.category,
        "subcategory": p.subcategory,
        "brand": p.brand,
        "variant": p.variant,
        "primary_color": p.primary_color,
        "secondary_color": p.secondary_color,
        "size_or_weight": p.size_or_weight,
        "barcode_value": p.barcode_value,
        "description": p.description,
        "detected_text_summary": p.detected_text_summary,
        "is_verified_identity": p.is_verified_identity,
        "review_status": p.review_status.value,
        "approval_source": p.approval_source,
        "approved_by": p.approved_by,
        "review_reason": p.review_reason,
        "primary_video_job_id": p.primary_video_job_id,
        "source_track_ids": p.source_track_ids_json,
        "observation_count": p.observation_count,
        "overall_confidence": p.overall_confidence,
        "identity_confidence": p.identity_confidence,
        "ocr_confidence": p.ocr_confidence,
        "segmentation_quality_score": p.segmentation_quality_score,
        "representative_image_path": p.representative_image_path,
        "primary_rgba_asset_id": primary_rgba.id if primary_rgba else None,
        "ai_initial_predictions": p.ai_initial_attributes_json,
        "identity_evidence": p.identity_evidence_json,
        "attributes": p.attributes_json,
        "assets": [
            {
                "id": a.id,
                "asset_type": a.asset_type.value,
                "file_path": a.file_path,
                "width": a.width,
                "height": a.height,
                "channels": a.channels,
                "has_alpha_channel": a.has_alpha_channel,
                "source_timestamp_sec": a.source_timestamp_sec,
            }
            for a in p.assets
        ],
    }


@router.get("/catalog.json")
def export_catalog_json(
    review_status: Optional[ReviewStatus] = None,
    video_job_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_asset_or_export_auth),
) -> Response:
    products = _query_export_products(db, review_status=review_status, video_job_id=video_job_id)
    payload = {
        "schema_version": "visionextract_catalog_v2",
        "total_products": len(products),
        "products": [_serialize_product_export(p) for p in products],
    }
    body = json.dumps(payload, indent=2, default=str)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="visionextract_catalog.json"'},
    )


@router.get("/catalog.csv")
def export_catalog_csv(
    review_status: Optional[ReviewStatus] = None,
    video_job_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_asset_or_export_auth),
) -> StreamingResponse:
    products = _query_export_products(db, review_status=review_status, video_job_id=video_job_id)
    buf = io.StringIO()
    fieldnames = [
        "id",
        "canonical_name",
        "category",
        "brand",
        "variant",
        "primary_color",
        "secondary_color",
        "size_or_weight",
        "barcode_value",
        "description",
        "is_verified_identity",
        "review_status",
        "approval_source",
        "approved_by",
        "primary_video_job_id",
        "source_track_ids",
        "observation_count",
        "overall_confidence",
        "identity_confidence",
        "ocr_confidence",
        "segmentation_quality_score",
        "raw_detector_class",
        "raw_detector_confidence",
        "detector_source",
        "product_identity_status",
        "visual_recognition_category",
        "representative_image_path",
        "review_reason",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for p in products:
        ev = p.identity_evidence_json or {}
        vis_rec = ev.get("visual_recognition") if isinstance(ev.get("visual_recognition"), dict) else {}
        writer.writerow(
            {
                "id": p.id,
                "canonical_name": p.canonical_name,
                "category": p.category,
                "brand": p.brand,
                "variant": p.variant,
                "primary_color": p.primary_color,
                "secondary_color": p.secondary_color,
                "size_or_weight": p.size_or_weight,
                "barcode_value": p.barcode_value,
                "description": p.description,
                "is_verified_identity": p.is_verified_identity,
                "review_status": p.review_status.value,
                "approval_source": p.approval_source,
                "approved_by": p.approved_by or "",
                "primary_video_job_id": p.primary_video_job_id or "",
                "source_track_ids": json.dumps(p.source_track_ids_json),
                "observation_count": p.observation_count,
                "overall_confidence": p.overall_confidence,
                "identity_confidence": p.identity_confidence,
                "ocr_confidence": p.ocr_confidence,
                "segmentation_quality_score": p.segmentation_quality_score,
                "raw_detector_class": ev.get("raw_detector_class") or "",
                "raw_detector_confidence": ev.get("raw_detector_confidence") if ev.get("raw_detector_confidence") is not None else "",
                "detector_source": ev.get("detector_source") or "",
                "product_identity_status": ev.get("product_identity_status") or "",
                "visual_recognition_category": vis_rec.get("accepted_category") or "",
                "representative_image_path": p.representative_image_path or "",
                "review_reason": p.review_reason or "",
            }
        )

    csv_bytes = buf.getvalue().encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="visionextract_catalog.csv"'},
    )


@router.get("/assets.zip")
def export_catalog_assets_zip(
    review_status: Optional[ReviewStatus] = None,
    video_job_id: Optional[int] = None,
    include_crops: bool = Query(default=True),
    db: Session = Depends(get_db),
    _auth: str = Depends(require_asset_or_export_auth),
) -> StreamingResponse:
    products = _query_export_products(db, review_status=review_status, video_job_id=video_job_id)

    zip_buf = io.BytesIO()
    included_types = {AssetType.RGBA_CUTOUT}
    if include_crops:
        included_types.add(AssetType.ORIGINAL_CROP)

    manifest_entries = []
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in products:
            entry = _serialize_product_export(p)
            exported_files = []
            for asset in p.assets:
                if asset.asset_type not in included_types:
                    continue
                try:
                    safe_path = resolve_safe_asset_path(asset.file_path)
                except HTTPException:
                    continue
                arc_name = f"products/product_{p.id}/{asset.asset_type.value.lower()}_{safe_path.name}"
                zf.write(safe_path, arcname=arc_name)
                exported_files.append(arc_name)
            entry["zip_asset_paths"] = exported_files
            manifest_entries.append(entry)

        zf.writestr(
            "catalog_manifest.json",
            json.dumps(
                {"total_products": len(manifest_entries), "products": manifest_entries},
                indent=2,
                default=str,
            ),
        )

    zip_buf.seek(0)
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="visionextract_assets.zip"'},
    )
