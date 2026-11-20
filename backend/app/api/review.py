"""
Human Review, Attribute Correction, Duplicate Resolution & Audit Endpoints (`backend/app/api/review.py`).
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.api.security import require_review_auth
from backend.app.database import get_db
from backend.app.models.entities import (
    CorrectionHistory,
    DuplicateCandidate,
    OCRResultRecord,
    Product,
    ProductAsset,
    ProductAttributeRecord,
    ProductObservation,
    ReviewStatus,
)
from backend.app.schemas.catalog import (
    AttributeCorrectionRequest,
    CorrectionHistoryResponse,
    DuplicateCandidateResponse,
    DuplicateResolveRequest,
    HumanReviewDecisionRequest,
    PendingReviewQueueResponse,
    ProductResponse,
    ProductUpdate,
)

router = APIRouter(prefix="/api/v1", tags=["Human Review"])


def _load_full_product(db: Session, product_id: int) -> Product:
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(Product.id == product_id)
        .execution_options(populate_existing=True)
    )
    product = db.scalar(stmt)
    if product is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    return product


@router.get("/review/pending", response_model=PendingReviewQueueResponse)
def list_pending_reviews(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PendingReviewQueueResponse:
    prod_stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(
            Product.is_archived.is_(False),
            Product.review_status.in_(
                [ReviewStatus.NEEDS_REVIEW, ReviewStatus.PENDING_REVIEW]
            ),
        )
        .order_by(Product.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    products = list(db.scalars(prod_stmt).all())

    dup_stmt = (
        select(DuplicateCandidate)
        .where(
            DuplicateCandidate.decision == "AMBIGUOUS_NEEDS_REVIEW",
            DuplicateCandidate.resolution_action.is_(None),
        )
        .order_by(DuplicateCandidate.composite_similarity.desc())
        .offset(offset)
        .limit(limit)
    )
    dups = list(db.scalars(dup_stmt).all())

    return PendingReviewQueueResponse(
        pending_products_count=len(products),
        pending_duplicates_count=len(dups),
        products=[ProductResponse.model_validate(p) for p in products],
        duplicate_candidates=[DuplicateCandidateResponse.model_validate(d) for d in dups],
    )


@router.post("/review/products/{product_id}/approve", response_model=ProductResponse)
def approve_product(
    product_id: int,
    payload: HumanReviewDecisionRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> Product:
    product = _load_full_product(db, product_id)
    if payload.expected_version is not None and product.version != payload.expected_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Version conflict: expected {payload.expected_version}, current is {product.version}.",
        )

    prev_status = product.review_status.value
    prev_source = product.approval_source
    product.review_status = ReviewStatus.APPROVED
    product.approval_source = "HUMAN_REVIEWER"
    product.approved_by = payload.reviewer
    product.approved_at = datetime.now(timezone.utc)
    product.is_verified_identity = True
    product.version += 1

    db.add(
        CorrectionHistory(
            product_id=product.id,
            field_name="review_status",
            previous_value=f"{prev_status} (source={prev_source})",
            new_value="APPROVED (source=HUMAN_REVIEWER)",
            correction_reason=payload.reason,
            corrected_by=payload.reviewer,
            previous_review_status=prev_status,
            new_review_status=ReviewStatus.APPROVED.value,
        )
    )
    db.commit()
    return _load_full_product(db, product_id)


@router.post("/review/products/{product_id}/reject", response_model=ProductResponse)
def reject_product(
    product_id: int,
    payload: HumanReviewDecisionRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> Product:
    """Reject a product candidate while strictly preserving all source observations and assets."""
    product = _load_full_product(db, product_id)
    if payload.expected_version is not None and product.version != payload.expected_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Version conflict: expected {payload.expected_version}, current is {product.version}.",
        )

    prev_status = product.review_status.value
    product.review_status = ReviewStatus.REJECTED
    product.approval_source = "REJECTED"
    product.review_reason = payload.reason
    product.version += 1

    db.add(
        CorrectionHistory(
            product_id=product.id,
            field_name="review_status",
            previous_value=prev_status,
            new_value=ReviewStatus.REJECTED.value,
            correction_reason=payload.reason,
            corrected_by=payload.reviewer,
            previous_review_status=prev_status,
            new_review_status=ReviewStatus.REJECTED.value,
        )
    )
    db.commit()
    return _load_full_product(db, product_id)


@router.patch("/review/products/{product_id}/attributes", response_model=ProductResponse)
def correct_product_attributes(
    product_id: int,
    payload: AttributeCorrectionRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> Product:
    """
    Correct product attributes with optimistic locking and full preservation of
    original AI predictions (`ai_initial_attributes_json`) and `CorrectionHistory`.
    """
    product = _load_full_product(db, product_id)
    if payload.expected_version is not None and product.version != payload.expected_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Version conflict: expected {payload.expected_version}, current is {product.version}.",
        )

    # Snapshot initial AI predictions if not already stored
    if not product.ai_initial_attributes_json:
        product.ai_initial_attributes_json = {
            "canonical_name": product.canonical_name,
            "category": product.category,
            "subcategory": product.subcategory,
            "brand": product.brand,
            "primary_color": product.primary_color,
            "secondary_color": product.secondary_color,
            "size_or_weight": product.size_or_weight,
            "variant": product.variant,
            "barcode_value": product.barcode_value,
            "description": product.description,
        }

    editable_fields = [
        "canonical_name",
        "category",
        "subcategory",
        "brand",
        "description",
        "primary_color",
        "secondary_color",
        "size_or_weight",
        "variant",
        "barcode_value",
    ]
    attr_table_map = {
        "category": "detected_category",
        "brand": "brand_candidate",
        "canonical_name": "product_name_candidate",
        "primary_color": "dominant_color",
        "secondary_color": "secondary_color",
        "size_or_weight": "quantity_or_weight",
        "variant": "variant_candidate",
        "barcode_value": "barcode_or_qr",
    }

    updates = payload.model_dump(exclude_unset=True)
    changed_any = False
    status_str = product.review_status.value

    for field_name in editable_fields:
        if field_name in updates and updates[field_name] is not None:
            old_val = getattr(product, field_name)
            new_val = updates[field_name]
            if str(old_val) != str(new_val):
                setattr(product, field_name, new_val)
                changed_any = True
                db.add(
                    CorrectionHistory(
                        product_id=product.id,
                        field_name=field_name,
                        previous_value=str(old_val) if old_val is not None else None,
                        new_value=str(new_val),
                        correction_reason=payload.correction_reason,
                        corrected_by=payload.corrected_by,
                        previous_review_status=status_str,
                        new_review_status=status_str,
                    )
                )
                mapped_attr = attr_table_map.get(field_name)
                if mapped_attr:
                    attr_row = db.scalar(
                        select(ProductAttributeRecord).where(
                            ProductAttributeRecord.product_id == product.id,
                            ProductAttributeRecord.attribute_name == mapped_attr,
                        )
                    )
                    if attr_row is not None:
                        attr_row.attribute_value = str(new_val)
                        attr_row.is_known = str(new_val).lower() != "unknown"
                        attr_row.has_conflict = False
                        attr_row.extraction_method = "human_correction"

    if changed_any:
        product.version += 1
        db.commit()
    return _load_full_product(db, product_id)


@router.patch("/products/{product_id}", response_model=ProductResponse)
def update_product_with_history(
    product_id: int,
    payload: ProductUpdate,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> Product:
    """Backward-compatible Phase 1-3 product update endpoint with full audit logging."""
    product = _load_full_product(db, product_id)

    if not product.ai_initial_attributes_json:
        product.ai_initial_attributes_json = {
            "canonical_name": product.canonical_name,
            "category": product.category,
            "brand": product.brand,
            "primary_color": product.primary_color,
            "secondary_color": product.secondary_color,
            "size_or_weight": product.size_or_weight,
            "barcode_value": product.barcode_value,
            "description": product.description,
        }

    editable_fields = [
        "canonical_name",
        "category",
        "subcategory",
        "brand",
        "description",
        "primary_color",
        "secondary_color",
        "size_or_weight",
        "barcode_value",
        "review_reason",
    ]
    prev_status_str = product.review_status.value
    new_status_str = payload.review_status.value if payload.review_status else prev_status_str

    update_data = payload.model_dump(exclude_unset=True)
    for field_name in editable_fields:
        if field_name in update_data and update_data[field_name] is not None:
            old_val = getattr(product, field_name)
            new_val = update_data[field_name]
            if str(old_val) != str(new_val):
                setattr(product, field_name, new_val)
                db.add(
                    CorrectionHistory(
                        product_id=product.id,
                        field_name=field_name,
                        previous_value=str(old_val) if old_val is not None else None,
                        new_value=str(new_val),
                        correction_reason=payload.correction_reason,
                        corrected_by=payload.corrected_by,
                        previous_review_status=prev_status_str,
                        new_review_status=new_status_str,
                    )
                )

    if payload.review_status is not None and payload.review_status != product.review_status:
        product.review_status = payload.review_status
        if payload.review_status == ReviewStatus.APPROVED:
            product.approved_by = payload.corrected_by
            product.approved_at = datetime.now(timezone.utc)
            product.approval_source = "HUMAN_REVIEWER"
        elif payload.review_status == ReviewStatus.REJECTED:
            product.approval_source = "REJECTED"
        db.add(
            CorrectionHistory(
                product_id=product.id,
                field_name="review_status",
                previous_value=prev_status_str,
                new_value=new_status_str,
                correction_reason=payload.correction_reason,
                corrected_by=payload.corrected_by,
                previous_review_status=prev_status_str,
                new_review_status=new_status_str,
            )
        )

    product.version += 1
    db.commit()
    return _load_full_product(db, product_id)


@router.post(
    "/review/duplicates/{candidate_id}/resolve",
    response_model=DuplicateCandidateResponse,
)
def resolve_duplicate_candidate(
    candidate_id: int,
    payload: DuplicateResolveRequest,
    db: Session = Depends(get_db),
    _auth: None = Depends(require_review_auth),
) -> DuplicateCandidate:
    """
    Resolve an ambiguous DuplicateCandidate (`MERGE` or `KEEP_SEPARATE`).
    On `MERGE`, re-links observations, assets, and OCR records from secondary product
    to primary product, archives secondary product (preserving provenance), and writes audit history.
    """
    dup = db.get(DuplicateCandidate, candidate_id)
    if dup is None:
        raise HTTPException(status_code=404, detail=f"DuplicateCandidate {candidate_id} not found")
    if dup.resolution_action is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"DuplicateCandidate {candidate_id} was already resolved ({dup.resolution_action}).",
        )

    now = datetime.now(timezone.utc)

    if payload.action == "KEEP_SEPARATE":
        dup.resolution_action = "KEEP_SEPARATE"
        dup.resolved_by = payload.resolved_by
        dup.resolved_at = now
        dup.review_status = ReviewStatus.REJECTED
        dup.reason = f"{dup.reason or ''} | Resolved KEEP_SEPARATE: {payload.reason}".strip(" |")
        db.commit()
        db.refresh(dup)
        return dup

    # MERGE action
    if dup.product_a_id is None or dup.product_b_id is None:
        raise HTTPException(
            status_code=400, detail="Cannot merge candidate without two product IDs."
        )

    primary_id = payload.primary_product_id or dup.product_a_id
    if primary_id not in (dup.product_a_id, dup.product_b_id):
        raise HTTPException(
            status_code=400,
            detail=f"primary_product_id {primary_id} must be either {dup.product_a_id} or {dup.product_b_id}.",
        )
    secondary_id = dup.product_b_id if primary_id == dup.product_a_id else dup.product_a_id

    primary_prod = db.get(Product, primary_id)
    secondary_prod = db.get(Product, secondary_id)
    if primary_prod is None or secondary_prod is None:
        raise HTTPException(status_code=404, detail="Referenced product no longer exists.")

    # Move observations, assets, and OCR records while preserving provenance
    sec_obs = list(
        db.scalars(
            select(ProductObservation).where(ProductObservation.product_id == secondary_id)
        ).all()
    )
    for o in sec_obs:
        o.product_id = primary_id

    sec_assets = list(
        db.scalars(select(ProductAsset).where(ProductAsset.product_id == secondary_id)).all()
    )
    for a in sec_assets:
        a.product_id = primary_id
        a.is_primary = False

    sec_ocrs = list(
        db.scalars(select(OCRResultRecord).where(OCRResultRecord.product_id == secondary_id)).all()
    )
    for ocr_r in sec_ocrs:
        ocr_r.product_id = primary_id

    merged_tracks = sorted(
        set(primary_prod.source_track_ids_json or [])
        | set(secondary_prod.source_track_ids_json or [])
    )
    primary_prod.source_track_ids_json = merged_tracks
    primary_prod.observation_count = (primary_prod.observation_count or 0) + len(sec_obs)
    primary_prod.version += 1

    # Archive secondary product rather than deleting provenance
    secondary_prod.is_archived = True
    secondary_prod.review_status = ReviewStatus.APPROVED
    secondary_prod.review_reason = f"Merged into Product {primary_id} by {payload.resolved_by}"
    secondary_prod.version += 1

    db.add(
        CorrectionHistory(
            product_id=primary_id,
            field_name="duplicate_merge",
            previous_value=f"product={primary_id}",
            new_value=f"merged_with_product={secondary_id} (tracks={merged_tracks})",
            correction_reason=payload.reason,
            corrected_by=payload.resolved_by,
            previous_review_status=primary_prod.review_status.value,
            new_review_status=primary_prod.review_status.value,
        )
    )

    dup.resolution_action = "MERGED"
    dup.resolved_by = payload.resolved_by
    dup.resolved_at = now
    dup.merged_into_product_id = primary_id
    dup.review_status = ReviewStatus.APPROVED
    db.commit()
    db.refresh(dup)
    return dup


@router.get(
    "/products/{product_id}/history",
    response_model=List[CorrectionHistoryResponse],
)
def get_product_correction_history(
    product_id: int, db: Session = Depends(get_db)
) -> List[CorrectionHistory]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(CorrectionHistory)
        .where(CorrectionHistory.product_id == product_id)
        .order_by(CorrectionHistory.created_at.desc())
    )
    return list(db.scalars(stmt).all())


@router.get(
    "/duplicates",
    response_model=List[DuplicateCandidateResponse],
)
def list_duplicate_candidates(
    decision: Optional[str] = None,
    video_job_id: Optional[int] = None,
    unresolved_only: bool = False,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[DuplicateCandidate]:
    stmt = (
        select(DuplicateCandidate)
        .order_by(DuplicateCandidate.composite_similarity.desc())
        .offset(offset)
        .limit(limit)
    )
    if decision is not None:
        stmt = stmt.where(DuplicateCandidate.decision == decision)
    if video_job_id is not None:
        stmt = stmt.where(DuplicateCandidate.video_job_id == video_job_id)
    if unresolved_only:
        stmt = stmt.where(DuplicateCandidate.resolution_action.is_(None))
    return list(db.scalars(stmt).all())


class BulkApproveItem(BaseModel):
    product_id: int
    expected_version: Optional[int] = None


class BulkApproveRequest(BaseModel):
    items: List[BulkApproveItem] = Field(..., min_length=1, max_length=50)
    reviewer: str = Field(default="human_reviewer", min_length=1, max_length=128)
    reason: str = Field(default="Bulk catalog approval", min_length=1, max_length=1000)


@router.post("/review/products/bulk-approve")
def bulk_approve_products(
    payload: BulkApproveRequest,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_review_auth),
) -> Dict[str, Any]:
    """
    Safely approve multiple product records respecting per-item `expected_version`.
    Conflicts and missing records are reported explicitly without silently overwriting edits.
    """
    approved_ids: List[int] = []
    conflicts: List[Dict[str, Any]] = []
    missing_ids: List[int] = []
    now = datetime.now(timezone.utc)

    for item in payload.items:
        prod = db.get(Product, item.product_id)
        if prod is None or prod.is_archived:
            missing_ids.append(item.product_id)
            continue
        if item.expected_version is not None and prod.version != item.expected_version:
            conflicts.append(
                {
                    "product_id": item.product_id,
                    "expected_version": item.expected_version,
                    "current_version": prod.version,
                }
            )
            continue

        prev_status = prod.review_status.value
        prev_source = prod.approval_source
        prod.review_status = ReviewStatus.APPROVED
        prod.approval_source = "HUMAN_REVIEWER"
        prod.approved_by = payload.reviewer
        prod.approved_at = now
        prod.is_verified_identity = True
        prod.version += 1
        db.add(
            CorrectionHistory(
                product_id=prod.id,
                field_name="review_status",
                previous_value=f"{prev_status} (source={prev_source})",
                new_value="APPROVED (source=HUMAN_REVIEWER)",
                correction_reason=payload.reason,
                corrected_by=payload.reviewer,
                previous_review_status=prev_status,
                new_review_status=ReviewStatus.APPROVED.value,
            )
        )
        approved_ids.append(prod.id)

    if approved_ids:
        db.commit()

    return {
        "approved_count": len(approved_ids),
        "approved_ids": approved_ids,
        "conflicts": conflicts,
        "missing_ids": missing_ids,
    }
