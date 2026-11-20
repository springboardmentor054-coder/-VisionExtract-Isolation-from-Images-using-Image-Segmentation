"""
Catalog Product, Observation, Asset, Attribute, OCR & Identity Endpoints (`backend/app/api/products.py`).
"""

from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.api.security import (
    require_api_auth,
    require_asset_or_export_auth,
    resolve_safe_asset_path,
)
from backend.app.database import get_db
from backend.app.models.entities import (
    DuplicateCandidate,
    OCRResultRecord,
    Product,
    ProductAsset,
    ProductAttributeRecord,
    ProductObservation,
    ReviewStatus,
)
from backend.app.schemas.catalog import (
    OCRResultResponse,
    PaginatedProductsResponse,
    ProductAssetCreate,
    ProductAssetResponse,
    ProductAttributeResponse,
    ProductCreate,
    ProductObservationCreate,
    ProductObservationResponse,
    ProductResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Catalog Products"])


@router.post(
    "/products",
    response_model=ProductResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_product(
    payload: ProductCreate,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_api_auth),
) -> Product:
    product = Product(**payload.model_dump())
    db.add(product)
    db.commit()
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(Product.id == product.id)
    )
    return db.scalar(stmt)


@router.get("/products", response_model=List[ProductResponse])
def list_products(
    review_status: Optional[ReviewStatus] = None,
    category: Optional[str] = None,
    brand: Optional[str] = None,
    video_job_id: Optional[int] = None,
    search: Optional[str] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    db: Session = Depends(get_db),
) -> List[Product]:
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(Product.is_archived.is_(False))
        .order_by(Product.created_at.desc(), Product.id.desc())
        .offset(offset)
        .limit(limit)
    )
    if review_status is not None:
        stmt = stmt.where(Product.review_status == review_status)
    if category is not None:
        stmt = stmt.where(Product.category == category)
    if brand is not None:
        stmt = stmt.where(Product.brand == brand)
    if video_job_id is not None:
        stmt = stmt.where(Product.primary_video_job_id == video_job_id)
    if search:
        pattern = f"%{search}%"
        stmt = stmt.where(
            Product.canonical_name.ilike(pattern)
            | Product.brand.ilike(pattern)
            | Product.category.ilike(pattern)
            | Product.description.ilike(pattern)
        )
    return list(db.scalars(stmt).all())


@router.get("/products/paged", response_model=PaginatedProductsResponse)
def list_products_paginated(
    review_status: Optional[ReviewStatus] = None,
    category: Optional[str] = None,
    brand: Optional[str] = None,
    video_job_id: Optional[int] = None,
    search: Optional[str] = None,
    sort_by: Literal["created_at", "overall_confidence", "observation_count", "canonical_name"] = "created_at",
    sort_dir: Literal["asc", "desc"] = "desc",
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PaginatedProductsResponse:
    filters = [Product.is_archived.is_(False)]
    if review_status is not None:
        filters.append(Product.review_status == review_status)
    if category is not None:
        filters.append(Product.category == category)
    if brand is not None:
        filters.append(Product.brand == brand)
    if video_job_id is not None:
        filters.append(Product.primary_video_job_id == video_job_id)
    if search:
        pattern = f"%{search}%"
        filters.append(
            Product.canonical_name.ilike(pattern)
            | Product.brand.ilike(pattern)
            | Product.category.ilike(pattern)
            | Product.description.ilike(pattern)
        )

    sort_col_map = {
        "created_at": Product.created_at,
        "overall_confidence": Product.overall_confidence,
        "observation_count": Product.observation_count,
        "canonical_name": Product.canonical_name,
    }
    sort_col = sort_col_map.get(sort_by, Product.created_at)
    primary_order = sort_col.asc() if sort_dir == "asc" else sort_col.desc()

    total = db.scalar(select(func.count(Product.id)).where(*filters)) or 0
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(*filters)
        .order_by(primary_order, Product.id.desc())
        .offset(offset)
        .limit(limit)
    )
    items = list(db.scalars(stmt).all())
    return PaginatedProductsResponse(
        total=int(total),
        limit=limit,
        offset=offset,
        items=[ProductResponse.model_validate(i) for i in items],
    )


@router.get("/products/{product_id}", response_model=ProductResponse)
def get_product(product_id: int, db: Session = Depends(get_db)) -> Product:
    stmt = (
        select(Product)
        .options(selectinload(Product.assets), selectinload(Product.correction_history))
        .where(Product.id == product_id)
        .execution_options(populate_existing=True)
    )
    product = db.scalar(stmt)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    return product


@router.get(
    "/products/{product_id}/observations",
    response_model=List[ProductObservationResponse],
)
def get_product_observations(
    product_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[ProductObservation]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(ProductObservation)
        .where(ProductObservation.product_id == product_id)
        .order_by(ProductObservation.frame_index.asc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


@router.get(
    "/products/{product_id}/assets",
    response_model=List[ProductAssetResponse],
)
def get_product_assets(
    product_id: int, db: Session = Depends(get_db)
) -> List[ProductAsset]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(ProductAsset)
        .where(ProductAsset.product_id == product_id)
        .order_by(ProductAsset.is_primary.desc(), ProductAsset.id.asc())
    )
    return list(db.scalars(stmt).all())


@router.get(
    "/products/{product_id}/attributes",
    response_model=List[ProductAttributeResponse],
)
def get_product_attributes(
    product_id: int, db: Session = Depends(get_db)
) -> List[ProductAttributeRecord]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(ProductAttributeRecord)
        .where(ProductAttributeRecord.product_id == product_id)
        .order_by(ProductAttributeRecord.attribute_name.asc())
    )
    return list(db.scalars(stmt).all())


@router.get(
    "/products/{product_id}/ocr",
    response_model=List[OCRResultResponse],
)
def get_product_ocr_records(
    product_id: int, db: Session = Depends(get_db)
) -> List[OCRResultRecord]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(OCRResultRecord)
        .where(OCRResultRecord.product_id == product_id)
        .order_by(OCRResultRecord.confidence.desc())
    )
    return list(db.scalars(stmt).all())


@router.get("/products/{product_id}/identity")
def get_product_identity_evidence(
    product_id: int, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    product = db.get(Product, product_id)
    if product is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    dups = list(
        db.scalars(
            select(DuplicateCandidate).where(
                (DuplicateCandidate.product_a_id == product_id)
                | (DuplicateCandidate.product_b_id == product_id)
            )
        ).all()
    )

    return {
        "product_id": product.id,
        "canonical_name": product.canonical_name,
        "is_verified_identity": product.is_verified_identity,
        "identity_confidence": product.identity_confidence,
        "source_track_ids": product.source_track_ids_json,
        "representative_observation_id": product.representative_observation_id,
        "visual_embedding_dim": len(product.visual_embedding_json or []),
        "color_histogram_dim": len(product.color_histogram_json or []),
        "identity_evidence": product.identity_evidence_json,
        "quality_summary": product.quality_summary_json,
        "duplicate_candidates": [
            {
                "id": d.id,
                "product_a_id": d.product_a_id,
                "product_b_id": d.product_b_id,
                "composite_similarity": d.composite_similarity,
                "decision": d.decision,
                "resolution_action": d.resolution_action,
                "reason": d.reason,
                "evidence": d.evidence_json,
            }
            for d in dups
        ],
    }


@router.get("/assets/{asset_id}/file")
def download_product_asset_file(
    asset_id: int,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_asset_or_export_auth),
) -> FileResponse:
    asset = db.get(ProductAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"ProductAsset {asset_id} not found")
    safe_path = resolve_safe_asset_path(asset.file_path)
    media_type = "image/png" if safe_path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(
        path=str(safe_path),
        media_type=media_type,
        filename=safe_path.name,
    )


@router.post(
    "/observations",
    response_model=ProductObservationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_observation(
    payload: ProductObservationCreate,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_api_auth),
) -> ProductObservation:
    obs = ProductObservation(**payload.model_dump())
    db.add(obs)
    if obs.product_id is not None:
        product = db.get(Product, obs.product_id)
        if product is not None:
            product.observation_count = (product.observation_count or 0) + 1
    db.commit()
    db.refresh(obs)
    return obs


@router.post(
    "/assets",
    response_model=ProductAssetResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_asset(
    payload: ProductAssetCreate,
    db: Session = Depends(get_db),
    _auth: str = Depends(require_api_auth),
) -> ProductAsset:
    asset = ProductAsset(**payload.model_dump())
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return asset
