"""
Configurable Catalog Eligibility Policy (`catalog_eligibility.py`).

Separates detected COCO objects into:
- `CATALOG_CANDIDATE`: Eligible to enter product catalog creation/review in the selected mode.
- `CONTEXT_OBJECT`: Preserved in `ProductObservation` for video overlay & auditability,
  without polluting the catalog unless explicitly promoted by a reviewer.
"""

from dataclasses import dataclass
import enum
from typing import Dict, Optional, Set, Union

from backend.app.services.yolo_service import NON_PRODUCT_COCO_CLASSES


class CatalogMode(str, enum.Enum):
    PACKAGED_PRODUCTS = "packaged_products"
    GENERAL_OBJECTS = "general_objects"
    FURNITURE_AND_ELECTRONICS = "furniture_and_electronics"


# Room furniture, fixed appliances, plants, and large electronics treated as scene context
# in `packaged_products` mode (can still be promoted manually by a human reviewer).
PACKAGED_EXCLUDED_CONTEXT_CLASSES: Set[str] = {
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
}

FURNITURE_AND_ELECTRONICS_CLASSES: Set[str] = {
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "clock",
    "vase",
}

CATALOG_MODE_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    CatalogMode.PACKAGED_PRODUCTS.value: {
        "label": "Packaged Products",
        "description": (
            "Targets bottles, boxes, accessories, and tabletop retail SKUs; treats room "
            "furniture (beds, tables, chairs), large displays (laptops/TVs), and people as context."
        ),
    },
    CatalogMode.GENERAL_OBJECTS.value: {
        "label": "General Objects",
        "description": (
            "Includes all non-living, non-street COCO object classes except people, animals, "
            "vehicles, and outdoor infrastructure."
        ),
    },
    CatalogMode.FURNITURE_AND_ELECTRONICS.value: {
        "label": "Furniture & Electronics",
        "description": (
            "Targets furniture, appliances, laptops, TVs, and peripherals while holding small "
            "consumables and background entities as context."
        ),
    },
}


@dataclass(frozen=True)
class EligibilityClassification:
    coco_class_name: str
    catalog_mode: CatalogMode
    is_catalog_candidate: bool
    role: str  # "CATALOG_CANDIDATE" | "CONTEXT_OBJECT"
    reason: str


class MerchandiseClassificationRole(str, enum.Enum):
    PRODUCT = "PRODUCT"
    CONTEXT_OBJECT = "CONTEXT_OBJECT"
    UNCERTAIN = "UNCERTAIN"


# Borderline peripheral/desk or proxy classes that may be background fixtures when unbranded
# or legitimate catalog products when packaged/labeled; classified as UNCERTAIN (never auto-removed)
# when unbranded under `packaged_products` mode.
BORDERLINE_MERCHANDISE_CLASSES: Set[str] = {
    "keyboard",
    "mouse",
    "remote",
    "cell phone",
    "unidentified_product",
}


@dataclass(frozen=True)
class MerchandiseEvidenceClassification:
    role: str  # "PRODUCT" | "CONTEXT_OBJECT" | "UNCERTAIN"
    is_retained_in_catalog: bool
    needs_human_review: bool
    confidence: float
    reason: str


def classify_merchandise_evidence(
    class_name: str,
    catalog_mode: Union[str, CatalogMode] = CatalogMode.PACKAGED_PRODUCTS,
    has_verified_identity: bool = False,
    has_brand_or_barcode_or_quantity: bool = False,
    observation_count: int = 1,
    max_detection_confidence: float = 0.80,
) -> MerchandiseEvidenceClassification:
    """
    Conservative evidence-based 3-way merchandise classification:
    - `PRODUCT`: Eligible consumer/packaged merchandise (including unbranded primary merchandise
      such as bottles, cups, wine glasses, backpacks, electric kettles) or borderline classes backed
      by packaging/OCR/barcode evidence.
    - `UNCERTAIN`: Borderline peripheral/proxy classes (`keyboard`, `mouse`, `remote`, `cell phone`,
      `unidentified_product`) without packaging/OCR/barcode evidence, or weak single-frame detections.
      Retained in the catalog (`is_retained_in_catalog=True`) to preserve product recall and routed
      to human review.
    - `CONTEXT_OBJECT`: Background room furniture, fixed appliances, people, vehicles, and street fixtures.
      Kept traceable in observation/review records (`is_retained_in_catalog=False`).
    """
    mode = normalize_catalog_mode(catalog_mode)
    cls_norm = (class_name or "unknown").strip().lower()
    base_elig = classify_coco_eligibility(cls_norm, mode)

    if not base_elig.is_catalog_candidate:
        return MerchandiseEvidenceClassification(
            role=MerchandiseClassificationRole.CONTEXT_OBJECT.value,
            is_retained_in_catalog=False,
            needs_human_review=False,
            confidence=round(float(max(0.75, max_detection_confidence)), 4),
            reason=base_elig.reason,
        )

    if cls_norm == "unidentified_product":
        if has_verified_identity or has_brand_or_barcode_or_quantity:
            return MerchandiseEvidenceClassification(
                role=MerchandiseClassificationRole.PRODUCT.value,
                is_retained_in_catalog=True,
                needs_human_review=True,
                confidence=round(float(max(0.65, max_detection_confidence)), 4),
                reason="Ambiguous detector class backed by observable packaging text or barcode evidence.",
            )
        return MerchandiseEvidenceClassification(
            role=MerchandiseClassificationRole.UNCERTAIN.value,
            is_retained_in_catalog=True,
            needs_human_review=True,
            confidence=round(float(min(0.60, max_detection_confidence)), 4),
            reason=(
                "Uncertain product classification ('unidentified_product' without brand/barcode); "
                "retained in catalog for human review to preserve recall."
            ),
        )

    if mode == CatalogMode.PACKAGED_PRODUCTS and cls_norm in BORDERLINE_MERCHANDISE_CLASSES:
        if has_verified_identity or has_brand_or_barcode_or_quantity:
            return MerchandiseEvidenceClassification(
                role=MerchandiseClassificationRole.PRODUCT.value,
                is_retained_in_catalog=True,
                needs_human_review=not has_verified_identity,
                confidence=round(float(max(0.75, max_detection_confidence)), 4),
                reason=(
                    f"Class '{cls_norm}' confirmed as merchandise by packaging text/barcode evidence."
                ),
            )
        return MerchandiseEvidenceClassification(
            role=MerchandiseClassificationRole.UNCERTAIN.value,
            is_retained_in_catalog=True,
            needs_human_review=True,
            confidence=round(float(min(0.65, max_detection_confidence * 0.80)), 4),
            reason=(
                f"Unbranded '{cls_norm}' may be a desk/scene context object or unboxed accessory; "
                "classified as UNCERTAIN and retained for human review."
            ),
        )

    # Legitimate primary merchandise classes (bottles, cups, wine glasses, backpacks, vases, etc.)
    # remain PRODUCT even when unbranded so unbranded merchandise is never treated as non-merchandise.
    return MerchandiseEvidenceClassification(
        role=MerchandiseClassificationRole.PRODUCT.value,
        is_retained_in_catalog=True,
        needs_human_review=not has_verified_identity,
        confidence=round(float(max(0.70, max_detection_confidence)), 4),
        reason=(
            f"Eligible merchandise class '{cls_norm}' under '{mode.value}' mode "
            f"({'verified SKU identity' if has_verified_identity else 'unbranded merchandise candidate'})."
        ),
    )


def normalize_catalog_mode(raw_mode: Optional[Union[str, CatalogMode]] = None) -> CatalogMode:
    if isinstance(raw_mode, CatalogMode):
        return raw_mode
    val = str(raw_mode or "").strip().lower()
    for mode in CatalogMode:
        if val == mode.value:
            return mode
    return CatalogMode.PACKAGED_PRODUCTS


def classify_coco_eligibility(
    class_name: str,
    catalog_mode: Union[str, CatalogMode] = CatalogMode.PACKAGED_PRODUCTS,
) -> EligibilityClassification:
    """
    Classify a detected COCO class name under a configurable cataloging mode.
    Always preserves the class name so excluded objects stay auditable as context.
    """
    mode = normalize_catalog_mode(catalog_mode)
    cls_norm = (class_name or "unknown").strip().lower()

    if cls_norm in NON_PRODUCT_COCO_CLASSES:
        return EligibilityClassification(
            coco_class_name=cls_norm,
            catalog_mode=mode,
            is_catalog_candidate=False,
            role="CONTEXT_OBJECT",
            reason=f"Class '{cls_norm}' is a living/vehicle/street context class.",
        )

    if mode == CatalogMode.PACKAGED_PRODUCTS:
        if cls_norm in PACKAGED_EXCLUDED_CONTEXT_CLASSES:
            return EligibilityClassification(
                coco_class_name=cls_norm,
                catalog_mode=mode,
                is_catalog_candidate=False,
                role="CONTEXT_OBJECT",
                reason=(
                    f"Class '{cls_norm}' excluded as background/room context under "
                    "'Packaged Products' mode (can be promoted in review)."
                ),
            )
        return EligibilityClassification(
            coco_class_name=cls_norm,
            catalog_mode=mode,
            is_catalog_candidate=True,
            role="CATALOG_CANDIDATE",
            reason=f"Class '{cls_norm}' is eligible under 'Packaged Products' mode.",
        )

    if mode == CatalogMode.FURNITURE_AND_ELECTRONICS:
        if cls_norm in FURNITURE_AND_ELECTRONICS_CLASSES:
            return EligibilityClassification(
                coco_class_name=cls_norm,
                catalog_mode=mode,
                is_catalog_candidate=True,
                role="CATALOG_CANDIDATE",
                reason=f"Class '{cls_norm}' is eligible under 'Furniture & Electronics' mode.",
            )
        return EligibilityClassification(
            coco_class_name=cls_norm,
            catalog_mode=mode,
            is_catalog_candidate=False,
            role="CONTEXT_OBJECT",
            reason=(
                f"Class '{cls_norm}' treated as secondary context under "
                "'Furniture & Electronics' mode."
            ),
        )

    # GENERAL_OBJECTS
    return EligibilityClassification(
        coco_class_name=cls_norm,
        catalog_mode=mode,
        is_catalog_candidate=True,
        role="CATALOG_CANDIDATE",
        reason=f"Class '{cls_norm}' is eligible under 'General Objects' mode.",
    )
