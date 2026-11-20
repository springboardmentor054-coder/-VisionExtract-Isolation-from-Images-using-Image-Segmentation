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
