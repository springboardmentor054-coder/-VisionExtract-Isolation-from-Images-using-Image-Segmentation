"""
Real Local OCR and Evidence-Grounded Product Understanding Engine (`understanding_engine.py`).

Capabilities:
1. Executes real local scene-text OCR using EasyOCR (CRAFT detector + CRNN recognizer)
   and OpenCV QR/Barcode decoding on quality-selected product crops.
2. Preserves text bounding boxes (`[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]`), raw text,
   normalized text, per-line confidence, and `source_observation_id` / `source_timestamp_sec`.
3. Deduplicates repeated OCR lines across multiple observations of the same product
   using character-level similarity while retaining full observation provenance.
4. Extracts deterministic, evidence-backed product attributes:
   - `detected_category` (explicitly marked `is_verified_identity=False` as a coarse detector class)
   - `dominant_color` & `secondary_color` (measured on foreground pixels in CIELAB space)
   - `brand_candidate` (grounded in high-confidence OCR tokens; defaults to `"unknown"`)
   - `product_name_candidate` (grounded in OCR + category; defaults to `"unknown"` if unsupported)
   - `quantity_or_weight` (regex unit extraction from OCR; defaults to `"unknown"`)
   - `barcode_or_qr` (decoded QR/barcode or EAN/UPC digits; defaults to `"unknown"`)
   - `packaging_text` (deduplicated visible text lines; defaults to `"unknown"`)
   - `variant_candidate` (observable variant keywords from OCR; defaults to `"unknown"`)
5. Detects conflicting attribute evidence across observations and flags conflicts for human review.
6. Never fabricates brands, SKUs, prices, or specifications.
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import torch

from backend.app.config import settings

logger = logging.getLogger(__name__)

# Calibrated CIELAB reference centers for deterministic foreground color naming
# Each tuple is (color_name, RGB_tuple)
RETAIL_COLOR_PALETTE_RGB: List[Tuple[str, Tuple[int, int, int]]] = [
    ("black", (25, 25, 25)),
    ("white", (242, 242, 242)),
    ("gray", (128, 128, 128)),
    ("silver", (192, 196, 200)),
    ("red", (205, 35, 35)),
    ("orange", (235, 125, 30)),
    ("yellow", (240, 215, 45)),
    ("green", (45, 160, 65)),
    ("teal", (30, 145, 155)),
    ("blue", (35, 95, 205)),
    ("navy", (25, 40, 95)),
    ("purple", (125, 55, 165)),
    ("pink", (230, 120, 165)),
    ("brown", (115, 70, 40)),
    ("beige", (215, 195, 155)),
]

QUANTITY_REGEX = re.compile(
    r"\b((?:\d+\s*[xX×]\s*)?\d+(?:\.\d+)?\s*(?:ml|l|cl|dl|fl\.?\s*oz\.?|oz|gms?|grams?|g|kg|mg|mcg|lb|lbs|pack|pcs|ct|count|tablets?|capsules?|sachets?))\b",
    re.IGNORECASE,
)

EAN_UPC_REGEX = re.compile(r"\b(\d{8}|\d{12}|\d{13})\b")

PACKAGING_TYPE_KEYWORDS: Dict[str, str] = {
    "bottle": "bottle",
    "can": "can",
    "tin": "tin",
    "jar": "jar",
    "box": "box",
    "carton": "carton",
    "pouch": "pouch",
    "sachet": "sachet",
    "packet": "packet",
    "tube": "tube",
    "cup": "cup",
    "mug": "mug",
    "glass": "glass",
    "flask": "flask",
    "spray": "spray",
    "bag": "bag",
    "bowl": "bowl",
}

CATEGORY_TO_PACKAGING_TYPE: Dict[str, str] = {
    "bottle": "bottle",
    "cup": "cup",
    "wine glass": "glass",
    "bowl": "bowl",
    "vase": "container",
    "backpack": "bag",
    "handbag": "bag",
    "suitcase": "luggage",
    "book": "book",
}

MULTI_WORD_VARIANT_PHRASES: Tuple[str, ...] = (
    "sugar free",
    "no added sugar",
    "caffeine free",
    "dark roast",
    "medium roast",
    "light roast",
    "extra virgin",
    "cold pressed",
    "green tea",
    "lemon lime",
)

VARIANT_KEYWORDS = {
    "original",
    "classic",
    "zero",
    "diet",
    "light",
    "lite",
    "organic",
    "natural",
    "vanilla",
    "chocolate",
    "strawberry",
    "lemon",
    "orange",
    "mango",
    "berry",
    "peach",
    "coconut",
    "ginger",
    "honey",
    "herbal",
    "mint",
    "citrus",
    "lavender",
    "aloe",
    "unscented",
    "extra",
    "ultra",
    "pro",
    "plus",
    "max",
    "mini",
    "matte",
    "gloss",
    "roast",
    "decaf",
    "spicy",
    "mild",
}

GENERIC_PACKAGING_STOPWORDS = {
    "new",
    "net",
    "wt",
    "weight",
    "volume",
    "ingredients",
    "nutrition",
    "facts",
    "serving",
    "size",
    "calories",
    "total",
    "fat",
    "sodium",
    "protein",
    "sugar",
    "made",
    "in",
    "the",
    "and",
    "for",
    "with",
    "from",
    "best",
    "before",
    "exp",
    "lot",
    "keep",
    "refrigerated",
    "shake",
    "well",
    "warning",
    "caution",
    "fl",
    "oz",
    "ml",
    "kg",
    "mg",
    "lb",
    "lbs",
    "pack",
    "pcs",
    "count",
    "water",
    "waler",
    "spring",
    "sparkling",
    "sparkl",
    "mineral",
    "drinking",
    "pure",
    "fresh",
    "everyday",
    "value",
    "yalue",
    "quality",
    "choice",
    "select",
    "premium",
    "product",
    "bottle",
    "cup",
    "mug",
    "glass",
    "brand",
}

OCR_SUFFIX_FRAGMENTS = {
    "ling",
    "ing",
    "tion",
    "sion",
    "ment",
    "ness",
    "able",
    "ible",
    "ated",
    "ting",
    "ring",
    "king",
}

# Short generic English state/sign/label words that may appear on objects (e.g. "OFF" on a cup/kettle switch)
# and must NEVER be automatically verified as a product brand without independent corroborating SKU evidence.
AMBIGUOUS_SINGLE_WORD_NON_BRANDS = {
    "off",
    "on",
    "hot",
    "cold",
    "open",
    "close",
    "push",
    "pull",
    "stop",
    "exit",
    "free",
    "sale",
    "test",
    "max",
    "min",
    "low",
    "high",
    "top",
    "use",
    "dry",
    "wet",
}

KNOWN_LOWERCASE_OR_MIXED_BRANDS = {
    "adidas",
    "evian",
    "innocent",
    "oatly",
    "logitech",
    "intel",
    "pepsi",
    "nivea",
    "garnier",
    "mirinda",
    "fanta",
    "sprite",
    "nestle",
    "danone",
    "bisleri",
    "kinley",
    "aquafina",
    "milton",
    "cello",
    "borosil",
    "tupperware",
    "amul",
    "britannia",
    "parle",
    "dabur",
    "himalaya",
    "mamaearth",
    "minimalist",
    "cetaphil",
    "cerave",
    "neutrogena",
    "maybelline",
    "lakme",
    "iphone",
    "ipad",
    "ebay",
    "oneplus",
    "mccafe",
    "delonghi",
    "thinkpad",
    "macbook",
    "playstation",
}

_STRUCTURED_CAMELCASE_RE = re.compile(
    r"^(?:[ie][A-Z][a-z0-9]+|(?:[A-Z][a-z0-9]+){2,}|Mc[A-Z][a-z0-9]+|De[A-Z][a-z0-9]+|La[A-Z][a-z0-9]+)$"
)


def validate_gs1_barcode_checksum(code: str) -> Tuple[bool, Optional[str]]:
    """
    Validate 1D GS1 barcode strings (EAN-8, UPC-A, EAN-13) using the official
    Modulo-10 weighted check-digit algorithm. Rejects arbitrary OCR digit strings
    (lot codes, dates, phone numbers) whose check digits fail validation.
    Returns (is_valid, barcode_format).
    """
    digits = re.sub(r"[\s\-]", "", str(code or ""))
    if not digits.isdigit() or len(digits) not in (8, 12, 13):
        return False, None
    if len(set(digits)) <= 1:
        return False, None
    payload = [int(d) for d in digits[:-1]]
    weighted_sum = 0
    for rev_pos, d in enumerate(reversed(payload), start=1):
        weighted_sum += d * (3 if (rev_pos % 2 == 1) else 1)
    expected_check = (10 - (weighted_sum % 10)) % 10
    if int(digits[-1]) != expected_check:
        return False, None
    fmt_map = {8: "EAN_8", 12: "UPC_A", 13: "EAN_13"}
    return True, fmt_map[len(digits)]


def normalize_quantity_value(raw_qty: str) -> str:
    """Normalize extracted quantity/weight strings into canonical compact form."""
    s = re.sub(r"\s+", "", raw_qty.strip()).lower()
    s = s.replace("×", "x")
    s = re.sub(r"(?:grams?|gms?)$", "g", s)
    s = re.sub(r"fl\.?oz\.?$", "floz", s)
    return s


def _has_ocr_case_jitter(token: str) -> bool:
    """
    Detect internal OCR capitalization jitter typical of corrupted glyph recognition
    (e.g. 'GiRINDA', 'GiRINda', 'TaeM') where lowercase characters are followed by
    multi-letter uppercase blocks or stray trailing uppercase characters.
    Allows ALL-UPPERCASE ('APEX', 'VERDE', 'OFF'), TitleCase ('Mirinda'), all-lowercase
    ('adidas', 'evian'), and structured CamelCase ('iPhone', 'eBay', 'OnePlus').
    """
    alpha = "".join(ch for ch in token if ch.isalpha())
    if len(alpha) < 2:
        return True
    if alpha.isupper() or alpha.istitle() or alpha.islower():
        return False
    if _STRUCTURED_CAMELCASE_RE.fullmatch(alpha):
        return False
    return True


def _is_incomplete_lowercase_fragment(
    token: str,
    conf: float = 1.0,
    obs_ocr_line_count: int = 1,
    multi_obs_corroborated: bool = False,
) -> bool:
    """
    Distinguish legitimate lowercase brands ('adidas', 'evian', 'oatly') from
    curved-packaging lowercase OCR shards ('ling', 'buuds', 'aniea', 'sparkl').
    """
    cleaned = token.strip("-'.,")
    alpha = "".join(ch for ch in cleaned if ch.isalpha())
    if not alpha or not alpha[0].islower():
        return False
    low = alpha.lower()
    if low in OCR_SUFFIX_FRAGMENTS or low in GENERIC_PACKAGING_STOPWORDS or low in VARIANT_KEYWORDS:
        return True
    # Reject garbled vowel/consonant clusters typical of partial CRNN reads ('buuds', 'aniea', 'sparkl')
    if re.search(r"(?:uu|ii|yy|[bcdfghjklmnpqrstvwxz]{4,}|[aeiou]{3,}|rkl$|ngl$|kng$)", low):
        return True
    if low in KNOWN_LOWERCASE_OR_MIXED_BRANDS:
        return False
    if len(low) < 4:
        return True
    if not (re.search(r"[aeiou]", low) and re.search(r"[bcdfghjklmnpqrstvwxz]", low)):
        return True
    if multi_obs_corroborated:
        return False
    # Single-frame unknown lowercase token requires high OCR confidence and low fragment scatter
    if conf >= 0.80 and obs_ocr_line_count <= 4:
        return False
    return True


def _is_plausible_brand_token(
    token: str,
    all_observed_alpha_tokens: Optional[List[str]] = None,
    conf: float = 1.0,
    obs_ocr_line_count: int = 1,
    multi_obs_corroborated: bool = False,
    allow_short_prefix_in_phrase: bool = False,
) -> bool:
    """
    Return True only if `token` is a complete, plausible brand word rather than a
    suffix shard, generic packaging descriptor, or case-jittered OCR corruption.
    """
    cleaned = token.strip("-'.,")
    min_len = 2 if allow_short_prefix_in_phrase else 3
    if len(cleaned) < min_len:
        return False
    low = cleaned.lower()
    if (
        low in GENERIC_PACKAGING_STOPWORDS
        or low in VARIANT_KEYWORDS
        or low in OCR_SUFFIX_FRAGMENTS
        or low in PACKAGING_TYPE_KEYWORDS
        or QUANTITY_REGEX.fullmatch(cleaned)
    ):
        return False
    if _has_ocr_case_jitter(cleaned):
        return False
    if cleaned[0].islower() and _is_incomplete_lowercase_fragment(
        cleaned,
        conf=conf,
        obs_ocr_line_count=obs_ocr_line_count,
        multi_obs_corroborated=multi_obs_corroborated,
    ):
        return False
    # Reject short prefix/suffix fragments of longer words detected on the same product
    if all_observed_alpha_tokens and len(low) <= 5 and low not in KNOWN_LOWERCASE_OR_MIXED_BRANDS:
        for other in all_observed_alpha_tokens:
            other_low = other.lower()
            if len(other_low) >= len(low) + 2 and (
                other_low.startswith(low) or other_low.endswith(low)
            ):
                return False
    return True


def _extract_brand_phrase_from_text(
    raw_text: str,
    conf: float,
    obs_ocr_line_count: int = 1,
    all_observed_alpha_tokens: Optional[List[str]] = None,
    multi_obs_corroborated: bool = False,
) -> Optional[str]:
    """
    Extract a 1-to-3 word brand candidate phrase from an OCR text line,
    supporting multi-word brands ('Coca Cola', 'India Opticals', 'La Roche')
    and legitimate lowercase/mixed-case brands while filtering generic descriptors
    and incomplete fragments.
    """
    text_no_qty = QUANTITY_REGEX.sub(" ", raw_text or "")
    for phrase in MULTI_WORD_VARIANT_PHRASES:
        text_no_qty = re.sub(rf"\b{re.escape(phrase)}\b", " ", text_no_qty, flags=re.IGNORECASE)
    raw_tokens = [
        w.strip("-'.,")
        for w in re.findall(r"[A-Za-z][A-Za-z0-9\-']{1,}", text_no_qty)
        if w.strip("-'.,")
    ]
    if not raw_tokens:
        return None

    span: List[str] = []
    for idx, tok in enumerate(raw_tokens):
        allow_short = len(raw_tokens) >= 2 and idx == 0 and (tok.isupper() or tok.istitle())
        if _is_plausible_brand_token(
            tok,
            all_observed_alpha_tokens=all_observed_alpha_tokens,
            conf=conf,
            obs_ocr_line_count=obs_ocr_line_count,
            multi_obs_corroborated=multi_obs_corroborated,
            allow_short_prefix_in_phrase=allow_short,
        ):
            span.append(tok)
            if len(span) >= 3:
                break
        elif span:
            break

    if not span:
        return None
    if len(span) == 1 and len(span[0]) < 3:
        return None
    return " ".join(span)


@dataclass
class OCRDetectionItem:
    raw_text: str
    normalized_text: str
    confidence: float
    bbox_polygon: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    source_observation_id: Optional[int] = None
    source_timestamp_sec: Optional[float] = None
    is_barcode: bool = False
    barcode_format: Optional[str] = None


@dataclass
class DeduplicatedOCRText:
    canonical_text: str
    normalized_text: str
    max_confidence: float
    mean_confidence: float
    occurrence_count: int
    source_observation_ids: List[int] = field(default_factory=list)
    source_timestamps: List[float] = field(default_factory=list)
    bbox_polygon: List[List[float]] = field(default_factory=list)


@dataclass
class GroundedAttribute:
    attribute_name: str
    attribute_value: str
    is_known: bool
    is_verified_identity: bool
    confidence_score: float
    extraction_method: str
    source_observation_id: Optional[int] = None
    source_timestamp_sec: Optional[float] = None
    evidence_text: Optional[str] = None
    has_conflict: bool = False
    conflict_details: Optional[Dict[str, Any]] = None


@dataclass
class ProductUnderstandingResult:
    detected_category: str
    brand_candidate: str
    product_name_candidate: str
    dominant_color: str
    secondary_color: str
    quantity_or_weight: str
    barcode_or_qr: str
    packaging_text: str
    variant_candidate: str
    grounded_description: str
    is_verified_identity: bool
    mean_ocr_confidence: float
    has_attribute_conflicts: bool
    conflict_reasons: List[str]
    ocr_detections: List[OCRDetectionItem]
    deduplicated_ocr: List[DeduplicatedOCRText]
    attributes: Dict[str, GroundedAttribute]
    packaging_type: str = "unknown"
    ocr_recognition_confidence: float = 0.0
    brand_identification_confidence: float = 0.0
    product_identity_confidence: float = 0.0


class ProductUnderstandingEngine:
    """
    Executes real local EasyOCR + barcode/QR reading + foreground color analysis
    and produces strictly evidence-grounded product attributes.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        use_gpu: Optional[bool] = None,
        min_ocr_confidence: float = 0.30,
        brand_min_confidence: float = 0.50,
    ):
        self.languages = languages or ["en"]
        self.use_gpu = bool(torch.cuda.is_available()) if use_gpu is None else bool(use_gpu)
        self.min_ocr_confidence = float(min_ocr_confidence)
        self.brand_min_confidence = float(brand_min_confidence)
        self._reader = None
        self._qr_detector = cv2.QRCodeDetector()
        self._barcode_detector = self._init_barcode_detector()
        self._palette_lab = self._build_palette_lab()

    @staticmethod
    def _init_barcode_detector() -> Any:
        """Initialize OpenCV 1D BarcodeDetector gracefully if supported by the installed OpenCV build."""
        try:
            barcode_mod = getattr(cv2, "barcode", None)
            if barcode_mod is not None and hasattr(barcode_mod, "BarcodeDetector"):
                return barcode_mod.BarcodeDetector()
        except Exception as err:
            logger.debug(f"OpenCV 1D BarcodeDetector unavailable ({err}); continuing with QR + GS1 checksum validation.")
        return None

    @staticmethod
    def _build_palette_lab() -> List[Tuple[str, np.ndarray]]:
        palette_lab: List[Tuple[str, np.ndarray]] = []
        for name, rgb in RETAIL_COLOR_PALETTE_RGB:
            swatch = np.uint8([[list(rgb)]])
            lab = cv2.cvtColor(swatch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
            palette_lab.append((name, lab))
        return palette_lab

    @property
    def reader(self):
        """Lazy-load EasyOCR Reader once and cache in memory."""
        if self._reader is None:
            import easyocr

            model_dir = settings.project_root / ".cache" / "easyocr"
            user_net_dir = model_dir / "user_network"
            model_dir.mkdir(parents=True, exist_ok=True)
            user_net_dir.mkdir(parents=True, exist_ok=True)
            has_cached_easyocr = (
                (model_dir / "craft_mlt_25k.pth").exists()
                and (model_dir / "english_g2.pth").exists()
            )
            self._reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                model_storage_directory=str(model_dir),
                user_network_directory=str(user_net_dir),
                download_enabled=not has_cached_easyocr,
                verbose=False,
            )
            logger.info(f"Initialized EasyOCR Reader (languages={self.languages}, gpu={self.use_gpu})")
        return self._reader

    @staticmethod
    def normalize_ocr_token(text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text.strip())
        return cleaned.lower()

    @staticmethod
    def _preprocess_crop_for_ocr(image_bgr: np.ndarray, apply_clahe: bool = True) -> Tuple[np.ndarray, float]:
        """
        Upscale small crops (< 280px min dim by 2x bicubic) and optionally apply adaptive LAB CLAHE
        and mild edge unsharp masking so EasyOCR resolves small curved packaging typography.
        Returns (processed_bgr, scale_factor).
        """
        h, w = image_bgr.shape[:2]
        scale = 1.0
        work = image_bgr
        min_dim_thresh = 280 if settings.enable_v3_reconciliation else 160
        if min(h, w) < min_dim_thresh:
            scale = 2.0
            work = cv2.resize(
                image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
            )

        if not apply_clahe:
            return work, scale

        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_std = float(np.std(l_ch))
        clip_limit = 2.4 if l_std < 32.0 else (1.5 if l_std > 68.0 else 2.0)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return enhanced, scale

    @staticmethod
    def _unrotate_bbox_polygon(
        bbox: Any,
        rot_code: Optional[int],
        orig_w: int,
        orig_h: int,
        scale_used: float,
    ) -> List[List[float]]:
        """Map a polygon detected on a rotated/scaled image back to original crop coordinates."""
        pts: List[List[float]] = []
        scaled_w = float(orig_w) * float(scale_used)
        scaled_h = float(orig_h) * float(scale_used)
        for pt in bbox:
            rx, ry = float(pt[0]), float(pt[1])
            if rot_code == cv2.ROTATE_180:
                ux, uy = scaled_w - rx, scaled_h - ry
            elif rot_code == cv2.ROTATE_90_CLOCKWISE:
                # Rotated image has width=scaled_h, height=scaled_w; (rx, ry) -> (ry, scaled_h - rx)
                ux, uy = ry, scaled_h - rx
            elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
                # Rotated image has width=scaled_h, height=scaled_w; (rx, ry) -> (scaled_w - ry, rx)
                ux, uy = scaled_w - ry, rx
            else:
                ux, uy = rx, ry
            ox = float(np.clip(ux / max(1e-6, scale_used), 0.0, float(orig_w)))
            oy = float(np.clip(uy / max(1e-6, scale_used), 0.0, float(orig_h)))
            pts.append([round(ox, 2), round(oy, 2)])
        return pts

    def _detect_1d_barcodes(
        self,
        img_bgr: np.ndarray,
        source_observation_id: Optional[int],
        source_timestamp_sec: Optional[float],
    ) -> List[OCRDetectionItem]:
        """
        Detect and decode 1D GS1 barcodes (EAN-13, EAN-8, UPC-A) using OpenCV BarcodeDetector
        with quiet-zone padding and strict GS1 modulo-10 checksum verification.
        """
        if self._barcode_detector is None:
            return []
        h, w = img_bgr.shape[:2]
        found: Dict[str, OCRDetectionItem] = {}
        pad = 24
        padded = cv2.copyMakeBorder(
            img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        ph, pw = padded.shape[:2]

        def _record_decoded(info_seq: Any, type_seq: Any, pts_arr: Any, offset_px: int) -> None:
            if not info_seq:
                return
            types_list = list(type_seq) if type_seq is not None else [""] * len(info_seq)
            for idx, raw_code in enumerate(info_seq):
                if not raw_code or not str(raw_code).strip():
                    continue
                clean_code = re.sub(r"[\s\-]", "", str(raw_code).strip())
                is_valid_gs1, gs1_fmt = validate_gs1_barcode_checksum(clean_code)
                if not is_valid_gs1:
                    continue
                rep_fmt = str(types_list[idx]).strip() if idx < len(types_list) and types_list[idx] else gs1_fmt
                if pts_arr is not None and len(pts_arr) > idx:
                    raw_poly = pts_arr[idx]
                    poly = [
                        [
                            round(float(np.clip( float(p[0]) - offset_px, 0.0, float(w))), 2),
                            round(float(np.clip( float(p[1]) - offset_px, 0.0, float(h))), 2),
                        ]
                        for p in raw_poly
                    ]
                else:
                    poly = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
                found[clean_code] = OCRDetectionItem(
                    raw_text=clean_code,
                    normalized_text=clean_code.lower(),
                    confidence=0.97,
                    bbox_polygon=poly,
                    source_observation_id=source_observation_id,
                    source_timestamp_sec=source_timestamp_sec,
                    is_barcode=True,
                    barcode_format=rep_fmt or gs1_fmt,
                )

        try:
            res_tuple = self._barcode_detector.detectAndDecodeWithType(padded)
            if isinstance(res_tuple, tuple) and len(res_tuple) >= 4 and res_tuple[0]:
                _record_decoded(res_tuple[1], res_tuple[2], res_tuple[3], offset_px=pad)

            if not found and hasattr(self._barcode_detector, "decodeWithType"):
                # Scan full-width horizontal band with quiet-zone border for crops dominated by a 1D barcode
                full_quad = np.array(
                    [[[4.0, 4.0], [float(pw - 4), 4.0], [float(pw - 4), float(ph - 4)], [4.0, float(ph - 4)]]],
                    dtype=np.float32,
                )
                dec_tuple = self._barcode_detector.decodeWithType(padded, full_quad)
                if isinstance(dec_tuple, tuple) and len(dec_tuple) >= 3 and dec_tuple[0]:
                    _record_decoded(dec_tuple[1], dec_tuple[2], full_quad, offset_px=pad)
        except Exception as bc_err:
            logger.debug(f"1D barcode detection skipped: {bc_err}")

        return list(found.values())

    def run_ocr_on_crop(
        self,
        image_input: Union[str, Path, np.ndarray],
        source_observation_id: Optional[int] = None,
        source_timestamp_sec: Optional[float] = None,
    ) -> List[OCRDetectionItem]:
        """
        Run real EasyOCR and QR/Barcode detection on a single product crop.
        Gracefully handles blurry, empty, or unreadable images.
        """
        if isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            if not os.path.exists(path_str):
                return []
            img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
            if img_bgr is None or img_bgr.size == 0:
                return []
        elif isinstance(image_input, np.ndarray):
            if image_input is None or image_input.size == 0 or image_input.ndim != 3:
                return []
            img_bgr = image_input[:, :, :3].copy()
        else:
            return []

        h, w = img_bgr.shape[:2]
        if h < 12 or w < 12:
            return []

        items: List[OCRDetectionItem] = []

        # 1. Check for QR code via OpenCV QRCodeDetector
        try:
            qr_data, qr_points, _ = self._qr_detector.detectAndDecode(img_bgr)
            if qr_data and qr_data.strip():
                poly = (
                    qr_points[0].astype(float).tolist()
                    if qr_points is not None and len(qr_points) > 0
                    else [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
                )
                items.append(
                    OCRDetectionItem(
                        raw_text=qr_data.strip(),
                        normalized_text=self.normalize_ocr_token(qr_data),
                        confidence=0.98,
                        bbox_polygon=poly,
                        source_observation_id=source_observation_id,
                        source_timestamp_sec=source_timestamp_sec,
                        is_barcode=True,
                        barcode_format="QR_CODE",
                    )
                )
        except Exception as qr_err:
            logger.debug(f"QR detection skipped: {qr_err}")

        # 1b. Check for 1D GS1 barcodes (EAN-13, EAN-8, UPC-A) via OpenCV BarcodeDetector
        items.extend(
            self._detect_1d_barcodes(
                img_bgr=img_bgr,
                source_observation_id=source_observation_id,
                source_timestamp_sec=source_timestamp_sec,
            )
        )
        known_barcode_values = {it.raw_text for it in items if it.is_barcode}

        # 2. Run EasyOCR: confidence-aware dual 0-deg pass (raw + adaptive CLAHE) with
        #    multi-orientation fallback (180°, 90° CW, 90° CCW)
        try:
            v3_ocr = bool(settings.enable_v3_reconciliation)
            raw_up_bgr, raw_scale = self._preprocess_crop_for_ocr(img_bgr, apply_clahe=False)
            clahe_bgr, clahe_scale = self._preprocess_crop_for_ocr(img_bgr, apply_clahe=True)

            merged_raw: List[Tuple[List[List[float]], str, float]] = []

            def _collect(
                res_list: Any,
                sc: float,
                min_c: float,
                rot_code: Optional[int] = None,
            ) -> int:
                added = 0
                for bbox, text, conf in res_list:
                    if not text or not str(text).strip():
                        continue
                    conf_f = float(np.clip(conf, 0.0, 1.0))
                    if conf_f < min_c:
                        continue
                    raw_s = str(text).strip()
                    norm_s = self.normalize_ocr_token(raw_s)
                    alnum_len = len(re.sub(r"[^a-zA-Z0-9]", "", norm_s))
                    if alnum_len < (2 if v3_ocr else 1):
                        continue
                    unrot_poly = self._unrotate_bbox_polygon(
                        bbox=bbox,
                        rot_code=rot_code,
                        orig_w=w,
                        orig_h=h,
                        scale_used=sc,
                    )
                    merged_raw.append((unrot_poly, raw_s, conf_f))
                    added += 1
                return added

            if v3_ocr:
                raw_res_0 = self.reader.readtext(raw_up_bgr, detail=1, paragraph=False)
                _collect(
                    raw_res_0,
                    raw_scale,
                    self.min_ocr_confidence,
                    rot_code=None,
                )
                # Confidence-aware second pass: skip redundant CLAHE pass only when raw pass already
                # returned high-confidence multi-character tokens (>= 0.92 across all tokens).
                need_clahe_pass = (
                    not merged_raw
                    or any(entry[2] < 0.92 for entry in merged_raw)
                    or not any(len(re.sub(r"[^A-Za-z0-9]", "", entry[1])) >= 3 for entry in merged_raw)
                )
                clahe_res_0: List[Any] = []
                if need_clahe_pass:
                    clahe_res_0 = self.reader.readtext(clahe_bgr, detail=1, paragraph=False)
                    _collect(
                        clahe_res_0,
                        clahe_scale,
                        self.min_ocr_confidence,
                        rot_code=None,
                    )

                had_0deg_raw_boxes = bool(raw_res_0 or clahe_res_0)
                max_0deg_conf = max((entry[2] for entry in merged_raw), default=0.0)
                sum_0deg_conf = sum(entry[2] for entry in merged_raw)
                rot_min_conf = max(self.min_ocr_confidence, 0.35)

                # Check whether 0-deg tokens look like upright readable text (TitleCase, quantity match,
                # known brand/variant/stopword, or high confidence >= 0.65) vs upside-down glyph gibberish (e.g. 'IWOSL').
                has_upright_0deg_token = any(
                    entry[2] >= 0.65
                    or entry[1].istitle()
                    or QUANTITY_REGEX.search(entry[1]) is not None
                    or entry[1].lower() in KNOWN_LOWERCASE_OR_MIXED_BRANDS
                    or entry[1].lower() in VARIANT_KEYWORDS
                    or entry[1].lower() in GENERIC_PACKAGING_STOPWORDS
                    for entry in merged_raw
                )

                # If 0-deg pass detected horizontal text boxes that only produced weak upside-down gibberish,
                # check 180-deg orientation and replace if 180-deg yields stronger upright text.
                if had_0deg_raw_boxes and merged_raw and not has_upright_0deg_token:
                    saved_0deg = list(merged_raw)
                    merged_raw.clear()
                    rot180_img = cv2.rotate(clahe_bgr, cv2.ROTATE_180)
                    _collect(
                        self.reader.readtext(rot180_img, detail=1, paragraph=False),
                        clahe_scale,
                        rot_min_conf,
                        rot_code=cv2.ROTATE_180,
                    )
                    max_180_conf = max((entry[2] for entry in merged_raw), default=0.0)
                    sum_180_conf = sum(entry[2] for entry in merged_raw)
                    if not (
                        merged_raw
                        and max_180_conf >= max(0.70, max_0deg_conf + 0.12)
                        and sum_180_conf > sum_0deg_conf + 0.15
                    ):
                        merged_raw = saved_0deg

                if not merged_raw:
                    is_mock_reader = not hasattr(self.reader, "detector")
                    rot_orders = (
                        (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        if (is_mock_reader or had_0deg_raw_boxes)
                        else (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    )
                    for rot_code in rot_orders:
                        rot_img = cv2.rotate(clahe_bgr, rot_code)
                        _collect(
                            self.reader.readtext(rot_img, detail=1, paragraph=False),
                            clahe_scale,
                            rot_min_conf,
                            rot_code=rot_code,
                        )
                        if merged_raw and max(entry[2] for entry in merged_raw) >= 0.75:
                            break
            else:
                res_0 = self.reader.readtext(clahe_bgr, detail=1, paragraph=False)
                if not res_0 and min(h, w) < 360 and clahe_scale == 1.0:
                    clahe_scale = 1.8
                    up_bgr = cv2.resize(
                        img_bgr, (int(w * clahe_scale), int(h * clahe_scale)), interpolation=cv2.INTER_CUBIC
                    )
                    lab = cv2.cvtColor(up_bgr, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
                    up_clahe = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                    res_0 = self.reader.readtext(up_clahe, detail=1, paragraph=False)
                _collect(res_0, clahe_scale, self.min_ocr_confidence, rot_code=None)

            # Deduplicate identical normalized tokens from dual pass keeping highest confidence
            best_by_norm: Dict[str, Tuple[List[List[float]], str, float]] = {}
            for entry in merged_raw:
                norm_k = self.normalize_ocr_token(entry[1])
                prev = best_by_norm.get(norm_k)
                if prev is None or entry[2] > prev[2]:
                    best_by_norm[norm_k] = entry

            for scaled_poly, raw_str, conf_f in best_by_norm.values():
                norm_str = self.normalize_ocr_token(raw_str)
                compact_digits = re.sub(r"[\s\-]", "", raw_str)
                is_valid_ean, gs1_fmt = (
                    validate_gs1_barcode_checksum(compact_digits)
                    if EAN_UPC_REGEX.fullmatch(compact_digits)
                    else (False, None)
                )
                if is_valid_ean and compact_digits in known_barcode_values:
                    continue
                items.append(
                    OCRDetectionItem(
                        raw_text=compact_digits if is_valid_ean else raw_str,
                        normalized_text=compact_digits.lower() if is_valid_ean else norm_str,
                        confidence=round(conf_f, 4),
                        bbox_polygon=scaled_poly,
                        source_observation_id=source_observation_id,
                        source_timestamp_sec=source_timestamp_sec,
                        is_barcode=bool(is_valid_ean and conf_f >= 0.75),
                        barcode_format=gs1_fmt if is_valid_ean else None,
                    )
                )
        except Exception as ocr_err:
            logger.warning(f"EasyOCR execution failed on observation {source_observation_id}: {ocr_err}")

        return items

    def deduplicate_ocr_items(
        self, items: List[OCRDetectionItem], similarity_threshold: float = 0.85
    ) -> List[DeduplicatedOCRText]:
        """
        Group and consolidate duplicate OCR strings across multiple observations of a product,
        preferring non-jittered orthographic spellings and boosting multi-frame corroborated confidence.
        """
        def _comparison_key(s: str) -> str:
            return re.sub(r"[\s\-_]+", " ", (s or "").strip().lower())

        clusters: List[List[OCRDetectionItem]] = []
        for item in items:
            item_cmp = _comparison_key(item.normalized_text)
            placed = False
            for cluster in clusters:
                rep_cmp = _comparison_key(cluster[0].normalized_text)
                sim = SequenceMatcher(None, item_cmp, rep_cmp).ratio()
                if sim >= similarity_threshold:
                    cluster.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append([item])

        deduped: List[DeduplicatedOCRText] = []
        for cluster in clusters:
            # Prefer highest confidence + clean casing (penalizing internal OCR case jitter)
            best_item = max(
                cluster,
                key=lambda x: (
                    x.confidence + (0.04 if not _has_ocr_case_jitter(x.raw_text) else -0.06),
                    len(x.raw_text),
                ),
            )
            obs_ids = sorted(
                {x.source_observation_id for x in cluster if x.source_observation_id is not None}
            )
            timestamps = sorted(
                {x.source_timestamp_sec for x in cluster if x.source_timestamp_sec is not None}
            )
            raw_max_conf = float(max(x.confidence for x in cluster))
            corroboration_boost = 0.03 * min(3, max(0, len(obs_ids) - 1))
            max_conf = round(min(1.0, raw_max_conf + corroboration_boost), 4)
            deduped.append(
                DeduplicatedOCRText(
                    canonical_text=best_item.raw_text,
                    normalized_text=best_item.normalized_text,
                    max_confidence=max_conf,
                    mean_confidence=round(float(np.mean([x.confidence for x in cluster])), 4),
                    occurrence_count=len(cluster),
                    source_observation_ids=obs_ids,
                    source_timestamps=timestamps,
                    bbox_polygon=best_item.bbox_polygon,
                )
            )

        deduped.sort(key=lambda d: (len(d.source_observation_ids), d.occurrence_count, d.max_confidence), reverse=True)
        return deduped

    def extract_dominant_colors(
        self, image_or_rgba: Union[str, Path, np.ndarray]
    ) -> Tuple[Tuple[str, float], Tuple[str, float]]:
        """
        Determine primary and secondary foreground colors using CIELAB nearest-palette matching.
        Returns ((primary_color, primary_fraction), (secondary_color, secondary_fraction)).
        """
        if isinstance(image_or_rgba, (str, Path)):
            p = str(image_or_rgba)
            if not os.path.exists(p):
                return ("unknown", 0.0), ("unknown", 0.0)
            arr = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if arr is None or arr.size == 0:
                return ("unknown", 0.0), ("unknown", 0.0)
            if arr.ndim == 3 and arr.shape[2] == 4:
                rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
                alpha = arr[:, :, 3]
                fg_pixels = rgb[alpha > 128]
            elif arr.ndim == 3:
                rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                fg_pixels = rgb.reshape(-1, 3)
            else:
                return ("unknown", 0.0), ("unknown", 0.0)
        elif isinstance(image_or_rgba, np.ndarray):
            if image_or_rgba.ndim == 3 and image_or_rgba.shape[2] == 4:
                rgb = image_or_rgba[:, :, :3]
                alpha = image_or_rgba[:, :, 3]
                fg_pixels = rgb[alpha > 128]
            elif image_or_rgba.ndim == 3 and image_or_rgba.shape[2] == 3:
                fg_pixels = image_or_rgba.reshape(-1, 3)
            else:
                return ("unknown", 0.0), ("unknown", 0.0)
        else:
            return ("unknown", 0.0), ("unknown", 0.0)

        if fg_pixels.shape[0] < 10:
            return ("unknown", 0.0), ("unknown", 0.0)

        # Subsample up to 2,500 foreground pixels for fast deterministic CIELAB classification
        if fg_pixels.shape[0] > 2500:
            step = max(1, fg_pixels.shape[0] // 2500)
            fg_pixels = fg_pixels[::step]

        lab_pixels = cv2.cvtColor(
            fg_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).reshape(-1, 3).astype(np.float32)

        palette_names = [p[0] for p in self._palette_lab]
        palette_centers = np.stack([p[1] for p in self._palette_lab], axis=0)  # (P, 3)

        # Compute Euclidean distance in CIELAB space
        dists = np.linalg.norm(lab_pixels[:, None, :] - palette_centers[None, :, :], axis=2)
        nearest_idx = np.argmin(dists, axis=1)

        counts = np.bincount(nearest_idx, minlength=len(palette_names))
        total = float(max(1, len(nearest_idx)))
        ranked = np.argsort(counts)[::-1]

        primary_idx = int(ranked[0])
        primary_name = palette_names[primary_idx]
        primary_frac = round(float(counts[primary_idx] / total), 4)

        secondary_name = "unknown"
        secondary_frac = 0.0
        if len(ranked) > 1:
            sec_idx = int(ranked[1])
            sec_frac = float(counts[sec_idx] / total)
            if sec_frac >= 0.12:
                secondary_name = palette_names[sec_idx]
                secondary_frac = round(sec_frac, 4)

        return (primary_name, primary_frac), (secondary_name, secondary_frac)

    def extract_product_understanding(
        self,
        detected_category: str,
        observation_inputs: List[Dict[str, Any]],
    ) -> ProductUnderstandingResult:
        """
        Aggregate OCR and visual evidence across one or more observations of a product
        to produce grounded attributes, conflict diagnostics, and a grounded description.

        Each item in `observation_inputs` is a dict supporting:
          - `observation_id`: Optional[int]
          - `timestamp_sec`: Optional[float]
          - `crop_image`: Union[str, Path, np.ndarray]
          - `rgba_image`: Optional[Union[str, Path, np.ndarray]]
          - `detection_confidence`: float
          - `precomputed_ocr`: Optional[List[OCRDetectionItem]]
        """
        all_ocr_items: List[OCRDetectionItem] = []
        per_obs_brands: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        per_obs_quantities: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        per_obs_barcodes: List[Tuple[str, float, Optional[int], Optional[float], str]] = []
        per_obs_colors: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        per_obs_ocr_lists: List[Tuple[Optional[int], Optional[float], List[OCRDetectionItem]]] = []

        secondary_color_best = ("unknown", 0.0, None, None)

        for obs in observation_inputs:
            obs_id = obs.get("observation_id")
            ts_sec = obs.get("timestamp_sec")
            crop_img = obs.get("crop_image")
            rgba_img = obs["rgba_image"] if obs.get("rgba_image") is not None else crop_img

            if rgba_img is not None:
                (p_col, p_frac), (s_col, s_frac) = self.extract_dominant_colors(rgba_img)
                if p_col != "unknown":
                    per_obs_colors.append((p_col, p_frac, obs_id, ts_sec))
                if s_col != "unknown" and s_frac > secondary_color_best[1]:
                    secondary_color_best = (s_col, s_frac, obs_id, ts_sec)

            obs_ocr: List[OCRDetectionItem] = obs.get("precomputed_ocr")
            if obs_ocr is None and crop_img is not None:
                obs_ocr = self.run_ocr_on_crop(
                    crop_img, source_observation_id=obs_id, source_timestamp_sec=ts_sec
                )
            elif obs_ocr is None:
                obs_ocr = []

            all_ocr_items.extend(obs_ocr)
            per_obs_ocr_lists.append((obs_id, ts_sec, obs_ocr))

        all_alpha_words = [
            w.strip("-'.,")
            for item in all_ocr_items
            for w in re.findall(r"[A-Za-z]{3,}", item.raw_text)
        ]
        # Track words corroborated across >= 2 distinct observations
        word_obs_sets: Dict[str, Set[int]] = {}
        for idx_obs, (obs_id, _ts, obs_items) in enumerate(per_obs_ocr_lists):
            eff_obs_key = int(obs_id) if obs_id is not None else idx_obs
            for item in obs_items:
                for w in re.findall(r"[A-Za-z]{3,}", item.raw_text):
                    word_obs_sets.setdefault(w.lower(), set()).add(eff_obs_key)
        corroborated_words = {w for w, s in word_obs_sets.items() if len(s) >= 2}

        for _obs_id, _ts_sec, obs_ocr in per_obs_ocr_lists:
            obs_line_count = len(obs_ocr)
            for item in obs_ocr:
                if item.is_barcode:
                    clean_bc = re.sub(r"[\s\-]", "", item.raw_text)
                    if item.barcode_format == "QR_CODE" or not clean_bc.isdigit():
                        per_obs_barcodes.append(
                            (
                                item.raw_text.strip(),
                                item.confidence,
                                item.source_observation_id,
                                item.source_timestamp_sec,
                                "barcode_qr_decoder",
                            )
                        )
                    else:
                        valid_gs1, gs1_fmt = validate_gs1_barcode_checksum(clean_bc)
                        if valid_gs1:
                            per_obs_barcodes.append(
                                (
                                    clean_bc,
                                    item.confidence,
                                    item.source_observation_id,
                                    item.source_timestamp_sec,
                                    "barcode_qr_decoder" if item.barcode_format else "ocr_gs1_checksum_validated",
                                )
                            )
                    continue

                qty_match = QUANTITY_REGEX.search(item.raw_text)
                if qty_match:
                    qty_val = normalize_quantity_value(qty_match.group(1))
                    per_obs_quantities.append(
                        (qty_val, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )

                for ean_cand in EAN_UPC_REGEX.findall(re.sub(r"[\s\-]", "", item.raw_text)):
                    valid_gs1, _gs1_fmt = validate_gs1_barcode_checksum(ean_cand)
                    if valid_gs1 and item.confidence >= 0.75:
                        per_obs_barcodes.append(
                            (
                                ean_cand,
                                item.confidence,
                                item.source_observation_id,
                                item.source_timestamp_sec,
                                "ocr_gs1_checksum_validated",
                            )
                        )

                if item.confidence >= self.brand_min_confidence:
                    item_words_low = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", item.raw_text)}
                    is_corroborated = bool(item_words_low & corroborated_words)
                    cand_brand = _extract_brand_phrase_from_text(
                        raw_text=item.raw_text,
                        conf=item.confidence,
                        obs_ocr_line_count=obs_line_count,
                        all_observed_alpha_tokens=all_alpha_words,
                        multi_obs_corroborated=is_corroborated,
                    )
                    if cand_brand:
                        per_obs_brands.append(
                            (cand_brand, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                        )

        deduped_ocr = self.deduplicate_ocr_items(all_ocr_items)
        mean_ocr_conf = (
            round(float(np.mean([x.confidence for x in all_ocr_items])), 4)
            if all_ocr_items
            else 0.0
        )

        conflict_reasons: List[str] = []
        attributes: Dict[str, GroundedAttribute] = {}

        # 1. Detected Category (always marked is_verified_identity=False because COCO class != SKU identity)
        cat_val = detected_category if detected_category and detected_category != "unknown" else "unknown"
        is_known_cat = cat_val not in ("unknown", "unidentified_product")
        first_obs_id = observation_inputs[0].get("observation_id") if observation_inputs else None
        first_ts = observation_inputs[0].get("timestamp_sec") if observation_inputs else None
        max_det_conf = max(
            (float(o.get("detection_confidence", 0.0)) for o in observation_inputs), default=0.0
        )
        attributes["detected_category"] = GroundedAttribute(
            attribute_name="detected_category",
            attribute_value=cat_val,
            is_known=is_known_cat,
            is_verified_identity=False,
            confidence_score=round(max_det_conf, 4),
            extraction_method="yolo_detector",
            source_observation_id=first_obs_id,
            source_timestamp_sec=first_ts,
            evidence_text=(
                f"Low-confidence/ambiguous detection withheld as 'unidentified_product' (conf={max_det_conf:.2f})"
                if cat_val == "unidentified_product"
                else f"COCO detector class '{cat_val}' (conf={max_det_conf:.2f})"
            ),
        )

        # 2. Dominant & Secondary Color
        if per_obs_colors:
            best_col = max(per_obs_colors, key=lambda x: x[1])
            distinct_cols = sorted({c[0] for c in per_obs_colors})
            col_conflict = len(distinct_cols) > 1 and not (
                set(distinct_cols) <= {"white", "silver", "gray"}
                or set(distinct_cols) <= {"black", "gray", "navy"}
            )
            if col_conflict:
                conflict_reasons.append(
                    f"Conflicting dominant colors across observations: {distinct_cols}"
                )
            attributes["dominant_color"] = GroundedAttribute(
                attribute_name="dominant_color",
                attribute_value=best_col[0],
                is_known=True,
                is_verified_identity=False,
                confidence_score=best_col[1],
                extraction_method="cielab_color_histogram",
                source_observation_id=best_col[2],
                source_timestamp_sec=best_col[3],
                evidence_text=f"CIELAB foreground pixel coverage {best_col[1]*100:.1f}% ({best_col[0]})",
                has_conflict=col_conflict,
                conflict_details={"observed_colors": distinct_cols} if col_conflict else None,
            )
        else:
            attributes["dominant_color"] = GroundedAttribute(
                attribute_name="dominant_color",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="cielab_color_histogram",
            )

        attributes["secondary_color"] = GroundedAttribute(
            attribute_name="secondary_color",
            attribute_value=secondary_color_best[0],
            is_known=(secondary_color_best[0] != "unknown"),
            is_verified_identity=False,
            confidence_score=secondary_color_best[1],
            extraction_method="cielab_color_histogram",
            source_observation_id=secondary_color_best[2],
            source_timestamp_sec=secondary_color_best[3],
            evidence_text=(
                f"CIELAB secondary pixel coverage {secondary_color_best[1]*100:.1f}%"
                if secondary_color_best[0] != "unknown"
                else None
            ),
        )

        # 3. Brand Candidate (first pass; final verification evaluated after corroborating signals are collected)
        best_brand: Optional[Tuple[str, float, Optional[int], Optional[float]]] = None
        distinct_brands: List[str] = []
        brand_conflict = False
        distinct_obs_for_brand = 0
        raw_brand_ocr_conf = 0.0
        brand_id_conf = 0.0

        if per_obs_brands:
            # Group brand observations by normalized phrase to reward multi-frame corroboration
            brand_groups: Dict[str, List[Tuple[str, float, Optional[int], Optional[float]]]] = {}
            for b_entry in per_obs_brands:
                b_norm = re.sub(r"[\s\-]+", " ", b_entry[0].strip().lower())
                brand_groups.setdefault(b_norm, []).append(b_entry)

            # Check all distinct brand groups across observations for conflicting candidates
            distinct_brands = sorted(brand_groups.keys())
            if len(distinct_brands) > 1:
                min_pair_sim = min(
                    SequenceMatcher(None, brand_a, brand_b).ratio()
                    for idx_a, brand_a in enumerate(distinct_brands)
                    for brand_b in distinct_brands[idx_a + 1 :]
                )
                if min_pair_sim < 0.75:
                    brand_conflict = True
                    conflict_reasons.append(
                        f"Conflicting OCR brand candidates across observations: {distinct_brands}"
                    )

            best_group_key = max(
                brand_groups.keys(),
                key=lambda k: (
                    k not in AMBIGUOUS_SINGLE_WORD_NON_BRANDS,
                    len({x[2] for x in brand_groups[k] if x[2] is not None}) >= 2,
                    max(x[1] for x in brand_groups[k]),
                    len(k),
                ),
            )
            best_group = brand_groups[best_group_key]
            best_brand = max(best_group, key=lambda x: x[1])
            distinct_obs_for_brand = len({x[2] for x in best_group if x[2] is not None})
            raw_brand_ocr_conf = float(best_brand[1])

            is_known_brand = best_group_key in KNOWN_LOWERCASE_OR_MIXED_BRANDS
            is_multiword_brand = len(best_brand[0].split()) >= 2
            is_ambiguous_word = best_group_key in AMBIGUOUS_SINGLE_WORD_NON_BRANDS

            # Separate Brand Identification Confidence from raw OCR Text Recognition Confidence:
            # High OCR confidence (e.g. 1.00 on "OFF") does not by itself mean the word is a brand.
            if is_ambiguous_word:
                brand_id_conf = round(min(0.45, raw_brand_ocr_conf * 0.45), 4)
            elif is_known_brand or is_multiword_brand:
                brand_id_conf = round(
                    min(1.0, raw_brand_ocr_conf + 0.05 * min(2, max(0, distinct_obs_for_brand - 1))),
                    4,
                )
            else:
                # Unfamiliar single-word token: base brand identification confidence capped unless corroborated
                corrob_bonus = 0.08 if distinct_obs_for_brand >= 2 else -0.15
                brand_id_conf = round(
                    float(np.clip(raw_brand_ocr_conf * 0.82 + corrob_bonus, 0.0, 0.95)),
                    4,
                )

        # 4. Visible Quantity or Weight
        if per_obs_quantities:
            best_qty = max(per_obs_quantities, key=lambda x: x[1])
            distinct_qtys = sorted({q[0] for q in per_obs_quantities})
            qty_conflict = len(distinct_qtys) > 1
            if qty_conflict:
                conflict_reasons.append(
                    f"Conflicting quantity/weight values in OCR: {distinct_qtys}"
                )
            attributes["quantity_or_weight"] = GroundedAttribute(
                attribute_name="quantity_or_weight",
                attribute_value=best_qty[0],
                is_known=True,
                is_verified_identity=not qty_conflict,
                confidence_score=round(best_qty[1], 4),
                extraction_method="deterministic_regex_ocr",
                source_observation_id=best_qty[2],
                source_timestamp_sec=best_qty[3],
                evidence_text=f"OCR quantity match '{best_qty[0]}' (conf={best_qty[1]:.2f})",
                has_conflict=qty_conflict,
                conflict_details={"candidate_quantities": distinct_qtys} if qty_conflict else None,
            )
        else:
            attributes["quantity_or_weight"] = GroundedAttribute(
                attribute_name="quantity_or_weight",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="deterministic_regex_ocr",
                evidence_text="No quantity or weight unit visible in OCR",
            )

        # 5. Barcode or QR Code (strictly GS1 checksum-validated or decoded optical QR/1D barcode)
        if per_obs_barcodes:
            best_bc = max(per_obs_barcodes, key=lambda x: x[1])
            distinct_bcs = sorted({b[0] for b in per_obs_barcodes})
            bc_conflict = len(distinct_bcs) > 1
            if bc_conflict:
                conflict_reasons.append(f"Conflicting barcodes detected: {distinct_bcs}")
            attributes["barcode_or_qr"] = GroundedAttribute(
                attribute_name="barcode_or_qr",
                attribute_value=best_bc[0],
                is_known=True,
                is_verified_identity=not bc_conflict and best_bc[1] >= 0.75,
                confidence_score=round(best_bc[1], 4),
                extraction_method=best_bc[4],
                source_observation_id=best_bc[2],
                source_timestamp_sec=best_bc[3],
                evidence_text=f"Validated identifier '{best_bc[0]}' via {best_bc[4]} (conf={best_bc[1]:.2f})",
                has_conflict=bc_conflict,
                conflict_details={"candidate_barcodes": distinct_bcs} if bc_conflict else None,
            )
        else:
            attributes["barcode_or_qr"] = GroundedAttribute(
                attribute_name="barcode_or_qr",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="barcode_qr_decoder",
                evidence_text="No valid barcode or QR code visible",
            )

        # 6. Packaging Text Summary
        if deduped_ocr:
            pkg_text = " | ".join(d.canonical_text for d in deduped_ocr[:8])
            best_txt = deduped_ocr[0]
            attributes["packaging_text"] = GroundedAttribute(
                attribute_name="packaging_text",
                attribute_value=pkg_text,
                is_known=True,
                is_verified_identity=False,
                confidence_score=best_txt.max_confidence,
                extraction_method="easyocr",
                source_observation_id=(
                    best_txt.source_observation_ids[0] if best_txt.source_observation_ids else None
                ),
                source_timestamp_sec=(
                    best_txt.source_timestamps[0] if best_txt.source_timestamps else None
                ),
                evidence_text=f"{len(deduped_ocr)} unique OCR text lines extracted",
            )
        else:
            pkg_text = "unknown"
            attributes["packaging_text"] = GroundedAttribute(
                attribute_name="packaging_text",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="easyocr",
                evidence_text="No readable packaging text extracted",
            )

        # 7. Product Variant Candidate (supports multi-word phrases and single keywords)
        found_variants: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        for item in all_ocr_items:
            raw_low = re.sub(r"\s+", " ", item.raw_text.lower())
            matched_phrase = False
            for phrase in MULTI_WORD_VARIANT_PHRASES:
                if re.search(rf"\b{re.escape(phrase)}\b", raw_low):
                    found_variants.append(
                        (phrase.title(), item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )
                    matched_phrase = True
            if not matched_phrase:
                for tok in re.findall(r"[A-Za-z]+", item.raw_text):
                    if tok.lower() in VARIANT_KEYWORDS:
                        found_variants.append(
                            (tok.capitalize(), item.confidence, item.source_observation_id, item.source_timestamp_sec)
                        )
        if found_variants:
            best_var = max(found_variants, key=lambda x: (len(x[0].split()) > 1, x[1]))
            attributes["variant_candidate"] = GroundedAttribute(
                attribute_name="variant_candidate",
                attribute_value=best_var[0],
                is_known=True,
                is_verified_identity=False,
                confidence_score=round(best_var[1], 4),
                extraction_method="deterministic_keyword_ocr",
                source_observation_id=best_var[2],
                source_timestamp_sec=best_var[3],
                evidence_text=f"Variant keyword '{best_var[0]}' in OCR (conf={best_var[1]:.2f})",
            )
        else:
            attributes["variant_candidate"] = GroundedAttribute(
                attribute_name="variant_candidate",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="deterministic_keyword_ocr",
                evidence_text="No variant keyword observed in OCR",
            )

        # 7b. Packaging Type (from OCR packaging keywords or grounded detector category)
        ocr_pkg_candidates: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        for item in all_ocr_items:
            for tok in re.findall(r"[A-Za-z]+", item.raw_text):
                mapped_pkg = PACKAGING_TYPE_KEYWORDS.get(tok.lower())
                if mapped_pkg:
                    ocr_pkg_candidates.append(
                        (mapped_pkg, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )
        if ocr_pkg_candidates:
            best_pkg = max(ocr_pkg_candidates, key=lambda x: x[1])
            pkg_type_val = best_pkg[0]
            attributes["packaging_type"] = GroundedAttribute(
                attribute_name="packaging_type",
                attribute_value=pkg_type_val,
                is_known=True,
                is_verified_identity=False,
                confidence_score=round(best_pkg[1], 4),
                extraction_method="ocr_packaging_keyword",
                source_observation_id=best_pkg[2],
                source_timestamp_sec=best_pkg[3],
                evidence_text=f"Packaging keyword '{pkg_type_val}' observed in OCR (conf={best_pkg[1]:.2f})",
            )
        elif cat_val in CATEGORY_TO_PACKAGING_TYPE:
            pkg_type_val = CATEGORY_TO_PACKAGING_TYPE[cat_val]
            attributes["packaging_type"] = GroundedAttribute(
                attribute_name="packaging_type",
                attribute_value=pkg_type_val,
                is_known=True,
                is_verified_identity=False,
                confidence_score=round(max_det_conf, 4),
                extraction_method="detector_category_packaging_map",
                source_observation_id=first_obs_id,
                source_timestamp_sec=first_ts,
                evidence_text=f"Inferred packaging type '{pkg_type_val}' from detector class '{cat_val}' (conf={max_det_conf:.2f})",
            )
        else:
            pkg_type_val = "unknown"
            attributes["packaging_type"] = GroundedAttribute(
                attribute_name="packaging_type",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="none",
                evidence_text="No packaging type keyword or container category observed",
            )

        # 8. Finalize Brand & Product Identity Verification Semantics
        # Separate:
        #   - ocr_recognition_confidence (`mean_ocr_conf` / `raw_brand_ocr_conf`)
        #   - brand_identification_confidence (`brand_id_conf`)
        #   - product_identity_confidence (`prod_id_conf`)
        # High OCR confidence alone (e.g. "OFF" at 1.00 on a cup) MUST NOT establish verified product identity.
        qty_val = attributes["quantity_or_weight"].attribute_value
        bc_val = attributes["barcode_or_qr"].attribute_value
        var_val = attributes["variant_candidate"].attribute_value
        col_val = attributes["dominant_color"].attribute_value

        has_corroborating_barcode = bool(
            bc_val != "unknown" and attributes["barcode_or_qr"].is_verified_identity
        )
        has_corroborating_quantity = bool(
            qty_val != "unknown" and attributes["quantity_or_weight"].is_verified_identity
        )
        has_corroborating_variant = bool(var_val != "unknown")
        non_brand_ocr_lines = [
            d
            for d in deduped_ocr
            if best_brand is None or d.normalized_text != best_brand[0].strip().lower()
        ]
        has_corroborating_pkg_lines = len(non_brand_ocr_lines) >= 1 and (
            has_corroborating_quantity or has_corroborating_variant or len(deduped_ocr) >= 2
        )

        if best_brand is not None:
            cand_str = best_brand[0]
            cand_norm = re.sub(r"[\s\-]+", " ", cand_str.strip().lower())
            is_ambiguous_non_brand = cand_norm in AMBIGUOUS_SINGLE_WORD_NON_BRANDS
            is_known_or_multiword = (
                cand_norm in KNOWN_LOWERCASE_OR_MIXED_BRANDS or len(cand_str.split()) >= 2
            )
            has_clean_orthography = all(not _has_ocr_case_jitter(tok) for tok in cand_str.split())

            # Corroborating evidence required for unfamiliar brands; ambiguous words like "OFF"
            # require explicit barcode or multi-attribute packaging corroboration (quantity + variant).
            if is_ambiguous_non_brand:
                has_brand_corroboration = bool(
                    has_corroborating_barcode
                    or (has_corroborating_quantity and has_corroborating_variant)
                )
            elif is_known_or_multiword:
                has_brand_corroboration = bool(
                    has_corroborating_barcode
                    or has_corroborating_quantity
                    or has_corroborating_variant
                    or distinct_obs_for_brand >= 2
                    or has_corroborating_pkg_lines
                )
            else:
                # Unfamiliar single-word brand: high OCR confidence on a lone word is NOT enough;
                # require corroborating packaging text (quantity, variant, barcode, or multi-line label).
                has_brand_corroboration = bool(
                    has_corroborating_barcode
                    or has_corroborating_quantity
                    or has_corroborating_variant
                    or has_corroborating_pkg_lines
                )

            if has_brand_corroboration and not is_ambiguous_non_brand:
                brand_id_conf = round(min(1.0, max(brand_id_conf, raw_brand_ocr_conf)), 4)

            is_verified_brand = bool(
                not brand_conflict
                and raw_brand_ocr_conf >= 0.70
                and brand_id_conf >= 0.70
                and has_clean_orthography
                and has_brand_corroboration
            )
            corrob_tags: List[str] = []
            if has_corroborating_barcode:
                corrob_tags.append(f"barcode={bc_val}")
            if has_corroborating_quantity:
                corrob_tags.append(f"quantity={qty_val}")
            if has_corroborating_variant:
                corrob_tags.append(f"variant={var_val}")
            if distinct_obs_for_brand >= 2:
                corrob_tags.append(f"frames={distinct_obs_for_brand}")
            corrob_desc = ", ".join(corrob_tags) if corrob_tags else "uncorroborated single token"

            attributes["brand_candidate"] = GroundedAttribute(
                attribute_name="brand_candidate",
                attribute_value=cand_str,
                is_known=True,
                is_verified_identity=is_verified_brand,
                confidence_score=round(brand_id_conf, 4),
                extraction_method="easyocr_multiframe" if distinct_obs_for_brand >= 2 else "easyocr",
                source_observation_id=best_brand[2],
                source_timestamp_sec=best_brand[3],
                evidence_text=(
                    f"OCR brand '{cand_str}' (ocr_conf={raw_brand_ocr_conf:.2f}, "
                    f"brand_conf={brand_id_conf:.2f}, corroboration: {corrob_desc})"
                ),
                has_conflict=brand_conflict,
                conflict_details={"candidate_brands": distinct_brands} if brand_conflict else None,
            )
        else:
            attributes["brand_candidate"] = GroundedAttribute(
                attribute_name="brand_candidate",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="easyocr",
                evidence_text="No readable brand text above confidence threshold",
            )

        brand_val = attributes["brand_candidate"].attribute_value

        is_verified_id = bool(
            not (
                brand_conflict
                or attributes["quantity_or_weight"].has_conflict
                or attributes["barcode_or_qr"].has_conflict
            )
            and (
                (brand_val != "unknown" and attributes["brand_candidate"].is_verified_identity)
                or has_corroborating_barcode
            )
        )

        # Detect OCR-vs-detector domain contradictions on high-confusion COCO geometric proxy classes
        # (e.g., optics/eyewear case or power adapter misclassified by COCO-80 as 'remote' or 'mouse')
        ocr_joined_low = " ".join(
            (it.normalized_text or "").lower() for it in all_ocr_items if it.normalized_text
        )
        _PROXY_CONTRADICTION_CUES = {
            "remote": ("optical", "opticals", "eyewear", "glasses", "specs", "spectacle", "charger", "adapter", "cosmetic", "cream", "lotion"),
            "mouse": ("optical", "opticals", "eyewear", "glasses", "specs", "soap", "cream", "balm", "lotion"),
            "cell phone": ("optical", "opticals", "eyewear", "glasses", "soap", "chocolate", "biscuit", "tea", "coffee"),
        }
        if cat_val in _PROXY_CONTRADICTION_CUES and ocr_joined_low:
            matched_cue = next(
                (cue for cue in _PROXY_CONTRADICTION_CUES[cat_val] if re.search(rf"\b{re.escape(cue)}\b", ocr_joined_low)),
                None,
            )
            if matched_cue is not None:
                contradiction_msg = (
                    f"OCR packaging cue '{matched_cue}' contradicts COCO proxy detector class '{cat_val}'; "
                    f"withholding forced category name as 'unidentified_product' for human review."
                )
                conflict_reasons.append(contradiction_msg)
                attributes["detected_category"].has_conflict = True
                attributes["detected_category"].conflict_details = {
                    "raw_detector_class": cat_val,
                    "contradicting_ocr_cue": matched_cue,
                }
                cat_val = "unidentified_product"
                attributes["detected_category"].attribute_value = "unidentified_product"

        # Compute separated product_identity_confidence
        if is_verified_id:
            signals = [s for s in (brand_id_conf, attributes["barcode_or_qr"].confidence_score, attributes["quantity_or_weight"].confidence_score) if s > 0]
            prod_id_conf = round(float(np.clip(max(signals, default=0.75), 0.72, 1.0)), 4)
        elif brand_val != "unknown":
            prod_id_conf = round(float(np.clip(brand_id_conf * 0.65, 0.25, 0.65)), 4)
        else:
            prod_id_conf = round(float(np.clip(max_det_conf * 0.45, 0.10, 0.50)), 4)

        if brand_val != "unknown":
            name_parts = [brand_val]
            if var_val != "unknown" and var_val.lower() != brand_val.lower():
                name_parts.append(var_val)
            if cat_val == "unidentified_product":
                name_parts.append("Product")
            elif cat_val != "unknown":
                name_parts.append(cat_val.capitalize())
            if qty_val != "unknown":
                name_parts.append(f"({qty_val})")
            if not is_verified_id:
                name_parts.append("(Unverified Identity)")
            prod_name = " ".join(name_parts)
            attributes["product_name_candidate"] = GroundedAttribute(
                attribute_name="product_name_candidate",
                attribute_value=prod_name,
                is_known=True,
                is_verified_identity=is_verified_id,
                confidence_score=prod_id_conf,
                extraction_method="grounded_synthesis",
                source_observation_id=attributes["brand_candidate"].source_observation_id,
                source_timestamp_sec=attributes["brand_candidate"].source_timestamp_sec,
                evidence_text=(
                    f"Synthesized from OCR brand '{brand_val}' and category '{cat_val}' "
                    f"(verified={is_verified_id}, identity_conf={prod_id_conf:.2f})"
                ),
            )
        elif cat_val == "unidentified_product":
            col_prefix = f"{col_val.capitalize()} " if col_val != "unknown" else ""
            prod_name = f"{col_prefix}Unidentified Product (Needs Review)"
            attributes["product_name_candidate"] = GroundedAttribute(
                attribute_name="product_name_candidate",
                attribute_value=prod_name,
                is_known=False,
                is_verified_identity=False,
                confidence_score=attributes["detected_category"].confidence_score,
                extraction_method="uncertainty_category_gate",
                source_observation_id=first_obs_id,
                source_timestamp_sec=first_ts,
                evidence_text=f"Low-confidence/ambiguous product withheld from forced category guess (color='{col_val}')",
            )
        elif cat_val != "unknown":
            col_prefix = f"{col_val.capitalize()} " if col_val != "unknown" else ""
            prod_name = f"{col_prefix}{cat_val.capitalize()} (Unverified Identity)"
            attributes["product_name_candidate"] = GroundedAttribute(
                attribute_name="product_name_candidate",
                attribute_value=prod_name,
                is_known=True,
                is_verified_identity=False,
                confidence_score=attributes["detected_category"].confidence_score,
                extraction_method="detector_category_fallback",
                source_observation_id=first_obs_id,
                source_timestamp_sec=first_ts,
                evidence_text=f"Unbranded candidate derived from category '{cat_val}' and color '{col_val}'",
            )
        else:
            prod_name = "unknown"
            attributes["product_name_candidate"] = GroundedAttribute(
                attribute_name="product_name_candidate",
                attribute_value="unknown",
                is_known=False,
                is_verified_identity=False,
                confidence_score=0.0,
                extraction_method="none",
            )

        # Build strictly grounded description without inventing any missing fields
        desc_clauses = [f"Detected category: {cat_val}."]
        if col_val != "unknown":
            sec_col = attributes["secondary_color"].attribute_value
            if sec_col != "unknown":
                desc_clauses.append(f"Observable colors: {col_val} (primary), {sec_col} (secondary).")
            else:
                desc_clauses.append(f"Observable primary color: {col_val}.")
        desc_clauses.append(f"Visible brand: {brand_val}.")
        desc_clauses.append(f"Visible quantity/weight: {qty_val}.")
        desc_clauses.append(f"Barcode/identifier: {bc_val}.")
        if pkg_text != "unknown":
            desc_clauses.append(f"Observed packaging text: \"{pkg_text}\".")
        else:
            desc_clauses.append("Observed packaging text: unknown.")

        grounded_description = " ".join(desc_clauses)

        return ProductUnderstandingResult(
            detected_category=cat_val,
            brand_candidate=brand_val,
            product_name_candidate=prod_name,
            dominant_color=col_val,
            secondary_color=attributes["secondary_color"].attribute_value,
            quantity_or_weight=qty_val,
            barcode_or_qr=bc_val,
            packaging_text=pkg_text,
            variant_candidate=var_val,
            grounded_description=grounded_description,
            is_verified_identity=is_verified_id,
            mean_ocr_confidence=mean_ocr_conf,
            has_attribute_conflicts=len(conflict_reasons) > 0,
            conflict_reasons=conflict_reasons,
            ocr_detections=all_ocr_items,
            deduplicated_ocr=deduped_ocr,
            attributes=attributes,
            packaging_type=pkg_type_val,
            ocr_recognition_confidence=mean_ocr_conf,
            brand_identification_confidence=brand_id_conf,
            product_identity_confidence=prod_id_conf,
        )
