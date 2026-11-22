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
from typing import Any, Dict, List, Optional, Tuple, Union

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
    r"\b(\d+(?:\.\d+)?\s*(?:ml|l|fl\.?\s*oz|oz|g|kg|mg|lb|lbs|pack|pcs|ct|count))\b",
    re.IGNORECASE,
)

EAN_UPC_REGEX = re.compile(r"\b(\d{8}|\d{12}|\d{13})\b")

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


def _has_ocr_case_jitter(token: str) -> bool:
    """
    Detect internal OCR capitalization jitter typical of corrupted glyph recognition
    (e.g. 'GiRINDA', 'GiRINda', 'TaeM') where lowercase characters are followed by
    uppercase characters or uppercase blocks appear after lowercase runs.
    Valid packaging brand typography is either ALL-UPPERCASE ('APEX', 'VERDE', 'OFF')
    or clean TitleCase ('Mirinda').
    """
    alpha = "".join(ch for ch in token if ch.isalpha())
    if len(alpha) < 3:
        return True
    if alpha.isupper() or alpha.istitle():
        return False
    return True


def _is_plausible_brand_token(
    token: str,
    all_observed_alpha_tokens: Optional[List[str]] = None,
) -> bool:
    """
    Return True only if `token` is a complete, plausible brand word rather than a
    lowercase fragment, common English suffix shard, generic packaging descriptor,
    or case-jittered OCR corruption.
    """
    cleaned = token.strip("-'")
    if len(cleaned) < 3:
        return False
    low = cleaned.lower()
    if (
        low in GENERIC_PACKAGING_STOPWORDS
        or low in VARIANT_KEYWORDS
        or low in OCR_SUFFIX_FRAGMENTS
        or QUANTITY_REGEX.fullmatch(cleaned)
    ):
        return False
    # Reject all-lowercase tokens (e.g. 'ling', 'buuds', 'aniea', 'sparkl') and case-jittered OCR garbles
    if cleaned[0].islower() or _has_ocr_case_jitter(cleaned):
        return False
    # Reject short prefix/suffix fragments of longer words detected on the same product
    if all_observed_alpha_tokens and len(low) <= 5:
        for other in all_observed_alpha_tokens:
            other_low = other.lower()
            if len(other_low) >= len(low) + 2 and (
                other_low.startswith(low) or other_low.endswith(low)
            ):
                return False
    return True


@dataclass
class OCRDetectionItem:
    raw_text: str
    normalized_text: str
    confidence: float
    bbox_polygon: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    source_observation_id: Optional[int] = None
    source_timestamp_sec: Optional[float] = None
    is_barcode: bool = False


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
        self._palette_lab = self._build_palette_lab()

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
        Upscale small crops (< 280px min dim by 2x bicubic) and optionally apply LAB CLAHE
        so EasyOCR resolves small curved packaging typography. Returns (processed_bgr, scale_factor).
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
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return enhanced, scale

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
                    )
                )
        except Exception as qr_err:
            logger.debug(f"QR detection skipped: {qr_err}")

        # 2. Run EasyOCR: dual 0-deg pass (raw + CLAHE upscaled) with conditional 90/270 rotation fallback
        try:
            v3_ocr = bool(settings.enable_v3_reconciliation)
            raw_up_bgr, raw_scale = self._preprocess_crop_for_ocr(img_bgr, apply_clahe=False)
            clahe_bgr, clahe_scale = self._preprocess_crop_for_ocr(img_bgr, apply_clahe=True)

            merged_raw: List[Tuple[Any, str, float, float]] = []

            def _collect(res_list: Any, sc: float, min_c: float, rot_box: bool = False) -> int:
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
                    box_use = (
                        [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
                        if rot_box
                        else bbox
                    )
                    merged_raw.append((box_use, raw_s, conf_f, 1.0 if rot_box else sc))
                    added += 1
                return added

            if v3_ocr:
                _collect(self.reader.readtext(raw_up_bgr, detail=1, paragraph=False), raw_scale, self.min_ocr_confidence)
                _collect(self.reader.readtext(clahe_bgr, detail=1, paragraph=False), clahe_scale, self.min_ocr_confidence)
                if not merged_raw:
                    rot_min_conf = max(self.min_ocr_confidence, 0.35)
                    for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                        rot_img = cv2.rotate(clahe_bgr, rot_code)
                        _collect(
                            self.reader.readtext(rot_img, detail=1, paragraph=False),
                            1.0,
                            rot_min_conf,
                            rot_box=True,
                        )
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
                _collect(res_0, clahe_scale, self.min_ocr_confidence)

            # Deduplicate identical normalized tokens from dual pass keeping highest confidence
            best_by_norm: Dict[str, Tuple[Any, str, float, float]] = {}
            for entry in merged_raw:
                norm_k = self.normalize_ocr_token(entry[1])
                prev = best_by_norm.get(norm_k)
                if prev is None or entry[2] > prev[2]:
                    best_by_norm[norm_k] = entry

            for bbox, raw_str, conf_f, scale_used in best_by_norm.values():
                norm_str = self.normalize_ocr_token(raw_str)
                scaled_poly = [
                    [round(float(pt[0]) / scale_used, 2), round(float(pt[1]) / scale_used, 2)]
                    for pt in bbox
                ]
                is_ean = bool(EAN_UPC_REGEX.fullmatch(raw_str.replace(" ", "")))
                items.append(
                    OCRDetectionItem(
                        raw_text=raw_str,
                        normalized_text=norm_str,
                        confidence=round(conf_f, 4),
                        bbox_polygon=scaled_poly,
                        source_observation_id=source_observation_id,
                        source_timestamp_sec=source_timestamp_sec,
                        is_barcode=is_ean,
                    )
                )
        except Exception as ocr_err:
            logger.warning(f"EasyOCR execution failed on observation {source_observation_id}: {ocr_err}")

        return items

    def deduplicate_ocr_items(
        self, items: List[OCRDetectionItem], similarity_threshold: float = 0.85
    ) -> List[DeduplicatedOCRText]:
        """
        Group and deduplicate repeated OCR strings across multiple observations of a product.
        """
        clusters: List[List[OCRDetectionItem]] = []
        for item in items:
            placed = False
            for cluster in clusters:
                rep_norm = cluster[0].normalized_text
                sim = SequenceMatcher(None, item.normalized_text, rep_norm).ratio()
                if sim >= similarity_threshold:
                    cluster.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append([item])

        deduped: List[DeduplicatedOCRText] = []
        for cluster in clusters:
            # Pick the highest-confidence item in the cluster as the canonical spelling
            best_item = max(cluster, key=lambda x: x.confidence)
            obs_ids = sorted(
                {x.source_observation_id for x in cluster if x.source_observation_id is not None}
            )
            timestamps = sorted(
                {x.source_timestamp_sec for x in cluster if x.source_timestamp_sec is not None}
            )
            deduped.append(
                DeduplicatedOCRText(
                    canonical_text=best_item.raw_text,
                    normalized_text=best_item.normalized_text,
                    max_confidence=round(max(x.confidence for x in cluster), 4),
                    mean_confidence=round(float(np.mean([x.confidence for x in cluster])), 4),
                    occurrence_count=len(cluster),
                    source_observation_ids=obs_ids,
                    source_timestamps=timestamps,
                    bbox_polygon=best_item.bbox_polygon,
                )
            )

        deduped.sort(key=lambda d: (d.occurrence_count, d.max_confidence), reverse=True)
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
        per_obs_barcodes: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        per_obs_colors: List[Tuple[str, float, Optional[int], Optional[float]]] = []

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

            # Inspect per-observation OCR items for brand, quantity, and barcode candidates
            for item in obs_ocr:
                if item.is_barcode:
                    per_obs_barcodes.append(
                        (item.raw_text, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )
                    continue

                qty_match = QUANTITY_REGEX.search(item.raw_text)
                if qty_match:
                    qty_val = re.sub(r"\s+", "", qty_match.group(1)).lower()
                    per_obs_quantities.append(
                        (qty_val, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )

                ean_match = EAN_UPC_REGEX.search(item.raw_text.replace(" ", ""))
                if ean_match:
                    per_obs_barcodes.append(
                        (ean_match.group(1), item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )

                # Brand candidate heuristics: complete brand token >= 3 chars, valid brand casing,
                # not a generic descriptor/variant/unit/suffix fragment, conf >= brand_min_confidence
                words = [
                    w.strip("-'")
                    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-']{2,}", item.raw_text)
                    if _is_plausible_brand_token(w)
                ]
                if words and item.confidence >= self.brand_min_confidence:
                    cand_brand = words[0].strip()
                    per_obs_brands.append(
                        (cand_brand, item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )

        # Post-filter any short candidate brand that is a prefix/suffix fragment of a longer observed word
        all_alpha_words = [
            w.strip("-'")
            for item in all_ocr_items
            for w in re.findall(r"[A-Za-z]{3,}", item.raw_text)
        ]
        per_obs_brands = [
            b for b in per_obs_brands if _is_plausible_brand_token(b[0], all_alpha_words)
        ]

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

        # 3. Brand Candidate
        if per_obs_brands:
            best_brand = max(per_obs_brands, key=lambda x: x[1])
            distinct_brands = sorted({b[0].lower() for b in per_obs_brands})
            # Check all distinct brand pairs across observations for conflicting candidates
            brand_conflict = False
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
            is_verified_brand = bool(
                not brand_conflict
                and best_brand[1] >= 0.70
                and _is_plausible_brand_token(best_brand[0], all_alpha_words)
            )
            attributes["brand_candidate"] = GroundedAttribute(
                attribute_name="brand_candidate",
                attribute_value=best_brand[0],
                is_known=True,
                is_verified_identity=is_verified_brand,
                confidence_score=round(best_brand[1], 4),
                extraction_method="easyocr",
                source_observation_id=best_brand[2],
                source_timestamp_sec=best_brand[3],
                evidence_text=f"OCR token '{best_brand[0]}' (conf={best_brand[1]:.2f})",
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

        # 5. Barcode or QR Code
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
                is_verified_identity=not bc_conflict,
                confidence_score=round(best_bc[1], 4),
                extraction_method="barcode_qr_decoder",
                source_observation_id=best_bc[2],
                source_timestamp_sec=best_bc[3],
                evidence_text=f"Decoded identifier '{best_bc[0]}' (conf={best_bc[1]:.2f})",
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
                evidence_text="No barcode or QR code visible",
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

        # 7. Product Variant Candidate
        found_variants: List[Tuple[str, float, Optional[int], Optional[float]]] = []
        for item in all_ocr_items:
            for tok in re.findall(r"[A-Za-z]+", item.raw_text):
                if tok.lower() in VARIANT_KEYWORDS:
                    found_variants.append(
                        (tok.capitalize(), item.confidence, item.source_observation_id, item.source_timestamp_sec)
                    )
        if found_variants:
            best_var = max(found_variants, key=lambda x: x[1])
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

        # 8. Product Name Candidate & Grounded Description
        brand_val = attributes["brand_candidate"].attribute_value
        col_val = attributes["dominant_color"].attribute_value
        var_val = attributes["variant_candidate"].attribute_value
        qty_val = attributes["quantity_or_weight"].attribute_value
        bc_val = attributes["barcode_or_qr"].attribute_value

        is_verified_id = bool(
            (brand_val != "unknown" and attributes["brand_candidate"].is_verified_identity)
            or (bc_val != "unknown" and attributes["barcode_or_qr"].is_verified_identity)
        )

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
            prod_name = " ".join(name_parts)
            attributes["product_name_candidate"] = GroundedAttribute(
                attribute_name="product_name_candidate",
                attribute_value=prod_name,
                is_known=True,
                is_verified_identity=is_verified_id,
                confidence_score=attributes["brand_candidate"].confidence_score,
                extraction_method="grounded_synthesis",
                source_observation_id=attributes["brand_candidate"].source_observation_id,
                source_timestamp_sec=attributes["brand_candidate"].source_timestamp_sec,
                evidence_text=f"Synthesized from OCR brand '{brand_val}' and category '{cat_val}'",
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
        )
