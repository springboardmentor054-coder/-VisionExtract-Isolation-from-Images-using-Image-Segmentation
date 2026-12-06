"""
Offline Visual Product Recognition Engine (`visual_recognizer.py`) using OpenAI CLIP ViT-B/32.

Purpose:
- Resolve `unidentified_product` / `UNCERTAIN_PROXY` tracks and high-confusion COCO proxy
  predictions (`remote`, `mouse`, `cell phone`, `book`) beyond the fixed COCO-80 class set.
- Operates strictly offline once `checkpoints/clip/ViT-B-32.pt` is cached locally.
- Defaults to CPU execution (`0 MB` extra GPU VRAM) to avoid contention with YOLO11/SAM 2.1/Ollama
  on 6 GB GPUs; optional CUDA execution is serialized via `gpu_execution_lock`.
- Never forces the closest candidate to become the final identity: includes a none-of-the-above
  distractor (`unidentified object`) and requires calibrated similarity + margin thresholds.
- Never sets `is_verified_identity=True` or invents brand/model/SKU from visual category similarity.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from backend.app.config import settings
from backend.app.services.gpu_coordinator import gpu_execution_lock, release_cuda_cache_safely

logger = logging.getLogger(__name__)

# COCO detector proxy classes that frequently absorb out-of-vocabulary small retail objects
HIGH_CONFUSION_PROXY_CLASSES = frozenset({"remote", "mouse", "cell phone", "book"})

# Mapping from COCO proxy class names to their corresponding CLIP taxonomy label
DETECTOR_CLASS_TO_TAXONOMY_LABEL: Dict[str, str] = {
    "remote": "remote control",
    "mouse": "computer mouse",
    "cell phone": "smartphone",
}

# Prompt templates for zero-shot text ensembling
CLIP_PROMPT_TEMPLATES: Tuple[str, ...] = (
    "a close-up product photo of a {}",
    "an isolated e-commerce product image of a {}",
    "a retail photo of a {}",
)

# Curated candidate taxonomy with visually distinguishing descriptions to reduce
# sibling confusion (eyewear case vs accessory box/phone case, remote vs power adapter)
# plus an explicit none-of-the-above distractor.
DEFAULT_CANDIDATE_TAXONOMY: Dict[str, Tuple[str, ...]] = {
    "eyewear case": (
        "eyewear case",
        "hard shell eyeglasses case",
        "spectacles storage box",
    ),
    "optical accessories": (
        "optical accessories kit with lens cloth",
        "eyeglass cleaning accessories pouch",
    ),
    "remote control": (
        "TV remote control with rows of buttons",
        "handheld television remote control",
    ),
    "smartphone": (
        "smartphone with touchscreen display",
        "mobile cell phone with screen",
        "smartphone in protective phone case",
    ),
    "power adapter": (
        "laptop power adapter brick",
        "AC power supply adapter",
    ),
    "phone charger": (
        "USB wall charger plug for phone",
        "compact smartphone charger plug",
    ),
    "electronic accessory box": (
        "printed cardboard retail packaging box for electronics",
        "sealed gadget accessory carton box",
    ),
    "computer mouse": (
        "computer mouse with scroll wheel and buttons",
        "wireless optical PC mouse",
    ),
    "unidentified object": (
        "unidentified generic object",
        "blurry cropped background fragment",
        "unknown miscellaneous household item",
    ),
}

# Semantically related sibling labels whose mutual closeness should not veto a clear domain win
SIBLING_LABEL_GROUPS: Tuple[frozenset, ...] = (
    frozenset({"eyewear case", "optical accessories"}),
    frozenset({"power adapter", "phone charger"}),
)

NONE_OF_THE_ABOVE_LABEL = "unidentified object"
NEUTRAL_RGBA_BG_RGB: Tuple[int, int, int] = (128, 128, 128)


@dataclass
class VisualRecognitionResult:
    available: bool
    accepted_category: Optional[str]
    top1_label: str
    top1_similarity: float
    margin_top1_top2: float
    effective_margin: float
    margin_vs_detector_class: Optional[float]
    frame_consistency: float
    frames_evaluated: int
    top_candidates: List[Dict[str, Any]] = field(default_factory=list)
    per_frame_top1: List[Dict[str, Any]] = field(default_factory=list)
    model_name: str = "openai_clip_vit_b32"
    device: str = "cpu"
    latency_ms: float = 0.0
    uncertainty_reason: Optional[str] = None

    def to_evidence_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "device": self.device,
            "accepted_category": self.accepted_category,
            "top1_label": self.top1_label,
            "top1_similarity": round(float(self.top1_similarity), 4),
            "margin_top1_top2": round(float(self.margin_top1_top2), 4),
            "effective_margin": round(float(self.effective_margin), 4),
            "margin_vs_detector_class": (
                round(float(self.margin_vs_detector_class), 4)
                if self.margin_vs_detector_class is not None
                else None
            ),
            "frame_consistency": round(float(self.frame_consistency), 4),
            "frames_evaluated": int(self.frames_evaluated),
            "top3_candidates": self.top_candidates[:3],
            "latency_ms": round(float(self.latency_ms), 2),
            "uncertainty_reason": self.uncertainty_reason,
        }


def _are_sibling_labels(label_a: str, label_b: str) -> bool:
    for group in SIBLING_LABEL_GROUPS:
        if label_a in group and label_b in group:
            return True
    return False


def _load_image_for_clip(path: Path) -> Optional[Image.Image]:
    """
    Load an RGBA cutout or RGB crop as a PIL RGB image.
    RGBA cutouts are alpha-composited onto a neutral mid-gray `(128, 128, 128)` canvas
    to avoid white/black background bias and remove surrounding clutter.
    """
    try:
        with Image.open(path) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                canvas = Image.new("RGBA", rgba.size, (*NEUTRAL_RGBA_BG_RGB, 255))
                composited = Image.alpha_composite(canvas, rgba)
                return composited.convert("RGB")
            return im.convert("RGB")
    except Exception as exc:
        logger.warning("VisualProductRecognizer failed to load image %s: %s", path, exc)
        return None


class VisualProductRecognizer:
    """
    Local offline OpenAI CLIP ViT-B/32 visual product recognizer with multi-template
    prompt ensembling, RGBA cutout compositing, and conservative uncertainty gating.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        device: Optional[str] = None,
        min_similarity: Optional[float] = None,
        min_margin: Optional[float] = None,
        taxonomy: Optional[Dict[str, Sequence[str]]] = None,
        allow_download: bool = False,
    ):
        self.model_name = model_name or settings.clip_model_name
        self.cache_dir = Path(cache_dir or settings.clip_cache_dir)
        requested_device = (device or settings.clip_device or "cpu").strip().lower()
        if requested_device == "cuda" and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = requested_device
        self.min_similarity = float(
            settings.clip_min_similarity if min_similarity is None else min_similarity
        )
        self.min_margin = float(
            settings.clip_min_margin if min_margin is None else min_margin
        )
        self.taxonomy: Dict[str, Tuple[str, ...]] = {
            k: tuple(v) for k, v in (taxonomy or DEFAULT_CANDIDATE_TAXONOMY).items()
        }
        self.allow_download = allow_download

        self._load_lock = threading.Lock()
        self._model = None
        self._preprocess = None
        self._labels: List[str] = list(self.taxonomy.keys())
        self._text_features: Optional[torch.Tensor] = None
        self._load_attempted: bool = False
        self._load_error: Optional[str] = None

    @property
    def expected_checkpoint_path(self) -> Path:
        filename = self.model_name.replace("/", "-") + ".pt"
        return self.cache_dir / filename

    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._model is not None and self._text_features is not None

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        with self._load_lock:
            if self._load_attempted:
                return
            self._load_attempted = True
            ckpt_path = self.expected_checkpoint_path
            if not self.allow_download and not ckpt_path.exists():
                self._load_error = (
                    f"CLIP checkpoint not cached locally at {ckpt_path} (offline mode)."
                )
                logger.warning(self._load_error)
                return

            try:
                import clip  # type: ignore
            except ImportError as exc:
                self._load_error = f"clip package not installed: {exc}"
                logger.warning(self._load_error)
                return

            t0 = time.perf_counter()
            try:
                if self.device == "cuda":
                    with gpu_execution_lock(operation="clip_model_load"):
                        model, preprocess = clip.load(
                            self.model_name,
                            device=self.device,
                            download_root=str(self.cache_dir),
                        )
                        model.eval()
                        text_feats = self._encode_taxonomy_texts(clip, model)
                else:
                    model, preprocess = clip.load(
                        self.model_name,
                        device="cpu",
                        download_root=str(self.cache_dir),
                    )
                    model.eval()
                    text_feats = self._encode_taxonomy_texts(clip, model)

                self._model = model
                self._preprocess = preprocess
                self._text_features = text_feats
                logger.info(
                    "Loaded offline CLIP %s on %s in %.1f ms (cached at %s)",
                    self.model_name,
                    self.device,
                    (time.perf_counter() - t0) * 1000.0,
                    ckpt_path,
                )
            except Exception as exc:
                self._load_error = f"Failed to load CLIP {self.model_name}: {exc}"
                logger.warning(self._load_error)
                self._model = None
                self._preprocess = None
                self._text_features = None

    def _encode_taxonomy_texts(self, clip_module: Any, model: Any) -> torch.Tensor:
        """
        Precompute L2-normalized ensembled text embeddings for each taxonomy label.
        """
        per_label_embeddings: List[torch.Tensor] = []
        with torch.no_grad():
            for label in self._labels:
                aliases = self.taxonomy[label]
                prompts = [
                    tpl.format(alias)
                    for alias in aliases
                    for tpl in CLIP_PROMPT_TEMPLATES
                ]
                tokens = clip_module.tokenize(prompts).to(self.device)
                feats = model.encode_text(tokens).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                mean_feat = feats.mean(dim=0, keepdim=True)
                mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                per_label_embeddings.append(mean_feat)
        return torch.cat(per_label_embeddings, dim=0)

    def recognize_product_crops(
        self,
        image_paths: Sequence[str],
        raw_detector_class: Optional[str] = None,
        raw_detector_confidence: Optional[float] = None,
        ocr_tokens: Optional[Sequence[str]] = None,
    ) -> VisualRecognitionResult:
        """
        Classify one or more representative product cutouts/crops using multi-frame CLIP
        embedding averaging and conservative similarity/margin gating.
        """
        t0 = time.perf_counter()
        self._ensure_loaded()
        if self._model is None or self._preprocess is None or self._text_features is None:
            return VisualRecognitionResult(
                available=False,
                accepted_category=None,
                top1_label=NONE_OF_THE_ABOVE_LABEL,
                top1_similarity=0.0,
                margin_top1_top2=0.0,
                effective_margin=0.0,
                margin_vs_detector_class=None,
                frame_consistency=0.0,
                frames_evaluated=0,
                top_candidates=[],
                device=self.device,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                uncertainty_reason=self._load_error or "clip_model_unavailable",
            )

        pil_images: List[Tuple[str, Image.Image]] = []
        seen_paths = set()
        for raw_p in image_paths:
            if not raw_p:
                continue
            p = Path(raw_p)
            p_key = str(p)
            if p_key in seen_paths or not p.exists():
                continue
            seen_paths.add(p_key)
            im = _load_image_for_clip(p)
            if im is not None:
                pil_images.append((p.name, im))

        if not pil_images:
            return VisualRecognitionResult(
                available=True,
                accepted_category=None,
                top1_label=NONE_OF_THE_ABOVE_LABEL,
                top1_similarity=0.0,
                margin_top1_top2=0.0,
                effective_margin=0.0,
                margin_vs_detector_class=None,
                frame_consistency=0.0,
                frames_evaluated=0,
                top_candidates=[],
                device=self.device,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                uncertainty_reason="no_valid_representative_images",
            )

        def _run_forward() -> Tuple[np.ndarray, np.ndarray]:
            batch = torch.stack([self._preprocess(im) for _, im in pil_images]).to(self.device)
            with torch.no_grad():
                img_feats = self._model.encode_image(batch).float()
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                per_frame_sims = (img_feats @ self._text_features.T).cpu().numpy()

                fused_feat = img_feats.mean(dim=0, keepdim=True)
                fused_feat = fused_feat / fused_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                fused_sims = (fused_feat @ self._text_features.T).squeeze(0).cpu().numpy()
            return per_frame_sims, fused_sims

        if self.device == "cuda":
            with gpu_execution_lock(operation="clip_visual_recognition"):
                per_frame_sims, fused_sims = _run_forward()
            release_cuda_cache_safely()
        else:
            per_frame_sims, fused_sims = _run_forward()

        ranked_indices = np.argsort(-fused_sims)
        ranked_candidates = [
            {
                "label": self._labels[int(idx)],
                "similarity": round(float(fused_sims[int(idx)]), 4),
            }
            for idx in ranked_indices
        ]

        top1_label = ranked_candidates[0]["label"]
        top1_sim = float(fused_sims[int(ranked_indices[0])])
        top2_sim = (
            float(fused_sims[int(ranked_indices[1])]) if len(ranked_indices) > 1 else 0.0
        )
        raw_margin = top1_sim - top2_sim

        # Compute margin against the strongest non-sibling competing class
        competing_sim = 0.0
        for idx in ranked_indices[1:]:
            cand_label = self._labels[int(idx)]
            if not _are_sibling_labels(top1_label, cand_label):
                competing_sim = float(fused_sims[int(idx)])
                break
        effective_margin = top1_sim - competing_sim

        # Margin relative to the raw COCO detector class (if present in taxonomy)
        margin_vs_det: Optional[float] = None
        det_norm = (raw_detector_class or "").strip().lower()
        mapped_det_label = DETECTOR_CLASS_TO_TAXONOMY_LABEL.get(det_norm)
        if mapped_det_label and mapped_det_label in self._labels:
            det_idx = self._labels.index(mapped_det_label)
            margin_vs_det = top1_sim - float(fused_sims[det_idx])

        # Per-frame top-1 agreement
        per_frame_top1: List[Dict[str, Any]] = []
        matching_frames = 0
        for (fname, _), f_sims in zip(pil_images, per_frame_sims):
            f_top_idx = int(np.argmax(f_sims))
            f_label = self._labels[f_top_idx]
            f_sim = float(f_sims[f_top_idx])
            if f_label == top1_label or _are_sibling_labels(f_label, top1_label):
                matching_frames += 1
            per_frame_top1.append(
                {
                    "image": fname,
                    "top1_label": f_label,
                    "similarity": round(f_sim, 4),
                }
            )
        frame_consistency = float(matching_frames) / float(len(pil_images))

        # Apply conservative acceptance thresholds (never force closest candidate)
        accepted_category: Optional[str] = None
        uncertainty_reason: Optional[str] = None

        if top1_label == NONE_OF_THE_ABOVE_LABEL:
            uncertainty_reason = (
                f"CLIP top-1 is '{NONE_OF_THE_ABOVE_LABEL}' ({top1_sim:.3f}); "
                "object remains unidentified."
            )
        elif top1_sim < self.min_similarity:
            uncertainty_reason = (
                f"CLIP top-1 '{top1_label}' similarity {top1_sim:.3f} < threshold "
                f"{self.min_similarity:.3f}."
            )
        elif effective_margin < self.min_margin:
            uncertainty_reason = (
                f"CLIP top-1 '{top1_label}' margin {effective_margin:.4f} < threshold "
                f"{self.min_margin:.4f} (ambiguous against competing categories)."
            )
        else:
            accepted_category = top1_label

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VisualRecognitionResult(
            available=True,
            accepted_category=accepted_category,
            top1_label=top1_label,
            top1_similarity=top1_sim,
            margin_top1_top2=raw_margin,
            effective_margin=effective_margin,
            margin_vs_detector_class=margin_vs_det,
            frame_consistency=frame_consistency,
            frames_evaluated=len(pil_images),
            top_candidates=ranked_candidates[:5],
            per_frame_top1=per_frame_top1,
            model_name=f"openai_clip_{self.model_name.lower().replace('/', '_').replace('-', '_')}",
            device=self.device,
            latency_ms=latency_ms,
            uncertainty_reason=uncertainty_reason,
        )


_GLOBAL_RECOGNIZER_LOCK = threading.Lock()
_GLOBAL_RECOGNIZER: Optional[VisualProductRecognizer] = None


def get_visual_product_recognizer() -> VisualProductRecognizer:
    """Return a lazily-initialized process-wide VisualProductRecognizer singleton."""
    global _GLOBAL_RECOGNIZER
    if _GLOBAL_RECOGNIZER is None:
        with _GLOBAL_RECOGNIZER_LOCK:
            if _GLOBAL_RECOGNIZER is None:
                _GLOBAL_RECOGNIZER = VisualProductRecognizer()
    return _GLOBAL_RECOGNIZER
