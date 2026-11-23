"""
Reusable Video Ingestion, Validation, Metadata & Streaming Frame Sampler Service.

Capabilities:
- Supports MP4, MOV, AVI, and MKV containers where supported by OpenCV/FFmpeg codecs.
- Validates existence, non-empty size, extension, container decoding, frame readability,
  positive FPS, duration, and resolution.
- Computes streaming SHA-256 file digests without buffering large files in memory.
- Streams sampled frames via a generator (`cap.grab()` + `cap.retrieve()` on target frames)
  so full videos are never loaded into RAM.
- Guarantees OpenCV `VideoCapture` release via `try...finally` blocks.
"""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import math
import mimetypes
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Set, Union

import cv2
import numpy as np

from backend.app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

EXTENSION_MIME_MAP = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
}


class VideoValidationError(ValueError):
    """Base exception for invalid, unreadable, or unsupported video files."""


class UnsupportedVideoFormatError(VideoValidationError):
    """Raised when a file extension or container is not a supported video format."""


class CorruptVideoError(VideoValidationError):
    """Raised when a video file cannot be opened or decoded into valid frames."""


@dataclass(frozen=True)
class VideoMetadata:
    filename: str
    original_filename: str
    file_path: str
    file_size_bytes: int
    sha256_hash: str
    mime_type: str
    fps: float
    total_frames: int
    duration_sec: float
    width: int
    height: int
    codec_fourcc: str


@dataclass
class SampledFrame:
    sample_index: int
    frame_index: int
    timestamp_sec: float
    frame_bgr: np.ndarray


class BoundedFrameCache:
    """
    Bounded LRU frame cache retaining sampled video frames in memory during a job
    so downstream representative segmentation and multi-frame OCR reuse decoded frames
    without redundant `cv2.VideoCapture` passes.
    Safely accounts for variable frame dimensions via `frame_bgr.nbytes` and evicts
    least-recently-used frames when `max_bytes` would be exceeded.
    """

    def __init__(
        self,
        max_memory_mb: Optional[float] = None,
        max_bytes: Optional[int] = None,
    ):
        if max_bytes is not None:
            self.max_bytes = max(0, int(max_bytes))
        else:
            mb = float(settings.frame_cache_max_mb if max_memory_mb is None else max_memory_mb)
            self.max_bytes = max(0, int(round(mb * 1024 * 1024)))
        self._entries: "OrderedDict[int, SampledFrame]" = OrderedDict()
        self.current_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.skipped_oversized: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, frame_index: int) -> bool:
        return int(frame_index) in self._entries

    def put(
        self,
        frame_index: int,
        frame_bgr: np.ndarray,
        timestamp_sec: float = 0.0,
        sample_index: int = 0,
    ) -> bool:
        if frame_bgr is None or frame_bgr.size == 0:
            return False
        idx = int(frame_index)
        frame_bytes = int(frame_bgr.nbytes)
        if self.max_bytes <= 0 or frame_bytes > self.max_bytes:
            self.skipped_oversized += 1
            return False

        if idx in self._entries:
            prior = self._entries.pop(idx)
            self.current_bytes = max(0, self.current_bytes - int(prior.frame_bgr.nbytes))

        while self._entries and (self.current_bytes + frame_bytes > self.max_bytes):
            _, evicted = self._entries.popitem(last=False)
            self.current_bytes = max(0, self.current_bytes - int(evicted.frame_bgr.nbytes))
            self.evictions += 1

        self._entries[idx] = SampledFrame(
            sample_index=int(sample_index),
            frame_index=idx,
            timestamp_sec=float(timestamp_sec),
            frame_bgr=frame_bgr,
        )
        self.current_bytes += frame_bytes
        return True

    def get_sampled_frame(self, frame_index: int) -> Optional[SampledFrame]:
        idx = int(frame_index)
        entry = self._entries.get(idx)
        if entry is not None:
            self._entries.move_to_end(idx)
            self.hits += 1
            return entry
        self.misses += 1
        return None

    def get(self, frame_index: int) -> Optional[np.ndarray]:
        sf = self.get_sampled_frame(frame_index)
        return sf.frame_bgr if sf is not None else None

    def clear(self) -> None:
        self._entries.clear()
        self.current_bytes = 0


class VideoProcessingService:
    """
    Production service for validating product videos, extracting metadata,
    and streaming sampled frames with bounded memory usage.
    """

    def __init__(self, chunk_size_bytes: int = 1024 * 1024):
        self.chunk_size_bytes = int(chunk_size_bytes)

    def compute_sha256(self, file_path: Union[str, Path]) -> str:
        """Compute SHA-256 hex digest using chunked streaming reads."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(self.chunk_size_bytes)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    def validate_and_extract_metadata(
        self,
        file_path: Union[str, Path],
        original_filename: Optional[str] = None,
        compute_hash: bool = True,
    ) -> VideoMetadata:
        """
        Validate a video file and extract its container & stream metadata.
        Raises:
            FileNotFoundError: If the file does not exist.
            UnsupportedVideoFormatError: If the file extension is not in SUPPORTED_VIDEO_EXTENSIONS.
            CorruptVideoError: If the file is empty, cannot be opened by OpenCV, has invalid
                               dimensions/duration, or fails first-frame decoding.
        """
        path = Path(file_path).resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file does not exist: {path}")

        ext = path.suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise UnsupportedVideoFormatError(
                f"Unsupported video format '{ext}' for file '{path.name}'. "
                f"Supported formats: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )

        file_size = path.stat().st_size
        if file_size <= 0:
            raise CorruptVideoError(f"Video file is empty (0 bytes): {path}")

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise CorruptVideoError(
                    f"Failed to open video container '{path.name}'. File may be corrupt or codec unsupported."
                )

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec_chars = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip()

            # Verify actual frame decoding on the first frame
            ok, first_frame = cap.read()
            if not ok or first_frame is None or first_frame.size == 0:
                raise CorruptVideoError(
                    f"Video '{path.name}' opened, but decoding the first frame failed."
                )

            actual_h, actual_w = first_frame.shape[:2]
            width = width if width > 0 else actual_w
            height = height if height > 0 else actual_h

            if width <= 0 or height <= 0:
                raise CorruptVideoError(
                    f"Invalid video resolution ({width}x{height}) in '{path.name}'."
                )

            if fps <= 0.0 or np.isnan(fps):
                logger.warning(f"Reported FPS={fps} invalid for {path.name}; defaulting to 30.0 FPS.")
                fps = 30.0

            # If container header omitted frame count, count via fast grab()
            if total_frames <= 0:
                counted = 1
                while cap.grab():
                    counted += 1
                total_frames = counted

            duration_sec = round(float(total_frames) / float(fps), 3)
            if duration_sec <= 0.0:
                raise CorruptVideoError(
                    f"Video '{path.name}' has non-positive duration ({duration_sec}s)."
                )
        finally:
            cap.release()

        sha256_hex = self.compute_sha256(path) if compute_hash else ""
        guessed_mime, _ = mimetypes.guess_type(path.name)
        mime_type = EXTENSION_MIME_MAP.get(ext, guessed_mime or "application/octet-stream")

        return VideoMetadata(
            filename=path.name,
            original_filename=original_filename or path.name,
            file_path=str(path),
            file_size_bytes=file_size,
            sha256_hash=sha256_hex,
            mime_type=mime_type,
            fps=round(fps, 3),
            total_frames=total_frames,
            duration_sec=duration_sec,
            width=width,
            height=height,
            codec_fourcc=codec_chars or "unknown",
        )

    def iter_sampled_frames(
        self,
        file_path: Union[str, Path],
        sample_every_n_frames: Optional[int] = None,
        target_fps: Optional[float] = None,
        max_sampled_frames: Optional[int] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        uniform_coverage: bool = False,
        frame_cache: Optional[BoundedFrameCache] = None,
        metadata: Optional[VideoMetadata] = None,
    ) -> Iterator[SampledFrame]:
        """
        Stream sampled frames from a validated video without loading the full video into memory.
        Uses `cap.grab()` on skipped frames and `cap.retrieve()` only on sampled frames.
        When `uniform_coverage=True` and `max_sampled_frames` caps `target_fps`, increases stride
        so sampled frames span the full `[start_sec, end_sec]` window evenly instead of truncating
        early in long videos.
        When `frame_cache` is supplied, stores each decoded sampled frame inside the bounded cache.
        Always releases the underlying `cv2.VideoCapture` when iteration ends or aborts.
        """
        meta = metadata or self.validate_and_extract_metadata(file_path, compute_hash=False)
        fps = meta.fps

        start_frame = max(0, int(round(start_sec * fps)))
        end_frame = (
            int(round(end_sec * fps))
            if end_sec is not None and end_sec > 0
            else meta.total_frames
        )

        if sample_every_n_frames is not None:
            if sample_every_n_frames < 1:
                raise ValueError("sample_every_n_frames must be >= 1")
            stride = int(sample_every_n_frames)
        elif target_fps is not None and target_fps > 0:
            stride = max(1, int(round(fps / float(target_fps))))
            if uniform_coverage and max_sampled_frames is not None and max_sampled_frames > 0:
                span_frames = max(1, end_frame - start_frame)
                expected_samples = math.ceil(span_frames / stride)
                if expected_samples > max_sampled_frames:
                    stride = max(stride, math.ceil(span_frames / max_sampled_frames))
                elif expected_samples < max_sampled_frames and stride > 1 and span_frames > max_sampled_frames:
                    stride = max(1, math.ceil(span_frames / max_sampled_frames))
        else:
            stride = max(1, int(round(fps / 5.0)))  # Default ~5 FPS sampling
            if uniform_coverage and max_sampled_frames is not None and max_sampled_frames > 0:
                span_frames = max(1, end_frame - start_frame)
                expected_samples = math.ceil(span_frames / stride)
                if expected_samples > max_sampled_frames:
                    stride = max(stride, math.ceil(span_frames / max_sampled_frames))
                elif expected_samples < max_sampled_frames and stride > 1 and span_frames > max_sampled_frames:
                    stride = max(1, math.ceil(span_frames / max_sampled_frames))

        cap = cv2.VideoCapture(meta.file_path)
        try:
            if not cap.isOpened():
                raise CorruptVideoError(f"Could not open video for streaming: {meta.file_path}")

            frame_idx = 0
            sampled_count = 0

            while frame_idx < end_frame:
                grabbed = cap.grab()
                if not grabbed:
                    break

                if frame_idx >= start_frame and ((frame_idx - start_frame) % stride == 0):
                    ok, frame_bgr = cap.retrieve()
                    if ok and frame_bgr is not None and frame_bgr.size > 0:
                        timestamp_sec = round(float(frame_idx) / float(fps), 4)
                        if frame_cache is not None:
                            frame_cache.put(
                                frame_index=frame_idx,
                                frame_bgr=frame_bgr,
                                timestamp_sec=timestamp_sec,
                                sample_index=sampled_count,
                            )
                        yield SampledFrame(
                            sample_index=sampled_count,
                            frame_index=frame_idx,
                            timestamp_sec=timestamp_sec,
                            frame_bgr=frame_bgr,
                        )
                        sampled_count += 1
                        if max_sampled_frames is not None and sampled_count >= max_sampled_frames:
                            break

                frame_idx += 1
        finally:
            cap.release()

    def resolve_frames_by_indices(
        self,
        file_path: Union[str, Path],
        frame_indices: Set[int],
        frame_cache: Optional[BoundedFrameCache] = None,
        sample_every_n_frames: Optional[int] = None,
        target_fps: Optional[float] = None,
        max_sampled_frames: Optional[int] = None,
        uniform_coverage: bool = False,
        metadata: Optional[VideoMetadata] = None,
    ) -> Dict[int, np.ndarray]:
        """
        Resolve target `frame_indices` from `frame_cache` first, falling back to streaming
        only the missing frames from `file_path` if any frame was evicted or not cached.
        """
        if not frame_indices:
            return {}

        resolved: Dict[int, np.ndarray] = {}
        if frame_cache is not None:
            for idx in sorted(frame_indices):
                cached = frame_cache.get(idx)
                if cached is not None:
                    resolved[int(idx)] = cached

        missing = {int(i) for i in frame_indices} - set(resolved.keys())
        if not missing:
            return resolved

        for sample in self.iter_sampled_frames(
            file_path=file_path,
            sample_every_n_frames=sample_every_n_frames,
            target_fps=target_fps,
            max_sampled_frames=max_sampled_frames,
            uniform_coverage=uniform_coverage,
            metadata=metadata,
        ):
            if sample.frame_index in missing:
                resolved[sample.frame_index] = sample.frame_bgr
                if frame_cache is not None:
                    frame_cache.put(
                        frame_index=sample.frame_index,
                        frame_bgr=sample.frame_bgr,
                        timestamp_sec=sample.timestamp_sec,
                        sample_index=sample.sample_index,
                    )
                missing.remove(sample.frame_index)
                if not missing:
                    break

        if missing:
            # Direct sequential grab/retrieve fallback for any arbitrary frame indices
            max_missing = max(missing)
            cap = cv2.VideoCapture(str(Path(file_path).resolve()))
            try:
                if cap.isOpened():
                    f_idx = 0
                    while f_idx <= max_missing and missing:
                        if not cap.grab():
                            break
                        if f_idx in missing:
                            ok, frame_bgr = cap.retrieve()
                            if ok and frame_bgr is not None and frame_bgr.size > 0:
                                resolved[f_idx] = frame_bgr
                                missing.remove(f_idx)
                        f_idx += 1
            finally:
                cap.release()

        return resolved
