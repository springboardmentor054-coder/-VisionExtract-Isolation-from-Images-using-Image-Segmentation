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

from dataclasses import dataclass
import hashlib
import logging
import math
import mimetypes
import os
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np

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
    ) -> Iterator[SampledFrame]:
        """
        Stream sampled frames from a validated video without loading the full video into memory.
        Uses `cap.grab()` on skipped frames and `cap.retrieve()` only on sampled frames.
        When `uniform_coverage=True` and `max_sampled_frames` caps `target_fps`, increases stride
        so sampled frames span the full `[start_sec, end_sec]` window evenly instead of truncating
        early in long videos.
        Always releases the underlying `cv2.VideoCapture` when iteration ends or aborts.
        """
        meta = self.validate_and_extract_metadata(file_path, compute_hash=False)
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
