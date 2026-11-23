"""
Shared GPU Execution Coordinator (`backend/app/services/gpu_coordinator.py`).

Serializes concurrent GPU-bound CV/segmentation/model-switch operations across
`PersistentVideoWorker` and FastAPI request threads (such as on-demand track
promotion in `POST /api/v1/jobs/{job_id}/tracks/{track_id}/eligibility`) so a
6 GB VRAM GPU (e.g., NVIDIA RTX 4050 laptop GPU) is never overcommitted by
simultaneous model allocations or concurrent CUDA kernels.

Design guarantees:
- Re-entrant process-wide lock (`threading.RLock`) so nested calls on the same
  thread (e.g., worker -> pipeline -> HybridSegmentationService -> SAM 2 / U-Net)
  never self-deadlock while cross-thread GPU requests serialize cleanly.
- Bounded acquisition timeout (`timeout_sec`) raising `GPUExecutionBusyError`
  so HTTP requests fail fast (HTTP 503) instead of hanging indefinitely.
- Single shared `HybridSegmentationService` instance reused by both the
  background worker and API-triggered on-demand segmentation.
"""

from contextlib import contextmanager
import gc
import logging
import threading
from typing import Iterator, Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from backend.app.services.hybrid_segmentation_service import HybridSegmentationService

logger = logging.getLogger(__name__)


class GPUExecutionBusyError(RuntimeError):
    """Raised when a GPU operation cannot acquire the shared execution lock within timeout."""


_GPU_RLOCK = threading.RLock()
_SHARED_SEG_INIT_LOCK = threading.Lock()
_SHARED_SEG_SERVICE: Optional["HybridSegmentationService"] = None


@contextmanager
def gpu_execution_lock(
    operation: str = "gpu_inference",
    timeout_sec: Optional[float] = None,
) -> Iterator[None]:
    """
    Acquire the process-wide re-entrant GPU execution lock.
    If `timeout_sec` is provided and expires, raises `GPUExecutionBusyError`.
    """
    if timeout_sec is None:
        acquired = _GPU_RLOCK.acquire()
    else:
        acquired = _GPU_RLOCK.acquire(timeout=max(0.0, float(timeout_sec)))

    if not acquired:
        logger.warning(
            "GPU execution lock timed out after %.2fs waiting for operation '%s'.",
            float(timeout_sec or 0.0),
            operation,
        )
        raise GPUExecutionBusyError(
            f"GPU is currently busy with another operation; timed out waiting for '{operation}'."
        )

    try:
        yield
    finally:
        _GPU_RLOCK.release()


def register_shared_segmentation_service(
    service: Optional["HybridSegmentationService"],
) -> None:
    """Register an existing `HybridSegmentationService` as the process-wide shared instance."""
    global _SHARED_SEG_SERVICE
    with _SHARED_SEG_INIT_LOCK:
        _SHARED_SEG_SERVICE = service


def get_shared_segmentation_service() -> "HybridSegmentationService":
    """
    Return the process-wide shared `HybridSegmentationService`, preferring the
    already-initialized `PersistentVideoWorker` instance when available so HTTP
    requests never allocate duplicate ResNet34-UNet / SAM 2.1 models on VRAM.
    """
    global _SHARED_SEG_SERVICE
    with _SHARED_SEG_INIT_LOCK:
        if _SHARED_SEG_SERVICE is not None:
            return _SHARED_SEG_SERVICE

        # Reuse the worker's segmentation service if it has already been initialized.
        try:
            from backend.app.services.job_worker import default_worker

            worker_pipeline = getattr(default_worker, "_pipeline_svc", None)
            worker_seg = getattr(worker_pipeline, "segmentation_service", None)
            if worker_seg is not None:
                _SHARED_SEG_SERVICE = worker_seg
                return _SHARED_SEG_SERVICE
        except Exception:
            pass

        from backend.app.services.hybrid_segmentation_service import HybridSegmentationService

        with gpu_execution_lock("init_shared_segmentation_service"):
            _SHARED_SEG_SERVICE = HybridSegmentationService()
        return _SHARED_SEG_SERVICE


def release_cuda_cache_safely() -> None:
    """Trigger Python GC and release unused PyTorch CUDA caching-allocator blocks safely."""
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        logger.debug("Ignoring CUDA cache release error: %s", exc)
