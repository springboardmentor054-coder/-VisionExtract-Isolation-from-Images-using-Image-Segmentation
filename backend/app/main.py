"""
VisionExtract 2.0 FastAPI Backend Application Entrypoint (`backend/app/main.py`).
"""

from contextlib import asynccontextmanager
import logging
import time
from typing import Any, Dict
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
import torch
from sqlalchemy.orm import Session

logger = logging.getLogger("visionextract.api")

from backend.app.api.agent import router as agent_router
from backend.app.api.auth import router as auth_router
from backend.app.api.exports import router as exports_router
from backend.app.api.jobs import (
    create_video_job,
    get_video_job,
    list_video_jobs,
    router as jobs_router,
)
from backend.app.api.products import (
    create_asset,
    create_observation,
    create_product,
    get_product,
    list_products,
    router as products_router,
)
from backend.app.api.review import (
    get_product_correction_history,
    router as review_router,
    update_product_with_history,
)
from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models.entities import (
    AgentExecutionLog,
    DuplicateCandidate,
    JobStatus,
    Product,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.job_worker import default_worker
from backend.app.services.yolo_service import PRETRAINED_DETECTOR_LIMITATIONS


def validate_public_security_policy() -> None:
    """Fail closed if public deployment mode is enabled without configuring an API auth token."""
    if settings.public_deployment_mode and not settings.configured_token:
        raise RuntimeError(
            "Security policy violation: VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true requires "
            "VISIONEXTRACT_API_AUTH_TOKEN to be configured."
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_public_security_policy()
    settings.ensure_directories()
    default_worker.start()
    try:
        yield
    finally:
        default_worker.stop(timeout=5.0)


_disable_public_docs = settings.public_deployment_mode and not settings.debug

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Autonomous Product Content & Catalog Intelligence Platform — "
        "Agentic Visual Intelligence, Persistent Worker & Catalog Review API"
    ),
    docs_url=None if _disable_public_docs else "/docs",
    redoc_url=None if _disable_public_docs else "/redoc",
    openapi_url=None if _disable_public_docs else "/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_correlation_middleware(request: Request, call_next):
    """Attach safe request correlation IDs and log method/path/status/latency without credentials."""
    req_id = (request.headers.get("X-Request-ID") or "").strip()[:32] or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.exception(
            f"[req_id={req_id}] Unhandled error on {request.method} {request.url.path} ({dur_ms}ms): {exc}"
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    logger.info(f"[req_id={req_id}] {request.method} {request.url.path} -> {response.status_code} ({dur_ms}ms)")
    return response


@app.get("/api/v1/system/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "resnet_unet_checkpoint_exists": settings.resnet_unet_checkpoint.exists(),
        "resnet_unet_recorded_val_iou": settings.resnet_unet_recorded_val_iou,
        "yolo_checkpoint_exists": settings.yolo_seg_checkpoint.exists(),
        "retail_detector_checkpoint_exists": settings.retail_detector_checkpoint.exists(),
        "detector_mode": settings.detector_mode,
        "worker_id": default_worker.worker_id,
        "worker_running": default_worker.is_running,
        "review_auth_enforced": settings.auth_is_enforced,
        "public_deployment_mode": settings.public_deployment_mode,
        "pretrained_detector_limitations": PRETRAINED_DETECTOR_LIMITATIONS,
    }


@app.get("/api/v1/system/metrics")
def get_system_metrics(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Real database-backed catalog, job, review, and agent aggregate metrics."""
    total_jobs = int(db.scalar(select(func.count(VideoJob.id))) or 0)
    completed_jobs = int(
        db.scalar(select(func.count(VideoJob.id)).where(VideoJob.status == JobStatus.COMPLETED)) or 0
    )
    failed_jobs = int(
        db.scalar(select(func.count(VideoJob.id)).where(VideoJob.status == JobStatus.FAILED)) or 0
    )
    active_jobs = int(
        db.scalar(
            select(func.count(VideoJob.id)).where(
                VideoJob.status.in_([JobStatus.PENDING, JobStatus.VALIDATING, JobStatus.PROCESSING])
            )
        )
        or 0
    )

    active_prod = Product.is_archived.is_(False)
    total_products = int(db.scalar(select(func.count(Product.id)).where(active_prod)) or 0)
    pending_review_products = int(
        db.scalar(
            select(func.count(Product.id)).where(
                active_prod,
                Product.review_status.in_([ReviewStatus.PENDING_REVIEW, ReviewStatus.NEEDS_REVIEW]),
            )
        )
        or 0
    )
    approved_products = int(
        db.scalar(
            select(func.count(Product.id)).where(
                active_prod, Product.review_status == ReviewStatus.APPROVED
            )
        )
        or 0
    )
    auto_approved_products = int(
        db.scalar(
            select(func.count(Product.id)).where(
                active_prod,
                Product.review_status == ReviewStatus.APPROVED,
                Product.approval_source == "AUTO_AGENT",
            )
        )
        or 0
    )
    human_approved_products = int(
        db.scalar(
            select(func.count(Product.id)).where(
                active_prod,
                Product.review_status == ReviewStatus.APPROVED,
                Product.approval_source == "HUMAN_REVIEWER",
            )
        )
        or 0
    )
    rejected_products = int(
        db.scalar(
            select(func.count(Product.id)).where(
                active_prod, Product.review_status == ReviewStatus.REJECTED
            )
        )
        or 0
    )
    pending_duplicates = int(
        db.scalar(
            select(func.count(DuplicateCandidate.id)).where(
                DuplicateCandidate.decision == "AMBIGUOUS_NEEDS_REVIEW",
                DuplicateCandidate.resolution_action.is_(None),
            )
        )
        or 0
    )
    total_agent_steps = int(db.scalar(select(func.count(AgentExecutionLog.id))) or 0)
    total_escalations = int(
        db.scalar(
            select(func.count(AgentExecutionLog.id)).where(
                AgentExecutionLog.state_after.in_(["ESCALATED_TO_HUMAN_REVIEW", "FAILED_ESCALATED"])
            )
        )
        or 0
    )

    cancelled_jobs = int(
        db.scalar(select(func.count(VideoJob.id)).where(VideoJob.status == JobStatus.CANCELLED)) or 0
    )

    action_rows = db.execute(
        select(AgentExecutionLog.selected_action, func.count(AgentExecutionLog.id))
        .group_by(AgentExecutionLog.selected_action)
        .order_by(func.count(AgentExecutionLog.id).desc())
    ).all()
    agent_action_distribution = [
        {"action": str(act), "count": int(cnt)} for act, cnt in action_rows
    ]

    all_job_rows = db.execute(
        select(VideoJob.created_at, VideoJob.status).order_by(VideoJob.created_at.asc())
    ).all()
    trend_buckets: Dict[str, Dict[str, int]] = {}
    for created_dt, job_st in all_job_rows:
        day_key = created_dt.date().isoformat() if created_dt else "unknown"
        bucket = trend_buckets.setdefault(
            day_key, {"completed": 0, "failed": 0, "cancelled": 0, "active": 0, "total": 0}
        )
        bucket["total"] += 1
        if job_st == JobStatus.COMPLETED:
            bucket["completed"] += 1
        elif job_st == JobStatus.FAILED:
            bucket["failed"] += 1
        elif job_st == JobStatus.CANCELLED:
            bucket["cancelled"] += 1
        else:
            bucket["active"] += 1
    job_completion_trend = [
        {"date": k, **v} for k, v in sorted(trend_buckets.items())[-14:]
    ]

    return {
        "total_jobs": total_jobs,
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
        "cancelled_jobs": cancelled_jobs,
        "active_jobs": active_jobs,
        "total_products": total_products,
        "pending_review_products": pending_review_products,
        "approved_products": approved_products,
        "auto_approved_products": auto_approved_products,
        "human_approved_products": human_approved_products,
        "rejected_products": rejected_products,
        "pending_duplicates": pending_duplicates,
        "total_agent_steps": total_agent_steps,
        "total_escalations": total_escalations,
        "review_auth_enforced": settings.auth_is_enforced,
        "job_status_breakdown": {
            "COMPLETED": completed_jobs,
            "FAILED": failed_jobs,
            "CANCELLED": cancelled_jobs,
            "ACTIVE": active_jobs,
        },
        "agent_action_distribution": agent_action_distribution,
        "job_completion_trend": job_completion_trend,
    }


def _mount_router_routes(target_app: FastAPI, sub_router) -> None:
    """Register APIRouter endpoints as top-level APIRoutes on FastAPI 0.162+ so `app.routes` exposes all paths."""
    for r in sub_router.routes:
        target_app.router.add_api_route(
            path=r.path,
            endpoint=r.endpoint,
            methods=list(r.methods),
            response_model=r.response_model,
            status_code=r.status_code,
            tags=list(r.tags),
            summary=r.summary,
            description=r.description,
            name=r.name,
            include_in_schema=r.include_in_schema,
        )


for _router in (auth_router, jobs_router, products_router, review_router, exports_router, agent_router):
    _mount_router_routes(app, _router)


__all__ = [
    "app",
    "health_check",
    "create_video_job",
    "get_video_job",
    "list_video_jobs",
    "create_product",
    "get_product",
    "list_products",
    "create_observation",
    "create_asset",
    "update_product_with_history",
    "get_product_correction_history",
]
