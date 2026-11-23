"""
Agent Execution History, Tool Decisions & Escalation Endpoints (`backend/app/api/agent.py`).
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.agents.extraction_agent import (
    AGENT_TOOL_DEFINITIONS,
    ProductExtractionAgent,
    detect_available_ollama_models,
)
from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models.entities import AgentExecutionLog, Product, ReviewStatus, VideoJob
from backend.app.schemas.catalog import AgentExecutionLogResponse

router = APIRouter(prefix="/api/v1/agent", tags=["Agent Orchestration"])


@router.get("/status")
def get_agent_status() -> Dict[str, Any]:
    """Return active agent mode, provider/model configuration, registered tools, and safety limits."""
    mode = str(getattr(settings, "agent_mode", "policy") or "policy").strip().lower()
    if mode not in ("policy", "ollama", "openai_compat"):
        mode = "policy"
    configured_llm = str(getattr(settings, "agent_llm_model", "qwen2.5:3b"))
    available_local = detect_available_ollama_models() if mode == "ollama" else []
    resolved_llm = configured_llm
    if mode == "ollama" and available_local and configured_llm not in available_local:
        resolved_llm = available_local[0]
    model_name = (
        ProductExtractionAgent.POLICY_MODEL_NAME
        if mode == "policy"
        else resolved_llm
    )
    return {
        "agent_mode": mode,
        "provider": "deterministic_policy" if mode == "policy" else mode,
        "model_name": model_name,
        "configured_llm_model": configured_llm,
        "available_local_models": available_local,
        "fallback_mode": "policy",
        "fallback_enabled": True,
        "provider_timeout_sec": float(getattr(settings, "agent_provider_timeout_sec", 30.0)),
        "max_steps_per_product": int(getattr(settings, "agent_max_steps_per_product", 8)),
        "max_tool_calls_per_product": int(getattr(settings, "agent_max_tool_calls_per_product", 6)),
        "max_retries_per_tool": int(getattr(settings, "agent_max_retries_per_tool", 2)),
        "tools": [
            {"name": t["function"]["name"], "description": t["function"]["description"]}
            for t in AGENT_TOOL_DEFINITIONS
        ],
    }


@router.get("/logs", response_model=List[AgentExecutionLogResponse])
def list_agent_logs(
    video_job_id: Optional[int] = None,
    product_id: Optional[int] = None,
    selected_action: Optional[str] = None,
    state_after: Optional[str] = None,
    succeeded: Optional[bool] = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[AgentExecutionLog]:
    stmt = select(AgentExecutionLog).order_by(AgentExecutionLog.created_at.desc(), AgentExecutionLog.id.desc())
    if video_job_id is not None:
        stmt = stmt.where(AgentExecutionLog.video_job_id == video_job_id)
    if product_id is not None:
        stmt = stmt.where(AgentExecutionLog.product_id == product_id)
    if selected_action is not None:
        stmt = stmt.where(AgentExecutionLog.selected_action == selected_action)
    if state_after is not None:
        stmt = stmt.where(AgentExecutionLog.state_after == state_after)
    if succeeded is not None:
        stmt = stmt.where(AgentExecutionLog.succeeded.is_(succeeded))
    return list(db.scalars(stmt.offset(offset).limit(limit)).all())


@router.get(
    "/jobs/{job_id}/history",
    response_model=List[AgentExecutionLogResponse],
)
def get_job_agent_history(
    job_id: int,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[AgentExecutionLog]:
    if db.get(VideoJob, job_id) is None:
        raise HTTPException(status_code=404, detail=f"VideoJob {job_id} not found")
    stmt = (
        select(AgentExecutionLog)
        .where(AgentExecutionLog.video_job_id == job_id)
        .order_by(AgentExecutionLog.product_id.asc(), AgentExecutionLog.step_index.asc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


@router.get(
    "/products/{product_id}/decisions",
    response_model=List[AgentExecutionLogResponse],
)
def get_product_agent_decisions(
    product_id: int, db: Session = Depends(get_db)
) -> List[AgentExecutionLog]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    stmt = (
        select(AgentExecutionLog)
        .where(AgentExecutionLog.product_id == product_id)
        .order_by(AgentExecutionLog.step_index.asc())
    )
    return list(db.scalars(stmt).all())


@router.get("/escalations")
def list_agent_escalations(
    video_job_id: Optional[int] = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    stmt = (
        select(AgentExecutionLog)
        .where(
            AgentExecutionLog.state_after.in_(
                ["ESCALATED_TO_HUMAN_REVIEW", "FAILED_ESCALATED"]
            )
        )
        .order_by(AgentExecutionLog.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    if video_job_id is not None:
        stmt = stmt.where(AgentExecutionLog.video_job_id == video_job_id)

    rows = list(db.scalars(stmt).all())
    return [
        {
            "log_id": r.id,
            "video_job_id": r.video_job_id,
            "product_id": r.product_id,
            "terminal_state": r.state_after,
            "selected_action": r.selected_action,
            "escalation_reason": r.decision_reason,
            "evidence_snapshot": r.evidence_snapshot_json,
            "created_at": r.created_at,
        }
        for r in rows
    ]
