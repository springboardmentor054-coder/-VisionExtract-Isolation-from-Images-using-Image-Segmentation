"""
Agent Execution History, Tool Decisions & Escalation Endpoints (`backend/app/api/agent.py`).
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models.entities import AgentExecutionLog, Product, ReviewStatus, VideoJob
from backend.app.schemas.catalog import AgentExecutionLogResponse

router = APIRouter(prefix="/api/v1/agent", tags=["Agent Orchestration"])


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
