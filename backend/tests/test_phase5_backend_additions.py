"""
Phase 5 Backend Additions Verification (`backend/tests/test_phase5_backend_additions.py`).

Tests `/api/v1/system/metrics`, `/api/v1/agent/logs`, and optional `X-Reviewer-Token`
authentication enforcement (`require_review_auth`).
"""

from pathlib import Path
import socket
import sys
import threading
import time

import httpx
import pytest
from sqlalchemy.orm import sessionmaker
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from backend.app.database import Base, create_db_engine, get_db
from backend.app.main import app
from backend.app.models.entities import (
    AgentExecutionLog,
    DuplicateCandidate,
    JobStatus,
    Product,
    ReviewStatus,
    VideoJob,
)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def phase5_http_env(tmp_path: Path):
    db_file = tmp_path / "phase5_additions.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with SessionLocal() as db:
        job1 = VideoJob(
            filename="v1.mp4",
            original_filename="v1.mp4",
            file_path="storage/videos/v1.mp4",
            status=JobStatus.COMPLETED,
            current_stage="COMPLETED",
            progress_percent=100.0,
        )
        job2 = VideoJob(
            filename="v2.mp4",
            original_filename="v2.mp4",
            file_path="storage/videos/v2.mp4",
            status=JobStatus.FAILED,
            current_stage="FAILED",
            error_message="Decode error",
        )
        db.add_all([job1, job2])
        db.flush()

        p_auto = Product(
            primary_video_job_id=job1.id,
            canonical_name="Auto Bottle",
            category="bottle",
            review_status=ReviewStatus.APPROVED,
            approval_source="AUTO_AGENT",
        )
        p_pending = Product(
            primary_video_job_id=job1.id,
            canonical_name="Pending Cup",
            category="cup",
            review_status=ReviewStatus.NEEDS_REVIEW,
            approval_source="NONE",
        )
        db.add_all([p_auto, p_pending])
        db.flush()

        db.add(
            DuplicateCandidate(
                video_job_id=job1.id,
                product_a_id=p_auto.id,
                product_b_id=p_pending.id,
                composite_similarity=0.81,
                decision="AMBIGUOUS_NEEDS_REVIEW",
                reason="Similar container silhouette",
            )
        )
        db.add(
            AgentExecutionLog(
                video_job_id=job1.id,
                product_id=p_pending.id,
                step_index=1,
                state_before="INSPECTING",
                state_after="ESCALATED_TO_HUMAN_REVIEW",
                selected_action="escalate_for_review",
                tool_name="ReviewEscalationPolicy",
                tool_input_json={},
                tool_output_json={},
                decision_reason="Needs human brand verification",
                evidence_snapshot_json={},
                retry_number=0,
                succeeded=True,
                duration_ms=4.2,
            )
        )
        db.commit()
        pending_id = p_pending.id
        job1_id = job1.id

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    port = _get_free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/api/v1/system/health", timeout=1.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)

    try:
        yield base_url, pending_id, job1_id
    finally:
        settings.review_api_token = None
        server.should_exit = True
        t.join(timeout=5.0)
        app.dependency_overrides.clear()


def test_metrics_agent_logs_and_optional_review_token(phase5_http_env):
    base_url, pending_id, job1_id = phase5_http_env

    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        # 1. Real aggregate metrics endpoint
        r_metrics = client.get("/api/v1/system/metrics")
        assert r_metrics.status_code == 200
        m = r_metrics.json()
        assert m["total_jobs"] == 2
        assert m["completed_jobs"] == 1
        assert m["failed_jobs"] == 1
        assert m["total_products"] == 2
        assert m["approved_products"] == 1
        assert m["auto_approved_products"] == 1
        assert m["pending_review_products"] == 1
        assert m["pending_duplicates"] == 1
        assert m["total_agent_steps"] == 1
        assert m["total_escalations"] == 1
        assert m["review_auth_enforced"] is False

        # 2. Global agent logs endpoint + filtering
        r_logs = client.get(f"/api/v1/agent/logs?video_job_id={job1_id}&state_after=ESCALATED_TO_HUMAN_REVIEW")
        assert r_logs.status_code == 200
        logs = r_logs.json()
        assert len(logs) == 1
        assert logs[0]["selected_action"] == "escalate_for_review"

        # 3. Token enforcement on mutating review endpoints when configured
        settings.review_api_token = "secret-phase5-token"
        assert client.get("/api/v1/system/health").json()["review_auth_enforced"] is True

        r_unauth = client.post(
            f"/api/v1/review/products/{pending_id}/approve",
            json={"reviewer": "spoof", "reason": "Should be rejected"},
        )
        assert r_unauth.status_code == 401

        r_wrong = client.patch(
            f"/api/v1/review/products/{pending_id}/attributes",
            headers={"X-Reviewer-Token": "wrong-token"},
            json={"brand": "HACKED", "corrected_by": "spoof", "correction_reason": "wrong"},
        )
        assert r_wrong.status_code == 401

        r_auth = client.post(
            f"/api/v1/review/products/{pending_id}/approve",
            headers={"X-Reviewer-Token": "secret-phase5-token"},
            json={"reviewer": "verified_ops", "reason": "Token validated"},
        )
        assert r_auth.status_code == 200
        assert r_auth.json()["review_status"] == "APPROVED"
        assert r_auth.json()["approval_source"] == "HUMAN_REVIEWER"
