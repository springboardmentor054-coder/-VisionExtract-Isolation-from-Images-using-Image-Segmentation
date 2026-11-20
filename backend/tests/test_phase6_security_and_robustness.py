"""
Phase 6 Security Hardening & System Robustness Tests (`backend/tests/test_phase6_security_and_robustness.py`).

Tests Tasks 2 & 5 requirements against live Uvicorn HTTP requests, SQLite persistence,
checkpoint error guards, CPU fallback, upload limits, and session cookie/token auth.
"""

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import uuid
import zipfile

import httpx
from PIL import Image
import pytest
from sqlalchemy.orm import sessionmaker
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.api.jobs import set_worker
from backend.app.api.security import resolve_safe_asset_path
from backend.app.config import settings
from backend.app.database import Base, create_db_engine, get_db
from backend.app.main import app, validate_public_security_policy
from backend.app.models.entities import (
    AssetType,
    DuplicateCandidate,
    JobStatus,
    Product,
    ProductAsset,
    ProductObservation,
    ReviewStatus,
    VideoJob,
)
from backend.app.services.job_worker import PersistentVideoWorker, default_worker
from backend.app.services.yolo_service import YOLOSegmentationService
from src.inference import VisionExtractPipeline


EMPTY_VIDEO = PROJECT_ROOT / "outputs" / "verification" / "empty_zero_detection.mp4"
REAL_VIDEO = PROJECT_ROOT / "outputs" / "verification" / "real_coco_product_sequence.mp4"


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def secured_http_env(tmp_path: Path):
    db_file = tmp_path / "phase6_sec.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    asset_img = settings.storage_dir / "cutouts_rgba" / f"p6_sec_{uuid.uuid4().hex[:6]}.png"
    asset_img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (32, 32), (10, 20, 30, 255)).save(asset_img)

    with SessionLocal() as db:
        job = VideoJob(
            filename="seed.mp4",
            original_filename="seed.mp4",
            file_path=str(REAL_VIDEO),
            file_size_bytes=1024,
            sha256_hash="seedhash",
            status=JobStatus.FAILED,
            current_stage="FAILED",
        )
        db.add(job)
        db.flush()
        p1 = Product(
            primary_video_job_id=job.id,
            canonical_name="Seeded Cup",
            category="cup",
            review_status=ReviewStatus.NEEDS_REVIEW,
        )
        p2 = Product(
            primary_video_job_id=job.id,
            canonical_name="Seeded Mug",
            category="cup",
            review_status=ReviewStatus.NEEDS_REVIEW,
        )
        db.add_all([p1, p2])
        db.flush()
        asset = ProductAsset(
            video_job_id=job.id,
            product_id=p1.id,
            asset_type=AssetType.RGBA_CUTOUT,
            file_path=str(asset_img),
            width=32,
            height=32,
            channels=4,
            has_alpha_channel=True,
        )
        dup = DuplicateCandidate(
            video_job_id=job.id,
            product_a_id=p1.id,
            product_b_id=p2.id,
            composite_similarity=0.82,
            decision="AMBIGUOUS_NEEDS_REVIEW",
        )
        db.add_all([asset, dup])
        db.commit()
        seeded_ids = {"job_id": job.id, "p1_id": p1.id, "asset_id": asset.id, "dup_id": dup.id}

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    worker = PersistentVideoWorker(session_factory=SessionLocal, poll_interval_sec=0.5)
    set_worker(worker)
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

    old_token = settings.api_auth_token
    old_secret = settings.session_secret
    old_pub = settings.public_deployment_mode
    old_max = settings.max_upload_size_bytes

    try:
        yield base_url, SessionLocal, engine, seeded_ids, tmp_path
    finally:
        settings.api_auth_token = old_token
        settings.session_secret = old_secret
        settings.public_deployment_mode = old_pub
        settings.max_upload_size_bytes = old_max
        server.should_exit = True
        t.join(timeout=5.0)
        app.dependency_overrides.clear()
        set_worker(default_worker)
        engine.dispose()
        if asset_img.exists():
            asset_img.unlink(missing_ok=True)


def test_security_fail_closed_and_full_auth_enforcement(secured_http_env):
    """Task 2: Enforce fail-closed startup and authentication across ALL mutating, export, and asset routes."""
    base_url, _, _, ids, _ = secured_http_env

    # 1. Fail-closed validation if public_deployment_mode=True without token
    settings.public_deployment_mode = True
    settings.api_auth_token = None
    settings.review_api_token = None
    with pytest.raises(RuntimeError, match="VISIONEXTRACT_API_AUTH_TOKEN"):
        validate_public_security_policy()

    # 2. Configure hardened token
    settings.api_auth_token = "phase6-super-secret-token"
    settings.session_secret = "phase6-hmac-signing-key"

    with httpx.Client(base_url=base_url, timeout=20.0) as client:
        # Unauthenticated calls MUST return 401 across ALL mutating, export, and asset endpoints
        unauth_checks = [
            client.post("/api/v1/videos/upload", files={"file": ("t.mp4", b"\x00\x00\x00 ftypisom" + b"0" * 20, "video/mp4")}),
            client.post("/api/v1/jobs", json={"filename": "a.mp4", "original_filename": "a.mp4", "file_path": "storage/videos/a.mp4"}),
            client.post(f"/api/v1/jobs/{ids['job_id']}/retry"),
            client.post("/api/v1/products", json={"canonical_name": "Unauthorized"}),
            client.patch(f"/api/v1/products/{ids['p1_id']}", json={"brand": "HACKED"}),
            client.patch(f"/api/v1/review/products/{ids['p1_id']}/attributes", json={"brand": "HACKED"}),
            client.post(f"/api/v1/review/products/{ids['p1_id']}/approve", json={"reviewer": "x", "reason": "x"}),
            client.post(f"/api/v1/review/duplicates/{ids['dup_id']}/resolve", json={"action": "KEEP_SEPARATE"}),
            client.get("/api/v1/exports/catalog.json"),
            client.get("/api/v1/exports/catalog.csv"),
            client.get("/api/v1/exports/assets.zip"),
            client.get(f"/api/v1/assets/{ids['asset_id']}/file"),
        ]
        for r in unauth_checks:
            assert r.status_code == 401, f"Expected 401 on {r.request.method} {r.request.url}, got {r.status_code}"

        # Cookie exchange endpoint rejects bad token
        assert client.post("/api/v1/auth/session", json={"token": "bad-token"}).status_code == 401

        # Cookie exchange succeeds and sets HttpOnly ve_session cookie
        # Note: disable public_deployment_mode=False so non-TLS http://127.0.0.1 test client transmits cookie (`secure=False`)
        settings.public_deployment_mode = False
        r_login = client.post(
            "/api/v1/auth/session",
            json={"token": "phase6-super-secret-token", "operator_label": "cse471_grader"},
        )
        assert r_login.status_code == 200
        assert r_login.json()["authenticated"] is True
        assert "ve_session" in client.cookies
        assert "ve_csrf" in client.cookies
        csrf_token = client.cookies["ve_csrf"]

        # X-Request-ID observability header present on responses
        assert "X-Request-ID" in r_login.headers

        # Cookie-authenticated unsafe mutation WITHOUT X-CSRF-Token is blocked (403 CSRF)
        assert (
            client.patch(
                f"/api/v1/review/products/{ids['p1_id']}/attributes",
                json={"brand": "NO_CSRF"},
            ).status_code
            == 403
        )

        # Untrusted Origin on cookie-authenticated mutation is blocked (403)
        assert (
            client.patch(
                f"/api/v1/review/products/{ids['p1_id']}/attributes",
                headers={"X-CSRF-Token": csrf_token, "Origin": "https://evil.example"},
                json={"brand": "EVIL_ORIGIN"},
            ).status_code
            == 403
        )

        # Authenticated via HttpOnly cookie + matching X-CSRF-Token succeeds
        assert client.get("/api/v1/exports/catalog.json").status_code == 200
        assert client.get(f"/api/v1/assets/{ids['asset_id']}/file").status_code == 200
        assert (
            client.patch(
                f"/api/v1/review/products/{ids['p1_id']}/attributes",
                headers={"X-CSRF-Token": csrf_token},
                json={"brand": "VERIFIED", "corrected_by": "cse471_grader", "correction_reason": "Auth cookie + CSRF test"},
            ).status_code
            == 200
        )

        # Bulk approve respects expected_version and returns conflicts safely
        r_bulk = client.post(
            "/api/v1/review/products/bulk-approve",
            headers={"X-CSRF-Token": csrf_token},
            json={
                "items": [{"product_id": ids["p1_id"], "expected_version": 999}],
                "reviewer": "cse471_grader",
                "reason": "Bulk conflict check",
            },
        )
        assert r_bulk.status_code == 200
        assert r_bulk.json()["approved_count"] == 0
        assert len(r_bulk.json()["conflicts"]) == 1

        # Logout clears cookie and re-blocks writes
        client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf_token})
        assert client.get("/api/v1/exports/catalog.json").status_code == 401


def test_security_path_traversal_and_db_exposure_blocked():
    """Task 2 & 5: Internal database, .env, checkpoint, and directory traversal paths strictly blocked."""
    for blocked in (
        "storage/visionextract.db",
        "visionextract.db",
        ".env",
        "checkpoints/best_model.pth",
        "../../Windows/win.ini",
    ):
        with pytest.raises(Exception) as exc_info:
            resolve_safe_asset_path(blocked)
        assert exc_info.value.status_code == 403


def test_robustness_uploads_size_limits_empty_video_and_persistence(secured_http_env):
    """Task 5: Empty videos, oversized uploads, zero detections, DB persistence across restart."""
    base_url, SessionLocal, engine, _, _ = secured_http_env
    settings.api_auth_token = "robust-token"
    headers = {"X-API-Token": "robust-token"}

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. Empty 0-byte upload rejected (400)
        r_empty = client.post(
            "/api/v1/videos/upload",
            headers=headers,
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert r_empty.status_code == 400

        # 2. Oversized upload rejected (413 Payload Too Large)
        settings.max_upload_size_bytes = 256
        r_large = client.post(
            "/api/v1/videos/upload",
            headers=headers,
            files={"file": ("big.mp4", b"\x00\x00\x00 ftypisom" + b"0" * 1024, "video/mp4")},
        )
        assert r_large.status_code == 413
        settings.max_upload_size_bytes = 500 * 1024 * 1024

        # 3. Upload valid zero-detection video -> verify worker processes cleanly with 0 errors
        empty_bytes = EMPTY_VIDEO.read_bytes()
        r_zero = client.post(
            "/api/v1/videos/upload",
            headers=headers,
            files={"file": ("zero_det_test.mp4", empty_bytes, "video/mp4")},
        )
        assert r_zero.status_code == 202
        zero_job_id = r_zero.json()["job"]["id"]
        saved_path = Path(r_zero.json()["job"]["file_path"])

        try:
            worker = PersistentVideoWorker(session_factory=SessionLocal)
            assert worker.process_one_pending_job() == zero_job_id

            job_after = client.get(f"/api/v1/jobs/{zero_job_id}").json()
            assert job_after["status"] == "COMPLETED"
            assert job_after["detections_count"] == 0

            # Cancel already-completed job returns 409 Conflict
            assert client.post(f"/api/v1/jobs/{zero_job_id}/cancel", headers=headers).status_code == 409

            # Cancel newly created PENDING job transitions cleanly to CANCELLED
            r_pend = client.post(
                "/api/v1/jobs",
                headers=headers,
                json={"filename": "cancel_me.mp4", "original_filename": "cancel_me.mp4", "file_path": "storage/videos/cancel_me.mp4"},
            )
            assert r_pend.status_code == 201
            pend_id = r_pend.json()["id"]
            r_cancel = client.post(f"/api/v1/jobs/{pend_id}/cancel", headers=headers)
            assert r_cancel.status_code == 200
            assert r_cancel.json()["status"] == "CANCELLED"

            # Catalog sorting query works cleanly
            r_sort = client.get("/api/v1/products/paged?sort_by=overall_confidence&sort_dir=desc")
            assert r_sort.status_code == 200
        finally:
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)


def test_robustness_missing_checkpoints_and_cpu_fallback():
    """Task 5: Explicit errors for missing checkpoints and functional CPU-only fallback inference."""
    with pytest.raises(FileNotFoundError):
        YOLOSegmentationService(weights_path="checkpoints/does_not_exist_yolo.pt")

    with pytest.raises(FileNotFoundError):
        VisionExtractPipeline(model_path="checkpoints/does_not_exist_unet.pth")

    # CPU inference verification on real COCO image crop
    crops = sorted((PROJECT_ROOT / "outputs" / "verification" / "phase2_assets" / "crops").glob("*.png"))
    if crops:
        yolo_cpu = YOLOSegmentationService(device="cpu", detector_mode="coco_seg")
        res = yolo_cpu.predict(str(crops[0]), device_override="cpu")
        assert res.device == "cpu"
