"""
Phase 4 End-to-End Real HTTP & Worker Integration Tests (`backend/tests/test_phase4_http_integration.py`).

Launches a real Uvicorn HTTP server on an ephemeral localhost port with an isolated SQLite DB
and isolated `PersistentVideoWorker`, verifying every Phase 4 endpoint, background execution,
agent orchestration logs, human review workflows, exports, security controls, and crash recovery.
"""

import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
import uuid
import zipfile

import httpx
from PIL import Image
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app.api.jobs import set_worker
from backend.app.api.security import resolve_safe_asset_path, sanitize_filename
from backend.app.config import settings
from backend.app.database import Base, create_db_engine, get_db
from backend.app.main import app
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


REAL_VIDEO_PATH = PROJECT_ROOT / "outputs" / "verification" / "real_coco_product_sequence.mp4"


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_http_env(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("phase4_http")
    db_file = tmp_dir / "phase4_http_test.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def _override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    worker = PersistentVideoWorker(
        session_factory=SessionLocal,
        poll_interval_sec=0.2,
    )
    app.dependency_overrides[get_db] = _override_get_db
    set_worker(worker)
    worker.start()

    port = _get_free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        lifespan="off",
        log_level="warning",
    )
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    base_url = f"http://127.0.0.1:{port}"
    # Wait until server answers health check
    deadline = time.time() + 15.0
    ready = False
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/v1/system/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.15)
    assert ready, "Uvicorn test server failed to become healthy within 15s"

    # Unique video copy for upload test (hash identical to REAL_VIDEO_PATH unless unique name only,
    # so keep unique suffix on filename and clean it up after tests)
    upload_name = f"phase4_http_test_{uuid.uuid4().hex[:8]}.mp4"
    uploaded_storage_file = settings.storage_dir / "videos" / upload_name

    try:
        yield {
            "base_url": base_url,
            "SessionLocal": SessionLocal,
            "worker": worker,
            "tmp_dir": tmp_dir,
            "upload_name": upload_name,
        }
    finally:
        server.should_exit = True
        srv_thread.join(timeout=5.0)
        worker.stop(timeout=5.0)
        app.dependency_overrides.clear()
        set_worker(default_worker)
        if uploaded_storage_file.exists():
            uploaded_storage_file.unlink(missing_ok=True)


def test_http_01_health_and_security_controls(live_http_env):
    """Test system health endpoint + invalid uploads + path traversal sanitization."""
    base_url = live_http_env["base_url"]
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        # 1. System health
        r = client.get("/api/v1/system/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["version"].startswith("2.0.0")
        assert data["resnet_unet_recorded_val_iou"] == 0.6299

        # 2. Reject invalid file extension
        r_bad_ext = client.post(
            "/api/v1/videos/upload",
            files={"file": ("malware.exe", b"MZ\x90\x00not_a_video", "application/octet-stream")},
        )
        assert r_bad_ext.status_code == 400

        # 3. Reject corrupt MP4 (invalid magic bytes / corrupt container)
        r_corrupt = client.post(
            "/api/v1/videos/upload",
            files={"file": ("corrupt.mp4", b"NOT_AN_MP4_HEADER_BYTES" * 16, "video/mp4")},
        )
        assert r_corrupt.status_code == 400

        # 4. Path traversal filename sanitization + safe asset resolver checks
        sanitized = sanitize_filename("../../etc/passwd/clip.mp4")
        assert ".." not in sanitized and "/" not in sanitized and "\\" not in sanitized
        assert sanitized.endswith(".mp4")

        with pytest.raises(Exception):
            resolve_safe_asset_path("C:/Windows/System32/drivers/etc/hosts")


def test_http_02_upload_duplicate_progress_and_worker_completion(live_http_env):
    """Upload real video -> verify 202 + duplicate check -> poll progress until COMPLETED."""
    base_url = live_http_env["base_url"]
    upload_name = live_http_env["upload_name"]
    video_bytes = REAL_VIDEO_PATH.read_bytes()

    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        # 1. Real upload
        r_up = client.post(
            "/api/v1/videos/upload",
            data={
                "target_fps": "2.0",
                "max_sampled_frames": "6",
                "conf_threshold": "0.25",
                "only_product_candidates": "true",
            },
            files={"file": (upload_name, video_bytes, "video/mp4")},
        )
        assert r_up.status_code == 202, r_up.text
        up_json = r_up.json()
        assert up_json["is_duplicate"] is False
        job_id = up_json["job"]["id"]
        live_http_env["main_job_id"] = job_id

        # 2. Duplicate upload detection by SHA-256
        r_dup = client.post(
            "/api/v1/videos/upload",
            files={"file": ("duplicate_copy.mp4", video_bytes, "video/mp4")},
        )
        assert r_dup.status_code == 202
        dup_json = r_dup.json()
        assert dup_json["is_duplicate"] is True
        assert dup_json["duplicate_of_job_id"] == job_id

        # 3. Poll progress endpoint until COMPLETED
        deadline = time.time() + 120.0
        final_prog = None
        while time.time() < deadline:
            r_prog = client.get(f"/api/v1/jobs/{job_id}/progress")
            assert r_prog.status_code == 200
            prog = r_prog.json()
            if prog["status"] in ("COMPLETED", "FAILED"):
                final_prog = prog
                break
            time.sleep(0.4)

        assert final_prog is not None, "Background worker did not finish job within 120s"
        assert final_prog["status"] == "COMPLETED", f"Job failed: {final_prog}"
        assert final_prog["progress_percent"] == 100.0
        assert final_prog["sampled_frames"] > 0
        assert final_prog["detections_count"] > 0

        # 4. Job list, detail, observations, assets endpoints
        r_job = client.get(f"/api/v1/jobs/{job_id}")
        assert r_job.status_code == 200
        assert r_job.json()["status"] == "COMPLETED"

        r_jobs_list = client.get("/api/v1/jobs?limit=20&offset=0")
        assert r_jobs_list.status_code == 200
        assert any(j["id"] == job_id for j in r_jobs_list.json())

        r_job_obs = client.get(f"/api/v1/jobs/{job_id}/observations")
        assert r_job_obs.status_code == 200
        assert len(r_job_obs.json()) > 0

        r_job_assets = client.get(f"/api/v1/jobs/{job_id}/assets")
        assert r_job_assets.status_code == 200
        assert len(r_job_assets.json()) > 0


def test_http_03_products_assets_and_agent_audit_endpoints(live_http_env):
    """Verify paginated products, observations, attributes, OCR, identity, asset download, and agent history."""
    base_url = live_http_env["base_url"]
    job_id = live_http_env["main_job_id"]

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. Paginated products
        r_paged = client.get(f"/api/v1/products/paged?video_job_id={job_id}&limit=20&offset=0")
        assert r_paged.status_code == 200
        paged = r_paged.json()
        assert paged["total"] >= 1
        products = paged["items"]
        prod_id = products[0]["id"]
        live_http_env["main_product_id"] = prod_id

        # 2. Product detail, observations, assets, attributes, OCR, identity
        assert client.get(f"/api/v1/products/{prod_id}").status_code == 200
        assert len(client.get(f"/api/v1/products/{prod_id}/observations").json()) >= 1
        assets = client.get(f"/api/v1/products/{prod_id}/assets").json()
        assert len(assets) >= 1
        assert client.get(f"/api/v1/products/{prod_id}/attributes").status_code == 200
        assert client.get(f"/api/v1/products/{prod_id}/ocr").status_code == 200
        ident = client.get(f"/api/v1/products/{prod_id}/identity").json()
        assert ident["product_id"] == prod_id

        # 3. Download real RGBA PNG asset bytes
        rgba_asset = next((a for a in assets if a["asset_type"] == "RGBA_CUTOUT"), assets[0])
        r_file = client.get(f"/api/v1/assets/{rgba_asset['id']}/file")
        assert r_file.status_code == 200
        img = Image.open(io.BytesIO(r_file.content))
        if rgba_asset["asset_type"] == "RGBA_CUTOUT":
            assert img.mode == "RGBA"

        # 4. Agent execution audit history & escalations
        r_hist = client.get(f"/api/v1/agent/jobs/{job_id}/history")
        assert r_hist.status_code == 200
        assert len(r_hist.json()) >= 1

        r_dec = client.get(f"/api/v1/agent/products/{prod_id}/decisions")
        assert r_dec.status_code == 200
        assert len(r_dec.json()) >= 1

        r_esc = client.get(f"/api/v1/agent/escalations?video_job_id={job_id}")
        assert r_esc.status_code == 200


def test_http_04_human_review_correction_duplicate_merge_and_reject(live_http_env):
    """Verify pending queue, attribute correction + AI baseline preservation, optimistic 409, approve, reject, and duplicate merge."""
    base_url = live_http_env["base_url"]
    SessionLocal = live_http_env["SessionLocal"]
    tmp_dir: Path = live_http_env["tmp_dir"]
    job_id = live_http_env["main_job_id"]
    prod_id = live_http_env["main_product_id"]

    # Seed a second product + duplicate candidate + rejectable product for full coverage
    crop_tmp = settings.storage_dir / "crops" / f"http_dup_test_{uuid.uuid4().hex[:6]}.png"
    crop_tmp.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (64, 64), (10, 120, 200, 255)).save(crop_tmp)

    try:
        with SessionLocal() as db:
            p_extra = Product(
                primary_video_job_id=job_id,
                canonical_name="Extra Cup Candidate",
                category="cup",
                brand="unknown",
                observation_count=1,
                review_status=ReviewStatus.NEEDS_REVIEW,
                approval_source="NONE",
                ai_initial_attributes_json={"canonical_name": "Extra Cup Candidate", "brand": "unknown"},
            )
            p_reject = Product(
                primary_video_job_id=job_id,
                canonical_name="False Positive Candidate",
                category="cup",
                observation_count=1,
                review_status=ReviewStatus.NEEDS_REVIEW,
                approval_source="NONE",
            )
            db.add_all([p_extra, p_reject])
            db.flush()

            obs_extra = ProductObservation(
                video_job_id=job_id,
                product_id=p_extra.id,
                frame_index=0,
                timestamp_sec=0.0,
                track_id=88,
                coco_class_id=41,
                coco_class_name="cup",
                detection_confidence=0.80,
                bbox_x1=0,
                bbox_y1=0,
                bbox_x2=64,
                bbox_y2=64,
            )
            obs_reject = ProductObservation(
                video_job_id=job_id,
                product_id=p_reject.id,
                frame_index=1,
                timestamp_sec=0.1,
                track_id=99,
                coco_class_id=41,
                coco_class_name="cup",
                detection_confidence=0.60,
                bbox_x1=0,
                bbox_y1=0,
                bbox_x2=64,
                bbox_y2=64,
            )
            db.add_all([obs_extra, obs_reject])
            db.flush()
            db.add(
                ProductAsset(
                    video_job_id=job_id,
                    product_id=p_extra.id,
                    observation_id=obs_extra.id,
                    asset_type=AssetType.RGBA_CUTOUT,
                    file_path=str(crop_tmp),
                    width=64,
                    height=64,
                    channels=4,
                    has_alpha_channel=True,
                )
            )
            dup = DuplicateCandidate(
                video_job_id=job_id,
                product_a_id=prod_id,
                product_b_id=p_extra.id,
                embedding_similarity=0.85,
                color_similarity=0.82,
                composite_similarity=0.84,
                decision="AMBIGUOUS_NEEDS_REVIEW",
                reason="Test ambiguous pair",
            )
            db.add(dup)
            db.commit()
            extra_id = p_extra.id
            reject_id = p_reject.id
            dup_id = dup.id

        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            # 1. Pending queue
            r_queue = client.get("/api/v1/review/pending")
            assert r_queue.status_code == 200
            q_json = r_queue.json()
            assert q_json["pending_duplicates_count"] >= 1

            # 2. Attribute correction + optimistic locking check
            p_curr = client.get(f"/api/v1/products/{prod_id}").json()
            curr_ver = p_curr["version"]
            r_corr = client.patch(
                f"/api/v1/review/products/{prod_id}/attributes",
                json={
                    "brand": "CURATED_BRAND",
                    "canonical_name": "Curated Ceramic Cup",
                    "corrected_by": "qa_reviewer",
                    "correction_reason": "Human verified label",
                    "expected_version": curr_ver,
                },
            )
            assert r_corr.status_code == 200
            corr_json = r_corr.json()
            assert corr_json["brand"] == "CURATED_BRAND"
            assert corr_json["version"] == curr_ver + 1
            assert corr_json["ai_initial_attributes_json"] is not None

            # Stale version -> 409 Conflict
            r_stale = client.patch(
                f"/api/v1/review/products/{prod_id}/attributes",
                json={
                    "brand": "STALE_WRITE",
                    "expected_version": curr_ver,
                },
            )
            assert r_stale.status_code == 409

            # 3. Approve primary product -> approval_source == "HUMAN_REVIEWER"
            r_app = client.post(
                f"/api/v1/review/products/{prod_id}/approve",
                json={"reviewer": "qa_lead", "reason": "Catalog ready"},
            )
            assert r_app.status_code == 200
            app_json = r_app.json()
            assert app_json["review_status"] == "APPROVED"
            assert app_json["approval_source"] == "HUMAN_REVIEWER"

            # 4. Reject false positive while preserving observations
            r_rej = client.post(
                f"/api/v1/review/products/{reject_id}/reject",
                json={"reviewer": "qa_lead", "reason": "Background reflection"},
            )
            assert r_rej.status_code == 200
            assert r_rej.json()["review_status"] == "REJECTED"
            with SessionLocal() as db:
                preserved_obs = list(
                    db.scalars(
                        select(ProductObservation).where(ProductObservation.product_id == reject_id)
                    ).all()
                )
                assert len(preserved_obs) == 1

            # 5. Resolve duplicate via MERGE
            r_merge = client.post(
                f"/api/v1/review/duplicates/{dup_id}/resolve",
                json={
                    "action": "MERGE",
                    "primary_product_id": prod_id,
                    "resolved_by": "qa_lead",
                    "reason": "Same physical SKU across tracks",
                },
            )
            assert r_merge.status_code == 200
            assert r_merge.json()["resolution_action"] == "MERGED"
            assert r_merge.json()["merged_into_product_id"] == prod_id

            # Double resolution blocked (409)
            r_double = client.post(
                f"/api/v1/review/duplicates/{dup_id}/resolve",
                json={"action": "KEEP_SEPARATE"},
            )
            assert r_double.status_code == 409

            # Verify correction audit history
            r_hist = client.get(f"/api/v1/products/{prod_id}/history")
            assert r_hist.status_code == 200
            assert len(r_hist.json()) >= 2
    finally:
        if crop_tmp.exists():
            crop_tmp.unlink(missing_ok=True)


def test_http_05_exports_json_csv_zip_integrity(live_http_env):
    """Verify catalog JSON, CSV, and ZIP assets archive are valid and readable."""
    base_url = live_http_env["base_url"]
    job_id = live_http_env["main_job_id"]

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. JSON export
        r_json = client.get(f"/api/v1/exports/catalog.json?video_job_id={job_id}&review_status=APPROVED")
        assert r_json.status_code == 200
        payload = r_json.json()
        assert payload["schema_version"] == "visionextract_catalog_v2"
        assert payload["total_products"] >= 1
        assert payload["products"][0]["approval_source"] == "HUMAN_REVIEWER"

        # 2. CSV export
        r_csv = client.get(f"/api/v1/exports/catalog.csv?video_job_id={job_id}&review_status=APPROVED")
        assert r_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(r_csv.text)))
        assert len(rows) >= 1
        assert rows[0]["brand"] == "CURATED_BRAND"

        # 3. ZIP export
        r_zip = client.get(f"/api/v1/exports/assets.zip?video_job_id={job_id}")
        assert r_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip.content), mode="r") as zf:
            names = zf.namelist()
            assert "catalog_manifest.json" in names
            png_files = [n for n in names if n.endswith(".png")]
            assert len(png_files) >= 1
            # Verify first PNG in zip opens cleanly with PIL
            with zf.open(png_files[0]) as pf:
                img = Image.open(io.BytesIO(pf.read()))
                assert img.width > 0 and img.height > 0


def test_http_06_worker_lock_crash_recovery_and_retry_endpoint(live_http_env):
    """Verify concurrent lock prevents double claim, stale lock recovery resets job, and retry API works."""
    base_url = live_http_env["base_url"]
    SessionLocal = live_http_env["SessionLocal"]
    worker: PersistentVideoWorker = live_http_env["worker"]

    with SessionLocal() as db:
        # 1. Concurrent claim safety test
        lock_test_job = VideoJob(
            filename="lock_test.mp4",
            original_filename="lock_test.mp4",
            file_path=str(REAL_VIDEO_PATH),
            file_size_bytes=REAL_VIDEO_PATH.stat().st_size,
            sha256_hash=f"lock-{uuid.uuid4().hex[:8]}",
            status=JobStatus.PENDING,
            current_stage="QUEUED",
        )
        # 2. Simulated crashed job (stale lock > 15 min old)
        stale_job = VideoJob(
            filename="stale_crash.mp4",
            original_filename="stale_crash.mp4",
            file_path=str(REAL_VIDEO_PATH),
            file_size_bytes=REAL_VIDEO_PATH.stat().st_size,
            sha256_hash=f"stale-{uuid.uuid4().hex[:8]}",
            status=JobStatus.PROCESSING,
            current_stage="SEGMENTING",
            worker_lock_id="dead_worker_xyz",
            locked_at=datetime.now(timezone.utc) - timedelta(minutes=30),
        )
        # 3. Failed job for HTTP /retry endpoint test
        failed_job = VideoJob(
            filename="failed_retry.mp4",
            original_filename="failed_retry.mp4",
            file_path=str(REAL_VIDEO_PATH),
            file_size_bytes=REAL_VIDEO_PATH.stat().st_size,
            sha256_hash=f"fail-{uuid.uuid4().hex[:8]}",
            status=JobStatus.FAILED,
            current_stage="FAILED",
            error_message="Simulated transient error",
            retry_count=0,
            max_retries=3,
        )
        db.add_all([lock_test_job, stale_job, failed_job])
        db.commit()

        # Worker-A claims lock_test_job; Worker-B must be rejected!
        claimed_a = worker.claim_job(db, lock_test_job.id, "worker_A")
        claimed_b = worker.claim_job(db, lock_test_job.id, "worker_B")
        assert claimed_a is True
        assert claimed_b is False

        # Cancel lock_test_job so background loop doesn't process it needlessly
        lock_test_job.status = JobStatus.COMPLETED
        lock_test_job.worker_lock_id = None
        db.commit()

        stale_id = stale_job.id
        failed_id = failed_job.id

    # Trigger crash recovery directly
    recovered = worker.recover_stale_jobs()
    assert recovered >= 1
    with SessionLocal() as db:
        refreshed_stale = db.get(VideoJob, stale_id)
        # Recovered stale job resets to PENDING with incremented retry_count (or starts PROCESSING via worker)
        assert refreshed_stale.retry_count >= 1
        refreshed_stale.status = JobStatus.COMPLETED
        db.commit()

    # Pause background loop briefly just to verify retry API state transition cleanly
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        r_retry = client.post(f"/api/v1/jobs/{failed_id}/retry")
        assert r_retry.status_code == 200
        retried_json = r_retry.json()
        assert retried_json["retry_count"] == 1
        assert retried_json["status"] in ("PENDING", "PROCESSING", "COMPLETED")
        assert retried_json["error_message"] is None

        # Mark completed cleanly if still queued so teardown is immediate
        with SessionLocal() as db:
            fj = db.get(VideoJob, failed_id)
            if fj is not None and fj.status == JobStatus.PENDING:
                fj.status = JobStatus.COMPLETED
                db.commit()
