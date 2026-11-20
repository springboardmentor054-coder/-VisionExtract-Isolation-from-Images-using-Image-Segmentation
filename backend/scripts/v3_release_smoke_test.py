"""
Clean-Environment V3 Release Smoke Test (`backend/scripts/v3_release_smoke_test.py`).

Verifies in an isolated temporary directory (leaving production DB/storage untouched):
1. Blank SQLite DB initialization & Alembic migration to `0004_phase4_agent_and_jobs (head)`.
2. Fail-closed public deployment security check when `VISIONEXTRACT_API_AUTH_TOKEN` is missing.
3. Live Uvicorn server startup with full V3 inference stack + cookie-based authentication.
4. End-to-end real video upload (`bottle-2.mp4`), PersistentVideoWorker V3 extraction,
   product listing (`bottle` + `unidentified_product`), and JSON/CSV/ZIP catalog exports.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import zipfile

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
if not PYTHON_EXE.exists():
    PYTHON_EXE = Path(sys.executable)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    sample_video = PROJECT_ROOT / "data" / "external" / "lasot" / "videos" / "bottle-2.mp4"
    if not sample_video.exists():
        sample_video = PROJECT_ROOT / "outputs" / "verification" / "real_coco_product_sequence.mp4"

    tmpdir = Path(tempfile.mkdtemp(prefix="visionextract_v3_smoke_"))
    try:
        tp = tmpdir
        db_file = tp / "clean_release.db"
        storage_dir = tp / "storage"
        db_url = f"sqlite:///{db_file.as_posix()}"

        env = os.environ.copy()
        env["VISIONEXTRACT_DATABASE_URL"] = db_url
        env["VISIONEXTRACT_STORAGE_DIR"] = str(storage_dir)
        env["VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE"] = "true"
        env["VISIONEXTRACT_API_AUTH_TOKEN"] = "v3-release-smoke-token"
        env["VISIONEXTRACT_SESSION_SECRET"] = "v3-release-smoke-hmac-secret"
        env["VISIONEXTRACT_WORKER_POLL_INTERVAL_SEC"] = "0.2"
        env["VISIONEXTRACT_CORS_ALLOW_ORIGINS"] = '["http://127.0.0.1:5173"]'

        # 1. Clean DB migration
        subprocess.run(
            [str(PYTHON_EXE), "-m", "alembic", "upgrade", "head"],
            cwd=str(PROJECT_ROOT),
            env=env,
            check=True,
        )
        cur = subprocess.run(
            [str(PYTHON_EXE), "-m", "alembic", "current"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        print("[1/5] Clean Alembic migration:", cur.stdout.strip().splitlines()[-1])

        # 2. Fail-closed check
        bad_env = env.copy()
        bad_env.pop("VISIONEXTRACT_API_AUTH_TOKEN", None)
        fc = subprocess.run(
            [
                str(PYTHON_EXE),
                "-c",
                "from backend.app.main import validate_public_security_policy; validate_public_security_policy()",
            ],
            cwd=str(PROJECT_ROOT),
            env=bad_env,
            capture_output=True,
            text=True,
        )
        assert fc.returncode != 0, "Expected fail-closed startup rejection without token"
        print("[2/5] Fail-closed public security policy enforced")

        # 3. Live Uvicorn clean startup
        port = _get_free_port()
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                str(PYTHON_EXE),
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
        )
        try:
            with httpx.Client(base_url=base, timeout=30.0) as client:
                health = None
                for _ in range(80):
                    try:
                        r = client.get("/api/v1/system/health")
                        if r.status_code == 200:
                            health = r.json()
                            break
                    except Exception:
                        pass
                    time.sleep(0.25)
                assert health is not None and health["status"] == "ok", f"Health check failed: {health}"
                assert health["review_auth_enforced"] is True and health["worker_running"] is True
                assert health["yolo_checkpoint_exists"] is True
                print(
                    "[3/5] Clean Uvicorn startup healthy:",
                    {
                        "cuda": health["cuda_available"],
                        "mode": health["detector_mode"],
                        "worker": health["worker_running"],
                        "auth": health["review_auth_enforced"],
                    },
                )

                # Verify unauthenticated upload/export blocked
                assert client.get("/api/v1/exports/catalog.json").status_code == 401

                # Authenticate session cookie + CSRF & verify X-API-Token header access
                auth_r = client.post("/api/v1/auth/session", json={"token": "v3-release-smoke-token"})
                assert auth_r.status_code == 200
                api_headers = {"X-API-Token": "v3-release-smoke-token"}

                # 4. Upload & process real video
                with sample_video.open("rb") as f:
                    r_up = client.post(
                        "/api/v1/videos/upload",
                        headers=api_headers,
                        files={"file": (sample_video.name, f, "video/mp4")},
                        data={"catalog_mode": "packaged_products"},
                    )
                assert r_up.status_code == 202, r_up.text
                up_payload = r_up.json()
                jid = int(up_payload["job"]["id"])

                job_data = None
                for _ in range(180):
                    rj = client.get(f"/api/v1/jobs/{jid}", headers=api_headers)
                    assert rj.status_code == 200
                    job_data = rj.json()
                    if job_data["status"] in ("COMPLETED", "FAILED"):
                        break
                    time.sleep(0.5)
                assert job_data is not None and job_data["status"] == "COMPLETED", job_data

                prods_payload = client.get(f"/api/v1/products?video_job_id={jid}", headers=api_headers).json()
                items = prods_payload if isinstance(prods_payload, list) else prods_payload["items"]
                cats = sorted(p["category"] for p in items)
                print(
                    f"[4/5] Upload & V3 processing COMPLETED (job={jid}, "
                    f"time={job_data['processing_time_sec']}s, products={len(items)}, categories={cats})"
                )
                if sample_video.name == "bottle-2.mp4":
                    assert cats == ["bottle", "unidentified_product"], f"Unexpected categories: {cats}"
                assert len(items) >= 1

                # 5. Catalog exports (JSON, CSV, ZIP)
                ex_json = client.get("/api/v1/exports/catalog.json", headers=api_headers)
                ex_csv = client.get("/api/v1/exports/catalog.csv", headers=api_headers)
                ex_zip = client.get("/api/v1/exports/assets.zip", headers=api_headers)
                assert ex_json.status_code == 200 and len(ex_json.json()["products"]) == len(items)
                assert ex_csv.status_code == 200 and len(ex_csv.content) > 100
                assert ex_zip.status_code == 200
                with zipfile.ZipFile(io.BytesIO(ex_zip.content)) as zf:
                    zip_names = zf.namelist()
                assert len(zip_names) >= len(items)
                print(
                    f"[5/5] Catalog exports verified: JSON={len(ex_json.json()['products'])} products, "
                    f"CSV={len(ex_csv.content)} bytes, ZIP={len(zip_names)} files"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        import shutil
        time.sleep(0.3)
        shutil.rmtree(tmpdir, ignore_errors=True)
    print("[PASS] VisionExtract V3 clean-environment release smoke test succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
