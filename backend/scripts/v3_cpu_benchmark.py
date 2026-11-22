"""
VisionExtract V3 CPU-Only End-to-End Benchmark (`backend/scripts/v3_cpu_benchmark.py`).

Forces pure CPU execution (`CUDA_VISIBLE_DEVICES=-1`) on an isolated temporary DB + storage
and executes the full V3 pipeline (`bottle-2.mp4`: YOLO11s-seg + BoT-SORT + offline YOLOE
probe + ResNet34-UNet + SAM 2.1-b + Dual-Pass EasyOCR + Identity Engine + Agent FSM +
JSON/CSV/ZIP catalog exports).

Measures:
- Per-model & total cold initialization latency on CPU
- Full pipeline job completion time (vision_ms, catalog_ms, agent_ms, total_sec)
- Peak Process RSS memory (sampled continuously at 50ms intervals)
- Process CPU utilization % & total CPU time (user + system)
- Generated catalog records, asset files, and export byte/file counts
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Must be set before importing torch

import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import httpx
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
if not PYTHON_EXE.exists():
    PYTHON_EXE = Path(sys.executable)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _measure_cpu_model_init() -> dict:
    """Measure isolated CPU cold-load latency across all 5 runtime V3 models."""
    code = """
import os, json, time, psutil
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch, backend.app.config
from backend.app.services.yolo_service import YOLOSegmentationService
from backend.app.services.hybrid_segmentation_service import HybridSegmentationService
from backend.app.services.understanding_engine import ProductUnderstandingEngine

p = psutil.Process(os.getpid())
t_all = time.perf_counter()

t0 = time.perf_counter()
y = YOLOSegmentationService(detector_mode='coco_seg', device='cpu')
t_yolo = time.perf_counter() - t0

t0 = time.perf_counter()
y._get_openvocab_model()
t_yoloe = time.perf_counter() - t0

t0 = time.perf_counter()
h = HybridSegmentationService()
t_unet = time.perf_counter() - t0

t0 = time.perf_counter()
h._get_sam2_model()
t_sam2 = time.perf_counter() - t0

t0 = time.perf_counter()
u = ProductUnderstandingEngine(use_gpu=False)
_ = u.reader
t_ocr = time.perf_counter() - t0

total = time.perf_counter() - t_all
rss_mb = p.memory_info().rss / (1024 * 1024)
print(json.dumps({
    "cuda_available": torch.cuda.is_available(),
    "yolo11s_load_s": round(t_yolo, 3),
    "yoloe11s_load_s": round(t_yoloe, 3),
    "resnet34_unet_load_s": round(t_unet, 3),
    "sam2_1_b_load_s": round(t_sam2, 3),
    "easyocr_load_s": round(t_ocr, 3),
    "total_model_init_s": round(total, 3),
    "loaded_rss_mb": round(rss_mb, 1),
}))
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    res = subprocess.run(
        [str(PYTHON_EXE), "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    assert not torch.cuda.is_available(), "CPU benchmark failed to disable CUDA!"
    init_metrics = _measure_cpu_model_init()
    print("[CPU INIT]", init_metrics)

    sample_video = PROJECT_ROOT / "data" / "external" / "lasot" / "videos" / "bottle-2.mp4"
    tmpdir = Path(tempfile.mkdtemp(prefix="visionextract_cpu_bench_"))
    try:
        db_file = tmpdir / "cpu_bench.db"
        storage_dir = tmpdir / "storage"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["VISIONEXTRACT_DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
        env["VISIONEXTRACT_STORAGE_DIR"] = str(storage_dir)
        env["VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE"] = "true"
        env["VISIONEXTRACT_API_AUTH_TOKEN"] = "cpu-bench-token"
        env["VISIONEXTRACT_SESSION_SECRET"] = "cpu-bench-secret"
        env["VISIONEXTRACT_WORKER_POLL_INTERVAL_SEC"] = "0.2"

        subprocess.run(
            [str(PYTHON_EXE), "-m", "alembic", "upgrade", "head"],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            check=True,
        )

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

        ps_proc = psutil.Process(proc.pid)
        stop_evt = threading.Event()
        samples_rss_mb = []
        samples_cpu_pct = []

        def _monitor():
            try:
                ps_proc.cpu_percent(interval=None)
                while not stop_evt.is_set():
                    try:
                        # Include child processes if any
                        procs = [ps_proc] + ps_proc.children(recursive=True)
                        rss = sum(pr.memory_info().rss for pr in procs) / (1024 * 1024)
                        cpu = sum(pr.cpu_percent(interval=None) for pr in procs)
                        samples_rss_mb.append(rss)
                        samples_cpu_pct.append(cpu)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        break
                    time.sleep(0.15)
            except Exception:
                pass

        mon_thread = threading.Thread(target=_monitor, daemon=True)
        mon_thread.start()

        try:
            with httpx.Client(base_url=base, timeout=60.0) as client:
                health = None
                for _ in range(100):
                    try:
                        r = client.get("/api/v1/system/health")
                        if r.status_code == 200:
                            health = r.json()
                            break
                    except Exception:
                        pass
                    time.sleep(0.25)
                assert health is not None and health["cuda_available"] is False, health

                headers = {"X-API-Token": "cpu-bench-token"}
                t_e2e_start = time.perf_counter()
                with sample_video.open("rb") as f:
                    up = client.post(
                        "/api/v1/videos/upload",
                        headers=headers,
                        files={"file": (sample_video.name, f, "video/mp4")},
                        data={"catalog_mode": "packaged_products"},
                    )
                assert up.status_code == 202, up.text
                jid = int(up.json()["job"]["id"])

                job_data = None
                t_poll_start = time.perf_counter()
                while time.perf_counter() - t_poll_start < 600:
                    rj = client.get(f"/api/v1/jobs/{jid}", headers=headers)
                    job_data = rj.json()
                    if job_data["status"] in ("COMPLETED", "FAILED"):
                        break
                    time.sleep(0.5)
                e2e_wall_s = time.perf_counter() - t_e2e_start

                assert job_data is not None and job_data["status"] == "COMPLETED", job_data

                prods = client.get(f"/api/v1/products?video_job_id={jid}", headers=headers).json()
                ex_json = client.get("/api/v1/exports/catalog.json", headers=headers)
                ex_csv = client.get("/api/v1/exports/catalog.csv", headers=headers)
                ex_zip = client.get("/api/v1/exports/assets.zip", headers=headers)
                with zipfile.ZipFile(io.BytesIO(ex_zip.content)) as zf:
                    zip_files = zf.namelist()

                cpu_times = ps_proc.cpu_times()
                stop_evt.set()
                mon_thread.join(timeout=2.0)

                non_zero_cpu = [c for c in samples_cpu_pct if c > 5.0]
                report = {
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "video": sample_video.name,
                    "sampled_frames": job_data["sampled_frames"],
                    "cuda_available": health["cuda_available"],
                    "cpu_init": init_metrics,
                    "job_status": job_data["status"],
                    "job_processing_time_sec": round(float(job_data["processing_time_sec"]), 3),
                    "e2e_upload_to_done_sec": round(e2e_wall_s, 3),
                    "peak_process_rss_mb": round(max(samples_rss_mb), 1) if samples_rss_mb else 0.0,
                    "avg_active_cpu_percent_all_cores": round(sum(non_zero_cpu) / len(non_zero_cpu), 1) if non_zero_cpu else 0.0,
                    "peak_cpu_percent_all_cores": round(max(samples_cpu_pct), 1) if samples_cpu_pct else 0.0,
                    "process_cpu_time_sec": round(float(cpu_times.user + cpu_times.system), 2),
                    "catalog_products_count": len(prods),
                    "catalog_categories": [p["category"] for p in prods],
                    "ocr_texts": [p["detected_text_summary"] for p in prods],
                    "export_json_products": len(ex_json.json()["products"]),
                    "export_csv_bytes": len(ex_csv.content),
                    "export_zip_files_count": len(zip_files),
                    "export_zip_files": zip_files,
                }
                out_path = PROJECT_ROOT / "outputs" / "verification" / "v3_cpu_benchmark.json"
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print("[CPU BENCHMARK DONE]", json.dumps(report, indent=2))
        finally:
            stop_evt.set()
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        time.sleep(0.3)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
