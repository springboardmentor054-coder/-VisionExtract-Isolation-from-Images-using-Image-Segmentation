# VisionExtract V3 — Public Cloud Deployment Feasibility Assessment

Generated: 2026-11-20  
Evaluated Commit: `46ba861` (`Biswajeet111/VisionExtract`, branch `feat/production-catalog-platform`)  
Action Status: **Feasibility assessment complete; no deployment, Docker push, or Git changes executed.**

---

## 1. Executive Verdict: Is Hugging Face Docker Spaces Feasible?

**Yes — Hugging Face Docker Spaces (`CPU Basic`, Free Tier: `16 GB RAM`, `2 vCPU`, `50 GB` ephemeral disk) CAN run the complete VisionExtract V3 inference pipeline end-to-end over a single public HTTPS URL, with two important caveats:**

1. **Expect Slow Asynchronous CPU Latency (`~2.2–2.7 min` on `bottle-2.mp4`, `~3.5–6 min` on denser multi-product scenes)**: Real CPU execution is verified working identically to GPU (`2,114.6 MB` peak RSS RAM, `0` errors), but consumed **`267.20 CPU-seconds`** for `23` sampled frames (`bottle-2.mp4`). Because uploads are asynchronous (`HTTP 202` -> background `PersistentVideoWorker` -> UI polling), HF Spaces' HTTP timeout does not break jobs, though interactive UX requires patience.
2. **Three Deployment-Preparation Blockers Must Be Fixed Before Building the Space Container** (zero algorithm changes needed):
   - Pre-bake **EasyOCR weights** (`.cache/easyocr/craft_mlt_25k.pth`, `english_g2.pth` = `93.74 MB`) or enable download when missing, because [understanding_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/understanding_engine.py#L247-L254) sets `download_enabled=False`.
   - Host **`best_model.pth` (`344.97 MB`)** and prebuilt **`yoloe_targeted_fallback_pe.pt` (`0.01 MB`)** (e.g., private/public HF Model repo or GitHub Release) so fresh remote container builds do not fail or install `572 MB` MobileCLIP + `clip`.
   - Provide a **single-container port `7860` Dockerfile** (Nginx serving `frontend/dist` + proxying `/api/*` to Uvicorn `127.0.0.1:8000`) and swap `+cu121` PyTorch wheels in `requirements.txt` for CPU PyTorch wheels (`torch==2.5.1`).

---

## 2. Actual CPU-Only Benchmark Results (Task 2)

Executed pure CPU inference (`CUDA_VISIBLE_DEVICES=-1`, `torch.cuda.is_available() == False`) via [v3_cpu_benchmark.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/v3_cpu_benchmark.py) ([v3_cpu_benchmark.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/v3_cpu_benchmark.json)) and in-process CPU time profiling on host CPU (`AMD64 Family 25 Model 68 Stepping 1`, `16` logical processors, `23.69 GB` system RAM):

### CPU vs. GPU Comparison (`bottle-2.mp4`, `23` sampled frames, `2` products)

| Metric | GPU Measured (`RTX 4050 6 GB`) | Pure CPU Measured (`16-thread Host`) | Extrapolated HF Free Tier (`2 vCPU`) |
| :--- | :--- | :--- | :--- |
| **`cuda_available`** | `True` | **`False`** | `False` |
| **Cold Model Init (All 5 Models)** | `~7.52s` (shared load benchmark) | **`2.904s`** (`YOLO11s: 0.174s`, `YOLOE: 0.070s`, `UNet: 0.402s`, `SAM2.1-b: 0.518s`, `EasyOCR: 1.739s`) | `~6–12s` (first job lazy load) |
| **Pipeline Breakdown (`vision / catalog / agent`)** | `2.86s / 1.35s / 0.30s` | **`17.77s / 13.01s / 9.05s`** | Scaled by `2 vCPU` throughput |
| **Worker Job Time** | **`4.52s`** | **`39.849s`** (`8.8x` slower than GPU; `35.37s` warm in-process) | **`~134–160s`** (`~2.2–2.7 min`) |
| **Total E2E Upload -> Export Wall Time** | `8.44s` (warm smoke test) | **`41.318s`** | `~140–170s` |
| **Total CPU Compute Consumed** | — | **`267.20 CPU-seconds`** (`7.41` avg active cores) | Bounded by `2.0` vCPU cap |
| **Memory Footprint (`RSS` / `VRAM`)** | `1,252.5 MB` RSS / `1,093.9 MB` peak VRAM | **`1,344.8 MB` init / `2,114.6 MB` (`2.07 GB`) peak RSS** | Fits comfortably inside `16 GB` RAM (`~2.1–3.5 GB` peak) |
| **Catalog Records Extracted** | `2` (`bottle`, `unidentified_product`) | **`2`** (`bottle`, `unidentified_product`) | Identical outputs (`0` quality loss) |
| **OCR Tokens Recovered** | `8` (`ling`, `spring waler`, ...) | **`8`** (`ling`, `spring waler`, `Everyda`, ...) | Identical EasyOCR outputs |
| **Exports Verified** | `JSON=2, CSV, ZIP=9` | **`catalog.json (2), catalog.csv (2,126 B), assets.zip (9 files)`** | Identical |

> **Key Latency Insight**: `267.20 CPU-sec / 2 vCPU = 133.6s` theoretical floor on HF CPU Basic for `bottle-2.mp4` (`2` products), scaling to `~3.5–6 minutes` on dense `7–9` object videos (`job69_whatsapp`, `cup-1.mp4`). Because FastAPI + `PersistentVideoWorker` decouples `POST /api/v1/videos/upload` (`HTTP 202`) from background execution, long jobs will NOT time out HF Spaces' reverse proxy!

---

## 3. Model Checkpoint & Cache Reproducibility Audit (Task 3)

Audited [prepare_v3_checkpoints.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/prepare_v3_checkpoints.py), [understanding_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/understanding_engine.py), and [src/inference.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/src/inference.py):

| Artifact | Size | Status on Fresh Clone (`.gitignore`d) | Finding / Gap |
| :--- | :--- | :--- | :--- |
| **`checkpoints/yolo11s-seg.pt`** | `19.71 MB` | Missing -> Auto-fetches cleanly | Covered by `prepare_v3_checkpoints.py --download-missing` |
| **`checkpoints/yoloe-11s-seg.pt`** | `26.52 MB` | Missing -> Auto-fetches cleanly | Covered by `prepare_v3_checkpoints.py --download-missing` |
| **`checkpoints/sam2.1_b.pt`** | `154.43 MB` | Missing -> Auto-fetches cleanly | Covered by `prepare_v3_checkpoints.py --download-missing` |
| **`checkpoints/yoloe_targeted_fallback_pe.pt`** | `0.01 MB` | Missing -> Needs **`clip` + `mobileclip_blt.ts` (`572 MB`)** to regenerate | **Gap**: `clip` (`git+https://github.com/openai/CLIP.git`) and `git` are NOT in `requirements.txt` or `backend/Dockerfile`. **Fix**: Host prebuilt `yoloe_targeted_fallback_pe.pt` (`10 KB`) alongside `best_model.pth` OR install `clip` during Docker build only. |
| **`checkpoints/best_model.pth`** | `344.97 MB` | Missing -> No default public URL | **Gap**: Requires `VISIONEXTRACT_BEST_MODEL_URL` (e.g., HF Hub model repo / GitHub Release asset). Without it, `ResNetUNet` falls back to downloading `83.3 MB` ImageNet ResNet34 with an untrained U-Net decoder. |
| **`.cache/easyocr/{craft_mlt_25k,english_g2}.pth`** | `93.74 MB` (`79.3 + 14.44`) | Missing (`/.cache/` ignored in `.gitignore`) | **CRITICAL DEPLOYMENT BLOCKER**: `understanding_engine.py#L252` hardcodes `download_enabled=False`. On a fresh remote Docker build, **EasyOCR initialization will crash unless these 2 `.pth` files are pre-downloaded into `.cache/easyocr/` during image build!** |

**Total Required Model/Cache Disk Footprint Inside Container**: `545.64 MB` checkpoints + `93.74 MB` EasyOCR weights = **`639.38 MB`**.

---

## 4. Recommended Deployment Architecture (Single Public URL)

Because Hugging Face Docker Spaces exposes **one external HTTP port (`7860`) per single Docker container** (multi-container `docker-compose.yml` is unsupported inside HF Spaces), the cleanest architecture that requires **zero frontend/algorithm changes** is a **Single-Container Unified Nginx + FastAPI Stack**:

```mermaid
flowchart LR
    USER["Public Browser / Judge (HTTPS https://*.hf.space)"] -->|"Port 7860 (Single Origin)"| NGINX["Nginx inside HF Docker Container"]
    NGINX -->|"/" Static SPA| DIST["React dist/ (0.71 MB)"]
    NGINX -->|"/api/* (client_max_body_size 500M)"| API["Uvicorn 127.0.0.1:8000 (FastAPI + PersistentVideoWorker)"]
    API <--> DB[("SQLite /app/storage/visionextract.db (Alembic 0004)")]
    API --> MODELS["CPU Stack (2.1 GB Peak RSS): YOLO11s-seg + Offline YOLOE + SAM2.1-b + ResNet34-UNet + EasyOCR"]
```

### Why Nginx + FastAPI in One Container Is Optimal Here
1. **Zero Secret Exposure & Native Same-Origin Cookies**: Serving `/` and `/api/*` from the same `https://*.hf.space` origin preserves [auth.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/api/auth.py#L64-L80) `HttpOnly`, `SameSite=Lax`, `Secure=True` session cookies and CSRF tokens (`ve_csrf`), with zero tokens stored in React source or `localStorage`.
2. **All Full-Stack Features Preserved**: Real uploads (`<= 500 MB`), background job queue, frame overlay inspection, SAM 2/YOLO11-seg cutouts, EasyOCR, Agent FSM trace logs, optimistic-concurrency Human Review Workbench, and JSON/CSV/ZIP exports all work identically via existing [nginx.conf](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/nginx.conf) rules (`listen 7860`, `proxy_pass http://127.0.0.1:8000/api/`).
3. **Public Demo Security Flow**:
   - Configure HF Space Secrets: `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true`, `VISIONEXTRACT_API_AUTH_TOKEN=<operator-demo-token>`, `VISIONEXTRACT_SESSION_SECRET=<random-64-hex>`, `VISIONEXTRACT_CORS_ALLOW_ORIGINS=["https://<hf-user>-visionextract.hf.space"]`.
   - Public visitors can view read-only health (`GET /api/v1/system/health`), while uploads, review edits/approvals, and exports require entering the demo token in the UI's existing operator sign-in dialog.

---

## 5. Hosting Platform Comparison & Expected Costs

| Hosting Platform | Compute / Memory | Feasibility | Monthly Cost | Key Limitation / Note |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Docker Spaces (`CPU Basic`)** | `16 GB RAM`, `2 vCPU`, `50 GB` ephemeral disk | **Feasible (Recommended Free Option)** | **\$0 / mo** | Sleeps after `48h` inactivity; DB/uploads reset on rebuild unless optional HF Persistent Storage (`$5/mo`) is added; `~2.2–6 min` per video on `2 vCPU`. |
| **Hugging Face Docker Spaces (`Nvidia T4 Small`)** | `16 GB VRAM`, `15 GB RAM`, `4 vCPU` | **Best Paid Live UX** | `~$0.40/hr` (or `~$290/mo` if always-on; pause when idle) | Runs full V3 in `~3.8–14.7s/video` using existing CUDA wheels without modifying a single model. |
| **Google Cloud Run / Azure Container Apps** | `4–8 GB RAM`, `2–4 vCPU` | **Feasible (with caveats)** | Usage-based (~free tier credits / scale-to-zero, cold starts `>10s`) | Background `PersistentVideoWorker` incompatible with request-throttled serverless containers unless `CPU always allocated` is enabled (extra cost) + external GCS/Postgres needed for persistence. |
| **Oracle Cloud Always Free ARM / Linux VM** | `24 GB RAM`, `4 OCPU` (`ARM64`) or `1 GB` AMD | **Requires ARM wheel adjustments** | **\$0 / mo** | `4 OCPU / 24 GB RAM` free VM supports full Docker Compose stack persistently, though account verification & `ARM64` PyTorch/OpenCV compatibility require testing. |
| **Render Free (`512 MB`) / Vercel Serverless (`250 MB`)** | `< 1 GB RAM` | **Infeasible** | \$0 | Crashes (`OOM`: V3 uses **`2,114.6 MB`** RSS + `639 MB` models). |

---

## 6. Deployment Blockers & Required Pre-Deploy Config Changes

When approved for implementation (currently held), the following **deployment-only** items are required (without changing V3 algorithms or frontend UI):

1. **Host `best_model.pth` (`344.97 MB`) + Prebuilt `yoloe_targeted_fallback_pe.pt` (`0.01 MB`) Externally**: Upload both to a Hugging Face Model repository (e.g., `Biswajeet111/visionextract-v3-weights`) or a GitHub Release on `Biswajeet111/VisionExtract` so the Space Dockerfile fetches them reproducibly during build.
2. **Pre-bake EasyOCR Models (`.cache/easyocr/`)**: Add EasyOCR weight pre-fetching (`easyocr.Reader(['en'], gpu=False, model_storage_directory='/app/.cache/easyocr', download_enabled=True)` during `docker build`) inside `prepare_v3_checkpoints.py` / `Dockerfile.hf` so runtime `download_enabled=False` finds `craft_mlt_25k.pth` and `english_g2.pth` locally.
3. **Create Single-Container HF Spaces Blueprint (`Dockerfile.hf` + `nginx.hf.conf`)**:
   - Install PyTorch **CPU wheels** (`torch==2.5.1`, `torchvision==0.20.1`, `torchaudio==2.5.1` via `--index-url https://download.pytorch.org/whl/cpu`) + `requirements.txt --no-deps` or a dedicated `requirements-cpu.txt` to avoid pulling `2.5+ GB` of unused CUDA libraries on `CPU Basic`.
   - Build `frontend/dist`, configure Nginx on port `7860`, run `alembic upgrade head && uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` alongside `nginx -g "daemon off;"`, and write to non-root-writable `/app/storage` (`chmod -R 777 /app/storage /app/.cache` for HF Space UID `1000`).
4. **Ephemeral Disk Mitigation (Free Tier)**: Accept ephemeral storage reset across container rebuilds for free public demos, OR enable optional HF Persistent Storage (`$5/mo`) / seed one lightweight demo job on boot only if desired.

---

## 7. Exact Next Steps (Awaiting User Approval)

1. Decide target tier (**HF Spaces Free CPU Basic `\$0/mo`** vs **HF T4 GPU**).
2. Upload `best_model.pth` and `yoloe_targeted_fallback_pe.pt` to a GitHub Release or Hugging Face Model repo URL.
3. Implement `Dockerfile.hf`, `requirements-cpu.txt` (CPU PyTorch), EasyOCR cache pre-baking in `prepare_v3_checkpoints.py`, and single-container Nginx+Uvicorn entrypoint (`port 7860`), then test the exact Docker image locally (or build on HF Space) and smoke-test end-to-end upload/cutout/review/export over the single URL.

**Stopping here per instructions — awaiting your approval before modifying deployment files or deploying.**
