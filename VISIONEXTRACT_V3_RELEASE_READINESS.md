# VisionExtract V3 — Release Candidate & Deployment Readiness Report

Generated: 2026-11-20  
Release Candidate Scope: VisionExtract V3 (`yolo11s-seg.pt` + selective offline `yoloe-11s-seg.pt` + `sam2.1_b.pt` + `botsort_sparse.yaml` + EasyOCR + ResNet34-UNet/Identity/Agent stack)  
Git Push / Cloud Deploy Status: **Held locally as requested (not pushed to GitHub or deployed).**

---

## 1. Frozen V3 Model Configuration & Rollback Controls

The verified V3 defaults are frozen across [config.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/config.py#L58-L81) and [.env.example](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/.env.example#L19-L27):

| Setting Key / Env Variable (`VISIONEXTRACT_*`) | Frozen V3 Value | Role | Rollback to V2 |
| :--- | :--- | :--- | :--- |
| `DETECTOR_MODE` | `"coco_seg"` | Primary COCO-80 detector + instance mask | Unchanged (or `"hybrid_detector_segmenter"` / `"retail_seg"`) |
| `YOLO_SEG_CHECKPOINT` | `checkpoints/yolo11s-seg.pt` | Primary detector + segmenter | Unchanged (legacy `yolov8n-seg.pt` preserved) |
| `YOLO_TRACKER_CONFIG` | `botsort_sparse.yaml` | `sparseOptFlow` CMC (`track_high=0.18`, `match=0.90`) | Unchanged |
| `YOLO_DEFAULT_CONF` / `YOLO_DEFAULT_IOU` | `0.20` / `0.55` | Confidence & NMS IoU thresholds | Unchanged |
| `DEFAULT_MAX_SAMPLED_FRAMES` | `24` (at `target_fps=4.0`) | Uniform video sampling budget | Unchanged |
| `ENABLE_SAM2_REFINEMENT` | `true` (`checkpoints/sam2.1_b.pt`) | Representative frame cutout refinement | Set `false` to use ResNet34-UNet + YOLO blend |
| `ENABLE_OPENVOCAB_FALLBACK` | `true` (`checkpoints/yoloe-11s-seg.pt`, `conf=0.25`) | Every-2nd-frame offline YOLOE probe (`>=2` hits) | **Set `false`** to revert to COCO-80 only |
| `ENABLE_V3_RECONCILIATION` | `true` | Weighted class voting + `unidentified_product` gate + mask arbitration + dual-pass EasyOCR | **Set `false`** to revert to V2 behavior |

---

## 2. Repository Hygiene & Security Audit

| Audit Check | Finding & Action Taken |
| :--- | :--- |
| **Hardcoded Secrets / Credentials** | Scanned `backend/**/*.py`, `frontend/src/**/*.ts*`, and `.env*` — **0 hardcoded passwords, API keys, or private tokens** present in tracked code. Public deployments fail closed unless `VISIONEXTRACT_API_AUTH_TOKEN` is supplied via environment variables ([main.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/main.py#L56-L62)). |
| **Git Ignore Coverage** | Verified [.gitignore](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/.gitignore#L1-L37) ignores `venv/`, `data/` (`~20.6 GB`), `checkpoints/` (`1,570.5 MB`), `storage/`, `.cache/` (`752.2 MB`), `runs/` (`232.3 MB`), `outputs/verification/`, `frontend/dist/`, `frontend/playwright-report/`, `frontend/test-results/`, `*.db`, and `.env*` (except `.env.example`). |
| **Docker Build Context** | Added [.dockerignore](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/.dockerignore) (previously missing) to exclude `data/`, `venv/`, `node_modules/`, `runs/`, `.cache/huggingface/`, `outputs/`, `storage/`, and non-V3 checkpoints — cutting local Docker build context from `~30 GB` down to the active code + `~545.6 MB` V3 runtime weights. |
| **Orphan Temporary Artifacts** | Removed `21` orphan `*_phase4_http_test_*` / `*_e2e_upload_*` temporary `.mp4` files (`6.16 MB`) from `storage/videos/`. Preserved `storage/visionextract.db` (`9` jobs incl. `#69`, `#74`, `#75`, `#85`), `1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4`, original checkpoints, `data/`, and all verification reports. |
| **Remaining Local Training Caches** | `.cache/huggingface/` (`~689 MB` GroundingDINO evaluated/rejected in V3 Phase 2), `data/` (`~20.6 GB`), and `runs/` (`232.3 MB`) remain `.gitignore`d locally and are excluded from production containers via `.dockerignore`. |

---

## 3. Verified Dependencies & Clean Installation Instructions

### Runtime Dependency Verification
Verified live in `venv`:
- **Python**: `3.10.11` | **PyTorch**: `2.5.1+cu121` | **Torchvision**: `0.20.1+cu121` | **Ultralytics**: `8.4.215` | **EasyOCR**: `1.7.2` | **FastAPI**: `0.162.5` | **SQLAlchemy**: `2.0.57` | **Alembic**: `1.20.1`
- **Node.js / npm**: `v24.13.0` / `npm 11.6.2` (`React 18.3.1`, `Vite 6.0.3`, `TypeScript 5.6.3`)
- **Offline Runtime Independence**: Verified in clean import test (`backend.app.config` + `YOLOE` + offline `yoloe_targeted_fallback_pe.pt` + `SAM` + `EasyOCR`): **runtime V3 inference does NOT import `clip` or `transformers`** (`clip: False`, `transformers: False`). `clip` + `mobileclip_blt.ts` are required *only* if regenerating `yoloe_targeted_fallback_pe.pt` from custom prompts.
- **Fix Applied**: Added `--extra-index-url https://download.pytorch.org/whl/cu121` to [requirements.txt](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/requirements.txt#L1-L5) so `torch==2.5.1+cu121` installs cleanly without PyPI resolution failure.

### Clean Installation Commands

```powershell
# 1. Backend Environment (GPU / CUDA 12.1)
python -m venv venv
.\venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# 1b. CPU-only Server Alternative (e.g., Linux server / HF CPU Docker):
# Replace PyTorch CUDA wheels before or instead of cu121:
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
# pip install -r requirements.txt --no-deps  (or unpin +cu121 in requirements.txt)

# 2. Fetch & Verify V3 Model Checkpoints (545.64 MB active runtime set)
python backend/scripts/prepare_v3_checkpoints.py --download-missing

# 3. Frontend Build Dependencies
Set-Location frontend
npm ci
npm run build
Set-Location ..
```

---

## 4. Reproducible Model Checkpoint Manifest

Verified via [prepare_v3_checkpoints.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/prepare_v3_checkpoints.py) (`--verify-only` returned `[ OK ]` for `5/5` files):

| File (`checkpoints/`) | Size | SHA-256 | Reproducible Source |
| :--- | :--- | :--- | :--- |
| **`yolo11s-seg.pt`** | `19.71 MB` | `1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3` | Ultralytics auto-fetch (`YOLO('yolo11s-seg.pt')`) |
| **`yoloe-11s-seg.pt`** | `26.52 MB` | `8E439445C87338B79D9CE21DEC109F4621E26DF67E94D26EA1A98C1E64DCE3E3` | Ultralytics auto-fetch (`YOLOE('yoloe-11s-seg.pt')`) |
| **`sam2.1_b.pt`** | `154.43 MB` | `F1A9CF2DD69D84BB463B5AD98246D03E2D47A130A9295DB0EC967E6CD95E2E47` | Ultralytics auto-fetch (`SAM('sam2.1_b.pt')`) |
| **`yoloe_targeted_fallback_pe.pt`** | `0.01 MB` | `7A4F57B0636D48B14895BDFACA7AAB3CB9A233460BB1DBFEB3BD5444F1A91D0F` | Generated via `YOLOE.get_text_pe(["electric kettle", "power adapter", "phone charger", "eyewear case"])` (`prepare_v3_checkpoints.py --download-missing`, requires `clip` + `mobileclip_blt.ts` once) |
| **`best_model.pth`** | `344.97 MB` | `E10F8BEB906424813A74DDCB2C017E3A3565CC2AD9E0F3EB8679D557D5677B79` | Repository baseline ResNet34-U-Net + 512-D embedding backbone (`Val IoU=0.6299`, should be attached as Release asset / Git LFS / mounted storage) |

> **Critical Packaging Note**: Because `checkpoints/` is excluded in `.gitignore`, fresh CI/Docker builds MUST either include `checkpoints/` built locally (`.dockerignore` now retains ONLY the 5 required V3/baseline runtime weights from `checkpoints/` while dropping unused weights!) or run `prepare_v3_checkpoints.py --download-missing` during image setup (plus mount/fetch `best_model.pth` & pre-baked EasyOCR English CRAFT/CRNN weights).

---

## 5. Clean-Environment Startup, DB Migrations & End-to-End Smoke Test

Verified in an isolated blank temporary directory via [v3_release_smoke_test.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/v3_release_smoke_test.py) (zero changes to production `storage/visionextract.db`):

### Database Initialization & Migration Steps
```powershell
copy .env.example .env
# Edit .env: set strong VISIONEXTRACT_API_AUTH_TOKEN and VISIONEXTRACT_SESSION_SECRET
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m alembic current
# Expected: 0004_phase4_agent_and_jobs (head)
```

- Clean blank SQLite migration ran `0001_initial_schema -> 0002_phase2_observation_fields -> 0003_phase3_identity_and_understanding -> 0004_phase4_agent_and_jobs (head)` cleanly.

### Live Smoke Test Results (`v3_release_smoke_test.py`)
1. `[1/5]` Clean Alembic migration -> **`0004_phase4_agent_and_jobs (head)`**.
2. `[2/5]` Fail-closed public policy -> verified `validate_public_security_policy()` blocks startup when `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true` without `VISIONEXTRACT_API_AUTH_TOKEN`.
3. `[3/5]` Clean Uvicorn startup + health -> `GET /api/v1/system/health` (`200`), `review_auth_enforced=True`, `worker_running=True`, `yolo_checkpoint_exists=True`; unauthenticated `GET /api/v1/exports/catalog.json` rejected with `HTTP 401`.
4. `[4/5]` Authenticated upload & V3 worker processing (`bottle-2.mp4`) -> `HTTP 202` -> **`COMPLETED` in `8.44s`** -> extracted **`2` products (`['bottle', 'unidentified_product']`)**.
5. `[5/5]` Export integrity -> **`catalog.json` (`2` products), `catalog.csv` (`2,112` bytes), `assets.zip` (`9` archived files)**.

### Prior Full Verification Baseline (Before Release Prep Edits)
- Backend pytest: **`58/58` passed** (`95.47s`).
- Frontend checks: **`tsc --noEmit`**, **`vite build` (`6.94s`)**, **Vitest `12/12` passed (`11.70s`)**.
- Playwright E2E: **All `12` workflow steps passed with `0` console/page errors**.

---

## 6. Deployment Resource Requirements (Measured V3 Footprint)

Measured directly on `RTX 4050 6 GB` / Python `3.10` / Windows `11`:

| Resource | Measured V3 Value | Production Recommendation |
| :--- | :--- | :--- |
| **Host Process RSS RAM (Full V3 Stack Loaded)** | **`1,252.5 MB` (`1.22 GB`)** *(YOLO11s-seg + YOLOE-11s-seg + ResNet34-UNet + SAM 2.1-b + EasyOCR)* | **`>= 4 GB` RAM minimum**, **`8–16 GB` RAM recommended** (headroom for OpenCV decoding & EasyOCR peak allocation) |
| **GPU VRAM (CUDA Loaded / Peak E2E)** | **`217.0 MB` idle loaded / `1,093.9 MB` peak inference** | **`>= 4 GB` VRAM CUDA GPU** (CPU fallback supported automatically) |
| **Disk Storage (Container / Runtime)** | `545.64 MB` V3 checkpoints + `0.71 MB` `frontend/dist` + EasyOCR cache (`~100 MB`) + PyTorch/CV libs (`~2.5–5.5 GB`) | **`>= 12–20 GB` persistent disk** (plus persistent volume for `/app/storage` SQLite DB, RGBA cutouts, uploaded videos) |
| **Cold Model Load Latency** | **`7.52s`** (sequential load across all 5 vision/OCR models) | Set container health check grace period `>= 15s` (note: YOLO/SAM2/EasyOCR load lazily on first job, so `/api/v1/system/health` passes immediately) |
| **Estimated Per-Video Processing Time** | **`3.76s–14.69s`** measured on GPU (`24` frames); CPU ~`2.4x–4x` slower (estimated from V2 single-frame `123.79 ms` GPU vs `293.70 ms` CPU in [DEPLOYMENT_AND_SECURITY.md](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docs/DEPLOYMENT_AND_SECURITY.md#L14-L15)) | Asynchronous background worker (`PersistentVideoWorker`) keeps HTTP uploads non-blocking (`HTTP 202`) |

---

## 7. Viable Deployment Options for Real V3 Backend Inference

| Option | Resources | Verdict | Notes |
| :--- | :--- | :--- | :--- |
| **Hugging Face Docker Spaces (CPU Basic or T4 GPU)** | CPU Basic: `16 GB` RAM, 2 vCPU (free); T4 Small: `16 GB` VRAM / `15 GB` RAM | **Recommended Cloud Option** | `16 GB` RAM comfortably fits the `1.25 GB` V3 RSS footprint; supports Docker (`backend/Dockerfile` + `frontend/Dockerfile` or unified container) with persistent `/app/storage`. CPU Basic runs slower without CUDA; T4 Space gives fast GPU inference. |
| **Cloud GPU VM / Self-Hosted Docker (`docker-compose.yml`)** | NVIDIA T4 / L4 / RTX GPU (`4+ GB` VRAM, `8+ GB` RAM) | **Best Overall Performance** | Directly uses [docker-compose.yml](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docker-compose.yml) with named `visionextract_storage` volume and NVIDIA Container Toolkit (`3.8–14.7s/video`). |
| **Cloud Containers (`Cloud Run`, `Azure Container Apps`, `ECS Fargate` `>= 4 GB` RAM)** | `4–8 GB` RAM, `2–4 vCPU`, persistent mount (GCS/EFS) | **Feasible (CPU mode)** | Must allocate `4+ GB` RAM (`4096 MiB`+) and persistent volume/external DB; adjust `requirements.txt` to CPU PyTorch wheels (`torch==2.5.1`) to keep image small. |
| **Split Architecture (`Vercel`/`Netlify` UI + Local/VM GPU Backend)** | Static SPA CDN + Private/Tunneled GPU FastAPI host | **Feasible for Live GPU Demo** | Zero cloud GPU cost; browser signs in against authenticated API via CORS + HMAC `HttpOnly` cookies. |
| **Render Free (`512 MB`) / Vercel Serverless (`250 MB` bundle)** | `< 1 GB` RAM | **Infeasible (Will Crash)** | Full V3 backend (`1,252.5 MB` RSS + `545 MB` weights) exceeds `512 MB` RAM limit immediately (`OOM`). |

---

## 8. Known Limitations & Remaining Blockers

### Technical & Model Limitations
1. **Inverted/Tilted Small Typography (`"INDIA OPTICALS"`)**: Upside-down (`~180°`) or sharply tilted low-resolution embossed lettering remains unread by `0°/90°/270°` EasyOCR (`product_name` remains grounded as `Unverified Identity` / `Unidentified Product`).
2. **Tightly Occluded Micro-Accessories**: Small items touching or hidden behind another foreground product (e.g., white USB charger behind `"INDIA OPTICALS"` eyewear case) can merge within a single detection box.
3. **Unlabeled Visually Similar Tableware Pairs**: Unbranded mugs (`cup_1`, `amb=16`) and transparent stemmed goblets (`cup_2`, `amb=15`) remain conservatively flagged `AMBIGUOUS_NEEDS_REVIEW` rather than auto-merged.

### Release & Cloud Deployment Blockers (Host Environment)
1. **CUDA Pin in `requirements.txt` for Non-GPU Docker Targets**: [requirements.txt](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/requirements.txt#L1-L5) currently pins `torch==2.5.1+cu121` matching the verified local RTX 4050 GPU environment; deploying to a CPU-only Linux container without NVIDIA drivers should swap `torch/torchvision/torchaudio` to standard PyTorch CPU wheels (`--index-url https://download.pytorch.org/whl/cpu`) to avoid multi-GB CUDA downloads.
2. **GitHub Push / Cloud Deployment Held**: No authenticated cloud provider CLI (`hf`, `vercel`, `flyctl`) or active Docker Engine daemon was invoked, and pushing to GitHub or deploying publicly is intentionally deferred pending user approval.
3. **Large Uncommitted Diff & Baseline Checkpoint Hosting**: `checkpoints/` (`best_model.pth` `344.97 MB` + runtime weights) is `.gitignore`d cleanly and must be attached as a GitHub Release artifact, cloud bucket, or Hugging Face asset when provisioning a fresh remote machine (via `prepare_v3_checkpoints.py --download-missing` + `best_model.pth`).
