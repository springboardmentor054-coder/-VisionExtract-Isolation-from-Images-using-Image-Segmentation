# VisionExtract 2.0 — Deployment Feasibility, Architecture & Security Guide

## 1. Empirical Resource Measurements

Measured directly by `backend/scripts/measure_deployment_resources.py` (`outputs/verification/deployment_feasibility_metrics.json`):

| Metric | Measured Value | Environment Notes |
| :--- | :--- | :--- |
| **Backend Cold Import Startup** | `7.475 s` | FastAPI + SQLAlchemy + PyTorch init |
| **RSS RAM (FastAPI Only)** | `511.13 MB` | Before loading vision weights |
| **RSS RAM (YOLO + ResNet34–U-Net Loaded)** | `733.33 MB` | YOLOv8n-seg + ResNet34–U-Net 256px |
| **RSS RAM (+ EasyOCR Loaded)** | **`763.52 MB`** | Full inference stack active |
| **CUDA VRAM Allocated** | `217.04 MB` | NVIDIA GeForce RTX 4050 Laptop GPU |
| **GPU Single-Frame Inference** | `123.79 ms` | YOLOv8n-seg + ResNet34–U-Net |
| **CPU Single-Frame Inference** | `293.70 ms` | Fallback 16-core CPU mode |
| **6-Frame E2E Video Processing** | `1.21 s` | Detection + Tracking + Segmentation |
| **Checkpoint Bundle Size** | `715.84 MB` | All 6 checkpoints in `checkpoints/` |
| **Built React SPA Size (`frontend/dist`)** | `0.71 MB` | Static HTML/JS/CSS chunks |

---

## 2. Free Cloud Tier Feasibility Analysis

| Platform / Option | Free Tier Limits | Feasibility Verdict |
| :--- | :--- | :--- |
| **Render Free Web Service** | `512 MB RAM`, ephemeral disk | **Infeasible for ML inference:** Loaded backend requires `763.52 MB` RSS (>512 MB OOM crash). Viable only as API gateway in a split architecture. |
| **Hugging Face Spaces (CPU Basic)** | `16 GB RAM`, 2 vCPU, Docker container | **Feasible:** `16 GB >> 764 MB` RSS; ~294 ms/frame CPU inference + Nginx serving `frontend/dist` (`0.71 MB`). |
| **Vercel / Netlify (Frontend Only)** | Static SPA CDN | **Feasible for frontend:** Requires public backend URL (API cannot live on Vercel Python serverless due to 250 MB bundle & PyTorch size). |
| **Split Architecture (Cloud UI/API + Local GPU Worker)** | Public SPA + Public Auth API + Private GPU worker | **Feasible for heavy GPU demos:** Local GPU machine polls authenticated API queue without exposing local ports via unauthenticated tunnels. |

---

## 3. Container & Deployment Files

Ready-to-deploy reproducible artifacts verified on disk:
- [backend/Dockerfile](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/Dockerfile): Python 3.10 slim container with OpenCV system libraries, Alembic migration startup, and `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true`.
- [frontend/Dockerfile](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/Dockerfile) & [frontend/nginx.conf](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/nginx.conf): Multi-stage Vite build served by Nginx with `/api/` reverse proxy and 500 MB upload support.
- [docker-compose.yml](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docker-compose.yml): Full two-service stack with persistent named `visionextract_storage` volume.
- [render.yaml](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/render.yaml): Blueprint configuration for API deployment (requires external secret env vars).
- [.env.example](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/.env.example): Template of environment variables (zero secrets committed to Git).

---

## 4. Security Hardening Controls

1. **Fail-Closed Public Startup:** `validate_public_security_policy()` refuses startup if `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true` without `VISIONEXTRACT_API_AUTH_TOKEN`.
2. **Comprehensive Endpoint Protection (`security.py` + `auth.py`):**
   - All mutating endpoints (`POST /videos/upload`, `POST /jobs`, `POST /jobs/{id}/retry`, `POST /products`, `POST /observations`, `POST /assets`, `PATCH /products/{id}`, and `/review/*`) require authentication whenever `VISIONEXTRACT_API_AUTH_TOKEN` or `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE` is enabled.
   - Catalog exports (`/exports/*`) and file downloads (`/assets/{id}/file`) are also gated by default (`VISIONEXTRACT_PROTECT_EXPORTS_AND_ASSETS=true`).
3. **Cookie-Based Browser Sessions without Frontend Secret Leakage:** Browser operators sign in via `POST /api/v1/auth/session`, exchanging the token for an HMAC-SHA256 signed `HttpOnly`, `SameSite=Lax` cookie (`ve_session`), so no credential is stored in Vite `VITE_*` variables or `localStorage`.
4. **Database & Path Traversal Prevention:** `resolve_safe_asset_path()` enforces directory containment within `storage/` or `outputs/` and explicitly blocks `.db`, `.sqlite*`, `.env`, `.pth`, `.pt`, and `.py` extensions with `HTTP 403`.
5. **Upload Validation:** Extension allow-list (`.mp4/.mov/.avi/.mkv`), binary container magic-byte inspection, OpenCV container verification, and 500 MB byte cap (`HTTP 413`).
6. **Production Docs Suppression:** Swagger/ReDoc/OpenAPI routes disable automatically when `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true` and `VISIONEXTRACT_DEBUG=false`.

---

## 5. Exact Public Deployment Status & Blocker

Live public cloud deployment could not be completed autonomously from this workspace because:
1. **No authenticated cloud provider CLIs or tokens** (`hf`/`huggingface-cli`, `vercel`, `netlify`, `railway`, `flyctl`) or plugin accounts are present in this environment.
2. **Docker Desktop daemon** is not currently running on the host (`//./pipe/docker_engine` unavailable).

**To deploy publicly with zero code changes:**
1. Push the branch (`feat/production-catalog-platform`) to GitHub or create a Hugging Face Docker Space (`16 GB` RAM free tier).
2. Configure secrets `VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true`, `VISIONEXTRACT_API_AUTH_TOKEN=<strong-random-token>`, `VISIONEXTRACT_SESSION_SECRET=<strong-hmac-key>`, and `VISIONEXTRACT_CORS_ALLOW_ORIGINS=["https://<your-space-url>"]`.
3. Build & run `docker-compose.yml` or push `backend/Dockerfile` + `frontend/Dockerfile`.
