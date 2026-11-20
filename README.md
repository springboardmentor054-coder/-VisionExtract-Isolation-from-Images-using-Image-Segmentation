# VisionExtract V3 — Autonomous Product Content & Catalog Intelligence Platform

**Tagline:** *Record Once. Build a Product Catalog.*

![VisionExtract Banner](docs/images/banner.png)

**VisionExtract V3** transforms raw real-world product videos into deduplicated, evidence-grounded product catalog records with transparent RGBA cutouts, multi-frame OCR attributes, semantic uncertainty gating, persistent worker execution, and human-in-the-loop review workflows.

---

## 1. Architecture & V3 Pipeline

```mermaid
flowchart LR
    UI["React 18 + Vite + Tailwind UI"] -->|"REST / XHR / HttpOnly Cookie"| API["FastAPI Backend (/api/v1)"]
    API -->|"Enqueue / Atomic Lock"| WORKER["PersistentVideoWorker"]
    API <--> DB[("SQLite + Alembic (0004 head)")]
    WORKER -->|"1. Sample & Track"| DET["YOLO11s-seg + BoT-SORT (sparseOptFlow)"]
    WORKER -->|"1b. Open-Vocab Probe (2nd frame)"| OV["Offline YOLOE-11s-seg + Cached PE"]
    WORKER -->|"2. Cutout Refinement & Arbitration"| SEG["SAM 2.1-b vs YOLO11-seg Quality Arbitration"]
    WORKER -->|"3. Dual-Pass Scaled OCR"| OCR["EasyOCR (0 deg Raw + CLAHE, 2x <280px, 90/270 fallback)"]
    WORKER -->|"4. Reconcile & Deduplicate"| ID["ResNet34 512-D Embeddings + Weighted Voting + unidentified_product"]
    WORKER -->|"5. Bounded FSM"| AGENT["ProductExtractionAgent"]
    AGENT --> DB
    WORKER --> FS[("storage/ RGBA Cutouts, Crops & Exports")]
```

### Key V3 Enhancements & Components
- **Video Ingestion & Uniform Sampling (`video_service.py`)**: Streaming OpenCV decode (`.mp4`, `.mov`, `.avi`, `.mkv`), magic-byte validation, SHA-256 duplicate-job detection, and `uniform_coverage=True` sampling (`24` frames @ `4.0 fps` default).
- **Detection, Open-Vocab Fallback & Tracking (`yolo_service.py`, `video_pipeline_service.py`)**:
  - Primary **`YOLO11s-seg`** (`coco_seg`, `conf=0.20`, `iou=0.55`) + **`BoT-SORT`** (`botsort_sparse.yaml`, `sparseOptFlow` CMC) with semantic product/context track splitting and dense flicker gating (`>= 0.72` on single-frame tracks).
  - Selective **`YOLOE-11s-seg`** offline open-vocabulary probe (`checkpoints/yoloe-11s-seg.pt` + [yoloe_targeted_fallback_pe.pt](checkpoints/yoloe_targeted_fallback_pe.pt)) on every 2nd sampled frame, confirming non-COCO products (`electric kettle`, `power adapter`, `phone charger`, `eyewear case`) across `>= 2` probe frames with zero extra false positives.
- **Segmentation Arbitration (`hybrid_segmentation_service.py`)**:
  - Evaluates **`SAM 2.1-b`** (`sam2.1_b.pt`) refinement on selected representative frames and compares explicit boundary Sobel alignment, contour solidity, and perimeter border leakage against `YOLO11s-seg` — preserving `yolo11_seg_guided` on border-truncated objects (`keyboard`, edge glassware) while protecting valid masks from legacy 384px U-Net retry overwrites (`extraction_agent.py`).
- **Dual-Pass Scaled EasyOCR & Uncertainty Reconciliation (`understanding_engine.py`, `identity_engine.py`, `catalog_intelligence_service.py`)**:
  - Runs dual `0°` (`raw` + `CLAHE`) OCR with `2x` bicubic upscaling for small crops (`< 280px`), `90°/270°` fallback only when `0°` is empty (`conf >= 0.35`, `>= 2` alphanumeric chars), and up to top-`3` sharpest track frame probing.
  - Weighted multi-frame category voting routes unverified low-confidence small proxies (`cell phone`, `remote`, `mouse`, `book` `< 0.55` without OCR) or conflicting classes safely to **`unidentified_product`** (`Needs Review`).
- **Rollback Controls**: All V3 upgrades remain toggleable via `VISIONEXTRACT_ENABLE_OPENVOCAB_FALLBACK=false` and `VISIONEXTRACT_ENABLE_V3_RECONCILIATION=false` (`config.py`).

Detailed system docs: [ARCHITECTURE.md](docs/ARCHITECTURE.md), [VISIONEXTRACT_V3_FINAL_OPTIMIZATION_REPORT.md](VISIONEXTRACT_V3_FINAL_OPTIMIZATION_REPORT.md), and [VISIONEXTRACT_V3_RELEASE_READINESS.md](VISIONEXTRACT_V3_RELEASE_READINESS.md).

---

## 2. Verified V3 Benchmarks (5 Real Evaluation Videos, RTX 4050 6 GB)

Measured identically in [v3_final_validation.json](outputs/verification/v3_final_validation.json) against V2 ([phase7_final_validation.json](outputs/verification/phase7_final_validation.json)):

| Metric | V2 Baseline | VisionExtract V3 |
| :--- | :--- | :--- |
| **Usable RGBA Cutouts** | `24 / 24` | **`25 / 25`** |
| **Peak CUDA VRAM** | `1,226.7 MB` | **`1,093.9 MB` (`-132.8 MB`)** |
| **WhatsApp Scene (`job69_whatsapp`)** | `6` products (missed kettle, `keyboard` retry smudge, empty bottle OCR) | **`7` products** (`electric kettle` recovered, `GiRINDA` OCR brand extracted, crisp `yolo11_seg_guided` `keyboard`) |
| **`bottle-2.mp4`** | Coaster mislabeled as `cell phone` | Coaster safely marked **`unidentified_product`**; `8` bottle label OCR tokens |
| **`cup-1.mp4`** | `7` mugs + `2` false `cell phone` shelf packs | `7` mugs (`OFF Cup` clean, `'8'` hallucination removed) + `2` honest `unidentified_product` packs |
| **`cup-2.mp4`** | `6` wine glasses | `6` wine glasses (border glass arbitrated cleanly via `yolo11_seg_guided`) |

Process RSS footprint with all 5 vision/OCR models loaded: **`1,252.5 MB` (`1.22 GB`)** (`7.52s` sequential load).

---

## 3. Installation & Model Checkpoints

### Prerequisites
- **Python `3.10+`** (verified on `3.10.11`)
- **Node.js `20+` & npm** (verified on `v24.13.0` / `npm 11.6.2`)
- **Hardware**: `>= 4 GB` RAM (`8–16 GB` recommended); NVIDIA CUDA GPU (`>= 4 GB` VRAM) optional with automatic CPU fallback.

### 1. Install Backend & Frontend Dependencies
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
> **CPU-only Docker/Linux note:** Replace `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, and `torchaudio==2.5.1+cu121` with CPU wheels (`pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu`) when building without CUDA.

```powershell
Set-Location frontend
npm ci
Set-Location ..
```

### 2. Download & Verify V3 Model Checkpoints (SHA-256)
```powershell
# Verify local checkpoints (or add --download-missing to fetch Ultralytics weights & rebuild PE cache)
.\venv\Scripts\python.exe backend/scripts/prepare_v3_checkpoints.py --verify-only
```

| Checkpoint (`checkpoints/`) | Size | SHA-256 | Source |
| :--- | :--- | :--- | :--- |
| `yolo11s-seg.pt` | `19.71 MB` | `1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3` | `ultralytics:yolo11s-seg.pt` |
| `yoloe-11s-seg.pt` | `26.52 MB` | `8E439445C87338B79D9CE21DEC109F4621E26DF67E94D26EA1A98C1E64DCE3E3` | `ultralytics:yoloe-11s-seg.pt` |
| `sam2.1_b.pt` | `154.43 MB` | `F1A9CF2DD69D84BB463B5AD98246D03E2D47A130A9295DB0EC967E6CD95E2E47` | `ultralytics:sam2.1_b.pt` |
| `yoloe_targeted_fallback_pe.pt` | `0.01 MB` | `7A4F57B0636D48B14895BDFACA7AAB3CB9A233460BB1DBFEB3BD5444F1A91D0F` | Generated via `prepare_v3_checkpoints.py --download-missing` (offline runtime needs zero `clip`/`transformers`) |
| `best_model.pth` | `344.97 MB` | `E10F8BEB906424813A74DDCB2C017E3A3565CC2AD9E0F3EB8679D557D5677B79` | Preserved ResNet34-U-Net + 512-D embedding backbone (`Val IoU = 0.6299`) |

---

## 4. Environment Configuration, Database Migrations & Startup

### 1. Environment & Database Initialization
```powershell
copy .env.example .env
# In public/production environments, set:
#   VISIONEXTRACT_PUBLIC_DEPLOYMENT_MODE=true
#   VISIONEXTRACT_API_AUTH_TOKEN=<strong-random-token>
#   VISIONEXTRACT_SESSION_SECRET=<strong-random-hmac-key>

.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m alembic current
# Expected: 0004_phase4_agent_and_jobs (head)
```

### 2. Start Backend & Frontend
```powershell
# Terminal 1 — FastAPI + PersistentVideoWorker
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Dev Server
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
Open `http://127.0.0.1:5173`. Production Docker blueprints live in [docker-compose.yml](docker-compose.yml), [backend/Dockerfile](backend/Dockerfile), [frontend/Dockerfile](frontend/Dockerfile), [render.yaml](render.yaml), and [DEPLOYMENT_AND_SECURITY.md](docs/DEPLOYMENT_AND_SECURITY.md).

---

## 5. Testing & Verification Commands

```powershell
# 1. Full Backend Test Suite (58 tests: Phases 1-6, Security, Training, V2, V3)
.\venv\Scripts\python.exe -m pytest backend/tests/ -v

# 2. Frontend Typecheck, Production Build & Vitest (12 tests)
Set-Location frontend
npm run typecheck
npm run build
npm test

# 3. Live Playwright 12-Step E2E Workflow (Uvicorn + V3 Models + Vite Preview + Chrome)
npm run test:e2e
Set-Location ..

# 4. Isolated Clean-Env Release Smoke Test (Alembic -> Startup -> Auth -> Upload -> Exports)
.\venv\Scripts\python.exe backend/scripts/v3_release_smoke_test.py

# 5. Full 5-Video V3 Validation & Visual Audit
.\venv\Scripts\python.exe backend/scripts/v3_final_validation.py
```

### Legacy CLI & Streamlit Showcase (Preserved)
```powershell
.\venv\Scripts\python.exe src\inference.py --image outputs\Input1.jpg --out outputs\test_out.png
.\venv\Scripts\python.exe -m streamlit run src\app.py
```

---

## 6. Known Limitations

1. **Inverted / Curved Small Packaging Text (`"INDIA OPTICALS"`)**: Upside-down (`~180°`) or sharply angled low-resolution embossed lettering remains unread by `0°/90°/270°` EasyOCR (`product_name` stays grounded as `Unverified Identity` / `Unidentified Product`).
2. **Tightly Occluded Micro-Accessories**: Small items touching or hidden behind another foreground product (e.g., white USB charger behind `"INDIA OPTICALS"` eyewear case) can merge within a single bounding box.
3. **Unlabeled Visually Similar Tableware Pairs**: Unbranded mugs (`cup_1`, `amb=16`) and transparent goblets (`cup_2`, `amb=15`) remain conservatively flagged `AMBIGUOUS_NEEDS_REVIEW` rather than auto-merged.
4. **Large Checkpoints & Datasets Outside Git**: `checkpoints/` (`best_model.pth`, `yolo11s-seg.pt`, `yoloe-11s-seg.pt`, `sam2.1_b.pt`), `data/`, `storage/`, and `.cache/` are excluded by `.gitignore` and must be provisioned via `prepare_v3_checkpoints.py` / release storage on fresh hosts.
5. **Single-Node SQLite Concurrency**: Designed for single-node demos/deployments; horizontal worker scaling requires PostgreSQL + external task queue.
