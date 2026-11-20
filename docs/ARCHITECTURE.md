# VisionExtract 2.0 — System Architecture & Database Design

## 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    subgraph Client["React 18 + TypeScript + Vite SPA"]
        DASH["DashboardPage"]
        UP["UploadPage (XHR Progress + Polling)"]
        CAT["CatalogPage + ProductDetailPage"]
        REV["ReviewWorkbenchPage (Expected Version / 409)"]
        AGENTUI["AgentActivityPage"]
        EXP["ExportsPage"]
    end

    subgraph API["FastAPI Backend (/api/v1)"]
        AUTH["auth.py (HttpOnly HMAC Session / Token)"]
        JOBS["jobs.py (Upload, Progress, Retry)"]
        PRODS["products.py (Paged Catalog, Assets, Identity)"]
        REVIEW["review.py (Corrections, Approve, Merge)"]
        EXPORTS["exports.py (JSON, CSV, ZIP)"]
        AGENTAPI["agent.py (Logs, Escalations)"]
    end

    subgraph Core["Worker & AI Orchestration Engine"]
        WORKER["PersistentVideoWorker (Atomic Lock + Crash Recovery)"]
        PIPE["VideoExtractionPipelineService (YOLOv8n-seg + ByteTrack + Hybrid Seg)"]
        CATSVC["CatalogIntelligenceService (EasyOCR + 512-D ResNet34 Identity)"]
        AGENT["ProductExtractionAgent (Controlled FSM + Retry/Timeout Bounds)"]
    end

    Client -->|HTTPS / Cookie / Bearer| API
    JOBS --> WORKER
    WORKER --> PIPE --> CATSVC --> AGENT
    API <--> DB[("SQLite / PostgreSQL (Alembic 0001-0004)")]
    CORE <--> DB
    CORE --> STORAGE[("storage/ RGBA, Crops, Masks, Videos")]
```

---

## 2. Database Schema Overview (`alembic` Revisions `0001`–`0004`)

```mermaid
erDiagram
    video_jobs ||--o{ product_observations : produces
    video_jobs ||--o{ products : owns
    video_jobs ||--o{ agent_execution_logs : logs
    products ||--o{ product_observations : aggregates
    products ||--o{ product_assets : references
    products ||--o{ ocr_results : grounds
    products ||--o{ product_attributes : extracts
    products ||--o{ correction_history : audits
    products ||--o{ agent_execution_logs : evaluates
    products ||--o{ duplicate_candidates : compares

    video_jobs {
        int id PK
        string sha256_hash
        string status
        string worker_lock_id
        datetime locked_at
        int retry_count
    }
    products {
        int id PK
        string canonical_name
        string brand
        string review_status
        string approval_source
        json ai_initial_attributes_json
        int version
    }
```

---

## 3. Autonomous Agent Finite-State Machine (`ProductExtractionAgent`)

```mermaid
stateDiagram-v2
    [*] --> INSPECTING
    INSPECTING --> SELECTING_ALTERNATIVE_FRAME : Frame blurry/low visibility
    SELECTING_ALTERNATIVE_FRAME --> INSPECTING : Extract better RGBA cutout
    INSPECTING --> RETRYING_SEGMENTATION : Mask invalid or IoU < 0.55
    RETRYING_SEGMENTATION --> INSPECTING : Retry U-Net @ 384/512px
    RETRYING_SEGMENTATION --> FAILED_ESCALATED : Retries exhausted / error
    INSPECTING --> RETRYING_OCR : Missing OCR on primary
    RETRYING_OCR --> INSPECTING : Run EasyOCR on alt crop
    INSPECTING --> FLAGGING_CONFLICTS : Conflicting attributes
    FLAGGING_CONFLICTS --> INSPECTING
    INSPECTING --> RECHECKING_IDENTITY : Ambiguous duplicate / low sim
    RECHECKING_IDENTITY --> INSPECTING
    INSPECTING --> ACCEPTED_BY_AGENT : Quality + Identity verified
    INSPECTING --> ESCALATED_TO_HUMAN_REVIEW : Unmet threshold / timeout / max steps
```

---

## 4. API Surface Summary (`/api/v1`)

| Prefix | Method & Route | Auth Policy (Public Mode) | Purpose |
| :--- | :--- | :--- | :--- |
| `/auth` | `POST /session`, `POST /logout`, `GET /status` | Public login/status | Issue/clear signed `HttpOnly` cookie |
| `/system` | `GET /health`, `GET /metrics` | Public read-only | Runtime diagnostics & DB counts |
| `/videos` | `POST /upload` | Required | Streaming upload, magic-byte & OpenCV check |
| `/jobs` | `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/progress`, `POST /jobs/{id}/retry` | Retry protected | Queue status, polling & crash recovery retry |
| `/products` | `GET /products/paged`, `GET /products/{id}/*`, `GET /assets/{id}/file` | File read gated when protected | Product catalog, OCR, identity & PNG cutouts |
| `/review` | `GET /review/pending`, `PATCH /review/products/{id}/attributes`, `POST /approve`, `POST /reject`, `POST /duplicates/{id}/resolve` | Mutations protected | Human-in-the-loop review with `expected_version` (`409`) |
| `/agent` | `GET /logs`, `GET /jobs/{id}/history`, `GET /products/{id}/decisions`, `GET /escalations` | Read-only | Persisted FSM decision logs & audit snapshots |
| `/exports` | `GET /catalog.json`, `GET /catalog.csv`, `GET /assets.zip` | Gated when protected | Structured catalog & RGBA visual archive downloads |
