# VisionExtract 2.0 — CSE471 Faculty Submission & Academic Package

**Project Title:** VisionExtract 2.0 — Autonomous Product Content & Catalog Intelligence Platform  
**Tagline:** *Record Once. Build a Product Catalog.*  
**Course Code:** CSE471

---

## 1. Submission Readiness & Deliverable Index

| Deliverable | Status | Repository Location |
| :--- | :--- | :--- |
| **Runnable Backend + Worker + Agent** | Complete | [backend/app/main.py](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/main.py) |
| **Runnable React + TypeScript Frontend** | Complete | [frontend/src/App.tsx](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/src/App.tsx) |
| **Dependency Files** | Complete | [requirements.txt](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/requirements.txt), [frontend/package.json](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/package.json) |
| **README & Setup Guide** | Complete | [README.md](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/README.md) |
| **Architecture & FSM Diagrams** | Complete | [docs/ARCHITECTURE.md](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docs/ARCHITECTURE.md) |
| **Dataset Manifest & Prep Guide** | Complete | [data/external/dataset_manifest.json](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/data/external/dataset_manifest.json), [docs/DATASET_PREPARATION.md](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docs/DATASET_PREPARATION.md) |
| **24 Curated Sample Catalog Records + PNG Assets** | Complete | [outputs/verification/sample_catalog_export/sample_catalog_records.json](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/sample_catalog_export/sample_catalog_records.json) |
| **Consolidated Experimental Metrics** | Complete | [outputs/verification/phase6_evaluation_report.json](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase6_evaluation_report.json) |
| **Resource & Security Benchmarks** | Complete | [outputs/verification/deployment_feasibility_metrics.json](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/deployment_feasibility_metrics.json) |
| **Live Chrome UI Screenshots** | Complete | `docs/images/app_screenshots/01_dashboard.png` .. `05_agent_activity.png` |
| **Public Deployment Status** | Blocked (No Cloud Token) | Docker/Render configs ready; see [docs/DEPLOYMENT_AND_SECURITY.md](file:///F:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/docs/DEPLOYMENT_AND_SECURITY.md) |

---

## 2. Dataset Manifest & Sample Data Dictionary

### Evaluated Datasets
1. **SKU-110K (Goldman et al., CVPR 2019):** Crowded retail shelf object localization (single-class dense bounding boxes). Local subset: train/val/test splits under `data/external/sku110k/`.
2. **RPC — Retail Product Checkout (Wei et al., CVPR 2019):** Checkout scenes & 200-SKU taxonomy (`data/external/rpc/`), used for cross-domain detection transfer & packaging OCR evaluation.
3. **LaSOT (Fan et al., CVPR 2019):** Real-world video tracking benchmark (`cup-1`, `cup-2`, `bottle-1`, `bottle-2`, 45 frames/video under `data/external/lasot/`).
4. **COCO Retail Instance Segmentation Subset:** 40-image 10-class retail subset (`data/external/mvtec_d2s/coco_retail_subset/`) with polygon segmentation ground truth (official MVTec D2S raw tarballs require manual portal token registration, documented in `metadata_and_blocker.json`).

### Catalog Record Data Dictionary (`sample_catalog_records.json` / `products` Table)
| Field | Type | Provenance / Description |
| :--- | :--- | :--- |
| `id` / `record_id` | Integer / String | Unique SQLite primary key / catalog identifier |
| `canonical_name`, `category`, `brand` | String | Product identity fields (AI extracted vs. human edited) |
| `primary_color`, `size_or_weight`, `barcode_value` | String | LAB color quantization, regex-parsed EasyOCR quantities, QR/barcode decode |
| `review_status`, `approval_source` | Enum / String | `APPROVED` (`AUTO_AGENT` vs `HUMAN_REVIEWER`), `NEEDS_REVIEW`, `REJECTED` |
| `overall_confidence`, `identity_confidence` | Float `[0, 1]` | Non-probabilistic heuristic pipeline & multi-modal similarity scores |
| `segmentation_quality_score` | Float `[0, 1]` | Mask IoU agreement between YOLOv8n-seg and ResNet34–U-Net |
| `ai_initial_attributes_json`, `version` | JSON / Int | Immutable initial AI snapshot & optimistic-locking revision counter |

---

## 3. Structured CSE471 Project Report Content

### 3.1 Research Objectives
1. Design a reliable end-to-end pipeline converting continuous retail product videos into structured catalog records without manual frame cropping.
2. Address **multi-track fragmentation** across camera motion and brief occlusion by combining 512-D ResNet34 embeddings, LAB color histograms, OCR text, and spatio-temporal vetoes.
3. Combine pretrained instance segmentation (`YOLOv8n-seg`), domain fine-tuning (`SKU-110K`), and foreground refinement (`ResNet34–U-Net` + Guided Filter) under an explicit, audit-logged **stateful agentic orchestrator**.
4. Build an optimistic-concurrency human review workbench separating autonomous agent approvals from human-verified catalog updates.

### 3.2 Literature Review (Grounded Citations)
- **U-Net & Residual Encoders:** Ronneberger et al. (MICCAI 2015) introduced skip-connected encoder-decoder architectures for dense segmentation; He et al. (CVPR 2016) introduced ResNet residual backbones adopted here in `ResNet34–U-Net`.
- **Single-Stage Real-Time Instance Detection/Segmentation:** Redmon et al. (YOLO, CVPR 2016) and Ultralytics YOLOv8 provide anchor-free multi-scale detection and prototype-based instance masks (Bolya et al., YOLACT, ICCV 2019).
- **Dense Retail Shelf Detection (SKU-110K) & Checkout Recognition (RPC):** Goldman et al. (CVPR 2019) demonstrated that COCO-pretrained detectors severely under-recall dense retail shelves; Wei et al. (2019) introduced RPC highlighting fine-grained SKU visual similarity challenges.
- **Multi-Object Tracking (ByteTrack & LaSOT):** Zhang et al. (ECCV 2022) showed that associating both high- and low-confidence boxes in **ByteTrack** mitigates missed frames across occlusions; Fan et al. (CVPR 2019) established LaSOT for real-world object tracking evaluation.
- **Re-Identification & Multimodal Catalog Grounding:** Normalizing CNN embeddings with color & OCR safeguards reflects re-ID principles where weak visual similarity alone cannot justify irreversible merges without spatial/textual corroboration.

### 3.3 Methodology
1. **Stage 1 — Ingestion & Validation:** Streaming decode (`cv2.VideoCapture`), container magic-byte checks, SHA-256 hashing, and fixed FPS frame sampling.
2. **Stage 2 — Tracking & Frame Quality Gate:** YOLOv8n-seg + ByteTrack assigns persistent `track_id`s; Laplacian sharpness, exposure luminance, boundary truncation, and box area ratio score candidate frames.
3. **Stage 3 — Hybrid Segmentation:** YOLOv8 instance masks constrain padded ROI crops processed by ResNet34–U-Net (`best_model.pth`, val IoU `0.6299`) and OpenCV Guided Filtering; low mask agreement (`IoU < 0.55`) automatically flags review rather than fabricating composite masks.
4. **Stage 4 — Identity Deduplication & OCR:** `ProductIdentityEngine` clusters fragmented tracks only when embedding, LAB color, spatial velocity, and category gates align; `ProductUnderstandingEngine` runs EasyOCR (`CLAHE` + 2x upscaling for small crops) and extracts grounded attributes (`unknown` when absent).
5. **Stage 5 — Controlled Agent Loop:** `ProductExtractionAgent` executes bounded tool retries (`select_alternative_frame`, `retry_segmentation` at 384px/512px, `rerun_ocr`, `flag_attribute_conflicts`, `reevaluate_identity`) logging every transition to `agent_execution_logs`.
6. **Stage 6 — Human Workbench & Security:** FastAPI backend enforces optimistic concurrency (`expected_version` / `HTTP 409`), token/HttpOnly cookie authentication, and JSON/CSV/ZIP exports consumed by React + TanStack Query.

### 3.4 Experimental Results (Verified Local Subsets)
- **Crowded-Shelf Detection (SKU-110K):** Fine-tuning YOLOv8n for 20 epochs (`189.12s`, `2154.8 MB` peak VRAM) raised Test AP@0.5 from **`0.0082`** (pretrained COCO baseline) to **`0.7163`** (Recall `0.0109` -> `0.7673`; Ultralytics Test `mAP50 = 0.7861`).
- **Retail Segmentation (COCO Subset):** Fine-tuning YOLOv8n-seg (`147.45s`) raised mean IoU on matched test masks from `0.6410` to `0.7499`, though matched recall dropped (`0.5789` -> `0.3158`), motivating retention of `coco_seg` default + `ResNet34–U-Net` guidance.
- **Tracking (LaSOT):** Continuous 1-fragment tracking on `cup-1` and `cup-2` (`45/45` frames); fragmentation/occlusion limitations observed on slender/occluded `bottle-1` (`3/45`) and `bottle-2` (`16/45`, 4 fragments).
- **Identity & OCR:** `1.0` merge precision / `1.0` recall on the 10-track ground-truth benchmark with `18` safe human-review vetoes; `6/6` RPC crops produced OCR tokens and `3/3` crisp label crops matched exact brand & quantity.
- **End-to-End Batch:** 5 verification videos processed in `10.166s` yielding `43` detections, `22` unique products, and `87` audited agent execution logs (`38/38` backend tests, `6/6` frontend component tests, and 12-step Chrome E2E workflow all passing).

### 3.5 Limitations & Conclusion
VisionExtract 2.0 demonstrates a reproducible, fully integrated autonomous catalog platform. Key limitations include closed COCO category vocabulary unless fine-tuned per retail domain, EasyOCR sensitivity to small/curved packaging text, single-node SQLite worker scaling, and local cloud-account credentials required to publish live hosted containers. By enforcing uncertainty escalation (`NEEDS_REVIEW`), optimistic locking, and full provenance, the platform achieves reliable human-verified product curation without silent hallucinations.

---

## 4. 12-Slide Presentation Outline (CSE471 Defense)

1. **Slide 1 — Title & Vision:** *VisionExtract 2.0: Record Once. Build a Product Catalog.* Problem motivation (manual SKU photography/catalog entry bottleneck) and platform overview.
2. **Slide 2 — Research Objectives & Scope:** Converting unstructured video to verified catalog records with minimal human intervention and strict evidence grounding.
3. **Slide 3 — Literature & Model Baseline:** ResNet34–U-Net (epoch 107 val IoU `0.6299`), YOLOv8n-seg, ByteTrack, EasyOCR, and domain gaps on retail shelves (SKU-110K / RPC).
4. **Slide 4 — End-to-End System Architecture:** Diagram of React SPA -> Hardened FastAPI -> `PersistentVideoWorker` -> SQLite/Storage.
5. **Slide 5 — Video Ingestion, Tracking & Hybrid Segmentation:** Streaming decode, ByteTrack IDs, Guided Filter RGBA cutouts, and IoU disagreement review routing.
6. **Slide 6 — Product Identity & OCR Grounding:** Multi-modal matching (512-D embeddings + 24-bin LAB color + spatial-temporal vetoes + EasyOCR `CLAHE`).
7. **Slide 7 — Autonomous Product Extraction Agent (FSM):** Closed-loop state machine, dynamic retries (`384px` seg / alt frame / alt OCR), safety limits (`max_steps=6`, `timeout=45s`), and escalation logs.
8. **Slide 8 — Training & Quantitative Evaluation:** SKU-110K AP50 improvement (`0.0082 -> 0.7163`), COCO mask IoU (`0.6410 -> 0.7499`), LaSOT tracking (`45/45` cups vs `bottle` occlusion limits), Identity (`1.0` F1), OCR (`3/3` crisp labels).
9. **Slide 9 — Human Review Workbench & Concurrency Safety:** Side-by-side crops/cutouts, `ai_initial_attributes_json` preservation, `HTTP 409` optimistic locking, and duplicate resolution.
10. **Slide 10 — Security Hardening & Resource Profile:** Fail-closed public mode, `HttpOnly` session cookies, `.db`/path-traversal blocking, and empirical `763.52 MB` RSS / `123.79 ms` GPU vs `293.70 ms` CPU benchmarks.
11. **Slide 11 — Live System Demonstration & Verification:** Screenshots (`01_dashboard.png` .. `05_agent_activity.png`), 12-step Chrome Playwright E2E flow (`0` errors), and `38/38` backend + `6/6` frontend passing tests.
12. **Slide 12 — Limitations, Public Deployment Plan & Future Work:** Honest generalization boundaries, Hugging Face 16 GB Docker Space deployment blueprint, Postgres/distributed worker roadmap.
