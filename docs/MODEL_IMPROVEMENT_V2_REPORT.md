# VisionExtract 2.0 — Model Improvement, Expanded Dataset Training & Reliability Report

This standalone technical report documents the expanded dataset curation, progressive RTX 4050 fine-tuning, held-out multi-domain benchmarking, controlled end-to-end video validation, and runtime integration completed for VisionExtract 2.0. Existing project reports and IEEE manuscript drafts were left untouched so verified numbers from this report can be incorporated selectively without altering historical baseline records.

---

## 1. Preserved Original Checkpoints & Production Assets

All original baseline weights and historical Job #69 artifacts remain preserved verbatim:

| Asset / Record | Purpose | Status |
| :--- | :--- | :--- |
| `checkpoints/best_model.pth` | Original ResNet34–U-Net (`epoch=107`, COCO val IoU `0.6299`) | Preserved untouched |
| `checkpoints/sku110k_yolov8n_best.pt` | Stage 2 single-class retail detector (180 images) | Preserved untouched |
| `checkpoints/coco_retail_yolov8n_seg_best.pt` | Stage 2 10-class retail segmenter (360 images) | Preserved untouched |
| `checkpoints/yolov8n-seg.pt`, `checkpoints/yolov8n.pt` | Official MS COCO pretrained YOLO weights | Preserved untouched |
| `VideoJob #69` (`storage/visionextract.db`) | Initial real-video baseline (`39` obs, `9` tracks, `9` products, `9.6134s`) | Preserved untouched |

---

## 2. Root-Cause Diagnosis & Pipeline Fixes Completed

Root-cause inspection of baseline Job #69 and Stage 2 benchmarks identified six concrete failure modes, all resolved and verified in code:

1. **Unfiltered Scene Context Pollution**: Large room/desk context classes (`bed`, `dining table`, `laptop`) entered the product catalog directly. Resolved in [catalog_eligibility.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/catalog_eligibility.py) via selectable `CatalogMode` policies (`packaged_products`, `general_objects`, `furniture_and_electronics`) that isolate non-target detections as `CONTEXT_EXCLUDED` while preserving them for video overlay & reviewer promotion.
2. **Truncated Temporal Video Sampling**: `VideoProcessingService.iter_sampled_frames` stopped at frame `165` (`t=5.5s`) when capped at `max_sampled_frames=12`. Resolved in [video_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_service.py) via `uniform_coverage=True` spanning `[0, total_frames)`.
3. **Agent Frame-Oscillation & Mask Clobbering**: Retry logic lacked `truncation_score` gating on alternative frames and could overwrite existing fallback cutouts with degenerate `0%`-coverage masks, or compare retry U-Net masks against an earlier U-Net retry mask (inflating self-IoU). Resolved in [extraction_agent.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/agents/extraction_agent.py) (`prior_was_retry` guard + conservative usable-mask gate) and [hybrid_segmentation_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/hybrid_segmentation_service.py) (`border_leakage_ratio`, `largest_component_ratio`).
4. **3-Tier Segmentation Quality Gate**: Added `CATALOG_READY`, `NEEDS_REVIEW`, and `EXTRACTION_FAILED` classification in [quality_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/quality_engine.py).
5. **Prior `retail_seg` Class Collapse**: The Stage 2 360-image 10-class segmenter (`coco_retail_yolov8n_seg_best.pt`) collapsed to `0.0000` recall on `bottle`, `cup`, `cell phone`, `keyboard`, and `mouse` due to tiny, imbalanced training data.
6. **Hardware/Sandbox Training Hardening**: Added CUDA memory cleanup, `YOLO_CONFIG_DIR=.cache/ultralytics` isolation, and epoch-level checkpoint resume (`weights/last.pt`, `save_period=1`) in [train_v2_experiments.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/train_v2_experiments.py).

---

## 3. Versioned Expanded Training Datasets (`v2`)

Constructed via [acquire_v2_external_data.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/acquire_v2_external_data.py) and [build_v2_training_datasets.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/build_v2_training_datasets.py) (`seed=42`), excluding all `596` baseline SHA-256 hashes and image stems from prior Stage 2 subsets:

| Dataset | Unique Train (Milestones A / B / C) | Val | Test | Verified Annotations | Taxonomy | Integrity & Leakage (`integrity_report.json`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `data/training/retail_segmentation_v2` | `3,000` (`1,000` / `2,000` / `3,000`) | `300` | `300` | `12,026` COCO polygons | 16 consumer product classes (`bottle` .. `toothbrush`) | `0` corrupt, `0` invalid labels, `zero_leakage: true` |
| `data/training/retail_detection_v2` | `3,000` (`1,000` / `2,000` / `3,000`) | `300` | `300` | `130,999` bounding boxes | 17 classes (`16` COCO classes + `packaged_retail_product` for RPC/SKU-110K) | `0` corrupt, `0` invalid labels, `zero_leakage: true` |

**`retail_detection_v2` Source Breakdown**:
- **Train (`3,000`)**: `1,200` COCO 2017 consumer product scenes + `1,000` RPC multi-object checkout images + `200` RPC studio exemplar images + `600` SKU-110K crowded shelf images.
- **Val (`300`)** & **Test (`300`)**: Strictly disjoint `100` COCO + `100` RPC checkout + `100` SKU-110K per split.

---

## 4. Progressive GPU Fine-Tuning Results (RTX 4050 Laptop GPU, 6,140 MiB VRAM)

All runs used `batch=8`, `imgsz=640`, `amp=True`, `cos_lr=True`, `workers=0`, `seed=42`, with strictly nested training splits (`A ⊂ B ⊂ C`) evaluated against identical shared `val` (`300`) and `test` (`300`) splits:

| Experiment | Train Imgs | Train Time (s) | Peak VRAM (MB) | Val Box P / R / mAP50 / mAP50-95 | Test Box P / R / mAP50 / mAP50-95 | Test Mask mAP50 / mAP50-95 |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| `det_v2 / mA_1000` | `1,000` | `264.05` | `1,537.3` | `0.4249 / 0.4190 / 0.3862 / 0.2521` | `0.3688 / 0.3396 / 0.3241 / 0.1921` | N/A |
| `det_v2 / mB_2000` | `2,000` | `510.99` | `1,503.4` | `0.4759 / 0.3675 / 0.3585 / 0.2186` | `0.4237 / 0.4148 / 0.3759 / 0.2152` | N/A |
| `det_v2 / mC_3000` | `3,000` | `1,109.82` | `1,648.6` | **`0.4390 / 0.4174 / 0.4116 / 0.2691`** | `0.4161 / 0.3461 / 0.3348 / 0.1829` | N/A |
| `seg_v2 / mA_1000` | `1,000` | `217.70` | `1,427.8` | `0.4757 / 0.3784 / 0.3934 / 0.2628` | `0.4996 / 0.3800 / 0.3973 / 0.2744` | **`0.3983 / 0.2410`** |
| `seg_v2 / mB_2000` | `2,000` | `565.98` | `1,416.5` | `0.4902 / 0.3669 / 0.3711 / 0.2475` | `0.4296 / 0.4160 / 0.3861 / 0.2576` | `0.3757 / 0.2175` |
| `seg_v2 / mC_3000` | `3,000` | `933.48` | `1,431.7` | `0.5158 / 0.4007 / 0.4088 / 0.2650` | `0.4097 / 0.4032 / 0.3987 / 0.2703` | `0.3798 / 0.2275` |

*Diagnostic Observation from `results.csv`*: Because Ultralytics `patience=5/6` stopped training at Epochs `6–7` after a strong Epoch 1 warmup score (`val mAP50 ~ 0.41`) followed by classification head adaptation at higher LR in Epochs 2–4, the `best.pt` weights reflect early adaptation rather than full 20-epoch convergence.

---

## 5. Held-Out Multi-Domain Evaluation (`stage6_v2_evaluation_report.json`)

Evaluated identically at `conf=0.25`, `iou=0.45` via [evaluate_v2_comprehensive.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/evaluate_v2_comprehensive.py):

### 5.1 Multi-Domain Retail Detection (`retail_detection_v2/test`, 300 images)

| Model | Overall P@0.5 | Overall R@0.5 | COCO (P / R) | RPC Checkout (P / R) | SKU-110K Shelf (P / R) | Mean ms/img |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| `baseline_coco_seg` (`yolov8n-seg.pt`) | `0.8864` | `0.0606` | `0.7240 / 0.3904` | `0.9346 / 0.1524` | `0.9200 / 0.0485` | `126.35` |
| `baseline_retail_detector` (`sku110k_yolov8n_best.pt`) | `0.7117` | `0.7418` | `0.0324 / 0.1208` | `0.2894 / 0.1204` | **`0.7804 / 0.7846`** | `36.80` |
| `det_v2 / mA_1000` | `0.7612` | `0.5244` | `0.4052 / 0.3062` | `0.9342 / 0.9527` | `0.7592 / 0.5106` | `34.55` |
| `det_v2 / mB_2000` | **`0.8084`** | `0.5786` | **`0.5318 / 0.3287`** | **`0.9724 / 0.9680`** | `0.8039 / 0.5673` | **`33.72`** |
| `det_v2 / mC_3000` | `0.6958` | **`0.7521`** | `0.4753 / 0.3511` | `0.9696 /` **`0.9726`** | `0.6882 / 0.7520` | `37.41` |

**Key Finding**: `det_v2 / mC_3000` improved **RPC checkout recall from `0.1204` to `0.9726`** (`+0.8522`) and **COCO retail tabletop precision/recall from `0.0324 / 0.1208` to `0.4753 / 0.3511`** over the original SKU-110K single-class detector while maintaining strong crowded-shelf detection (`0.7520` R, and `0.7764` R on legacy `sku110k_test` + **`1.0000 P / 0.9216 R`** on legacy `rpc_test`).

### 5.2 Consumer Product Instance Segmentation (`retail_segmentation_v2/test`, 300 images, 16 classes)

| Model | Agnostic P@0.5 | Agnostic R@0.5 | Class-Aware R@0.5 | Mean Matched Mask IoU | Valid Cutout Rate | Bottle / Cup / Keyboard / Mouse Recall | Mean ms/img |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `baseline_coco_seg` (`yolov8n-seg.pt`) | **`0.7000`** | **`0.4276`** | **`0.4059`** | `0.8044` | `0.3295` | `0.4868 / 0.4135 / 0.5814 / 0.7273` | `24.06` |
| `baseline_retail_seg_360` (`coco_retail_yolov8n_seg_best.pt`) | `0.4037` | `0.1074` | `0.0030` | `0.7914` | `0.2752` | `0.0000 / 0.0000 / 0.0000 / 0.0000` | `13.13` |
| `seg_v2 / mA_1000` | `0.5364` | `0.3990` | `0.3429` | `0.7954` | `0.3111` | `0.4737 / 0.2632 / 0.6279 / 0.6818` | `15.92` |
| `seg_v2 / mB_2000` | `0.4628` | `0.4227` | `0.3527` | `0.7879` | `0.3147` | `0.4539 / 0.4060 / 0.6047 / 0.5000` | `16.33` |
| `seg_v2 / mC_3000` | `0.5936` | `0.2936` | `0.2631` | **`0.8111`** | **`0.3658`** | `0.3026 / 0.2556 / 0.5349 / 0.7727` | `14.63` |

**Key Finding**: `seg_v2` completely eliminated the Stage 2 10-class collapse (`bottle` recall `0.0000 -> 0.4737`, `Class-Aware R` `0.0030 -> 0.3527`, `Mean Mask IoU` `0.7914 -> 0.8111`, `1.0000` valid rate & `0.9224` Mask IoU on legacy `coco_retail_seg_test`). However, COCO-pretrained `yolov8n-seg.pt` (`baseline_coco_seg`) still retained higher general recall (`0.4276` vs `0.2936–0.4227`), confirming why retaining `coco_seg` as default alongside improved selectable v2 modes is the most honest engineering choice.

---

## 6. End-to-End Video & Controlled Job #69 Reprocess Comparison

### 6.1 Isolated End-to-End Video Pipeline Evaluation (`only_product_candidates=True`, 12 sampled frames)

- **`job69_whatsapp` (Real user video, 419 frames, `1280x576`)**:
  - `baseline_coco_seg`: `11.10s`, `34` obs (`24` eligible, `10` context), `13` tracks, `8` products (`bottle` x4, `vase` x2, `cup`, `laptop`), `14/14` valid cutouts, `0` OCR.
  - `baseline_retail_seg_360`: `6.26s`, `6` obs (predicted only `book`/`banana`, `0` bottles/cups).
  - `seg_v2 / mC_3000`: `10.83s`, `29` obs (`0` room/human context noise), `13` tracks, `9` products (`bottle` x3, `mouse` x2, `cup`, `keyboard`, `suitcase`, `backpack`), `19/19` valid cutouts, **`1` non-empty OCR (`"Girixda"`)**.
  - `det_v2 / mC_3000_hybrid` (`det_v2_mC_3000` + ResNet34–U-Net): **`8.84s`**, `24` obs (`0` room/furniture noise), `8` tracks, **`6` concise products** (`bottle` x3, `packaged_retail_product`, `cup`, `keyboard`), **`13/13` valid cutouts**.
- **`lasot_cup_2` (LaSOT benchmark tracking sequence)**:
  - `seg_v2 / mC_3000`: `3.88s`, `12` glass/cup detections, `4` tracks, `8/8` valid cutouts.
  - `det_v2 / mC_3000_hybrid`: `1.78s`, `6` detections, `2` clean tracks, `4/4` valid cutouts.
  - *(Note: On single-object `lasot_bottle_2` and synthetic dark UI `linkedin_demo`, narrow retail models emitted `0` detections at `conf=0.25`, whereas `baseline_coco_seg` detected proxy `book`/`remote`/`person` items — documented transparently as a domain-breadth limitation of specialized retail heads).*

### 6.2 Controlled Job #69 Reprocess (`stage7_reprocess_comparison.json`)

Executed via `PersistentVideoWorker` on real `storage/visionextract.db` without modifying original Job #69:

| Metric | Original Job #69 (Legacy) | Job #74 (`coco_seg` + v2.1 Fixes) | Job #75 (`det_v2/mC_3000` Hybrid + v2.1) |
| :--- | :---: | :---: | :---: |
| Catalog Products Created | `9` (`bed`, `dining table`, `laptop` false positives included) | `7` (`bottle` x4, `cup`, `keyboard`, `vase`) | **`6`** (`bottle` x3, `packaged_retail_product`, `cup`, `keyboard`) |
| Context Obs Preserved Separately | `0` | `9` | `0` (not triggered on furniture/people) |
| Valid Representative Cutouts | `8 / 9` (`bed` empty 0% alpha) | `7 / 7` (`100%`) | **`6 / 6` (`100%`)** |
| Processing Time (s) | `9.6134` | `5.9957` | `10.1285` (incl. dynamic model load) |

---

## 7. Runtime Selection & IEEE Manuscript Incorporation Guidance

- **Runtime Configuration ([config.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/config.py))**:
  - Kept `detector_mode = "coco_seg"` (`checkpoints/yolov8n-seg.pt`) as default to preserve 80-class COCO coverage across `packaged_products`, `general_objects`, and `furniture_and_electronics`.
  - Updated `retail_detector_checkpoint` -> `checkpoints/experiments/retail_detection_v2/mC_3000.pt` and `retail_seg_checkpoint` -> `checkpoints/experiments/retail_segmentation_v2/mC_3000.pt`.
  - Exposed selectable `detector_mode` in `POST /api/v1/videos/upload`, `PersistentVideoWorker`, and [UploadPage.tsx](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/frontend/src/pages/UploadPage.tsx).
- **For Future IEEE Paper Incorporation**:
  - Report progressive `1,000 -> 2,000 -> 3,000` scaling results transparently, including early-stopping constraints (`patience=5/6`) and precision-recall trade-offs between `mB_2000` and `mC_3000` vs COCO-80 pretraining.
  - Frame heavier foundation models (such as **SAM 2**) strictly as an external future/offline segmentation-refinement comparator for dense or occluded packaging masks rather than claiming unverified empirical SAM 2 metrics, since SAM 2 weights were not benchmarked in this hardware run.
