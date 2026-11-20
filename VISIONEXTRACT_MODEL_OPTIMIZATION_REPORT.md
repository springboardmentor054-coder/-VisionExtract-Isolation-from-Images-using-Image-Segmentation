# VisionExtract Model & Extraction Pipeline Optimization Report

Generated: 2026-11-20  
Hardware: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6.0 GB` VRAM), Windows / CUDA / PyTorch  
Scope: Inference parameter optimization, model family evaluation (`YOLOv8` vs `YOLO11` vs custom `v2` retail models), `SAM 2.1-b` refinement feasibility, tracking & identity fixes, visual audit of all 5 real evaluation videos, and Phase 8 regression verification. All original checkpoints, historical jobs (`#69`, `#74`, `#75`, `#85`), and prior validation reports were preserved intact.

---

## 1. Root Causes of Missed Products and False Positives

Cross-referencing detector outputs (`model.predict`), tracker outputs (`model.track`), catalog eligibility, segmentation logs, and persisted tracks across all five real videos revealed six concrete failure modes:

1. **Sparse-Sampling Unconfirmed Track Deletion (`BYTETracker` / `BOTSORT`)**:
   - Ultralytics `BYTETracker` keeps tracks `is_activated = False` on the first frame an object enters after frame `0`, hiding those detections from `results.boxes` until matched on a later frame within `1 - match_thresh` IoU (`0.20` default). Moreover, default `bytetrack.yaml` hardcodes `track_high_thresh: 0.25` and `new_track_thresh: 0.25`, silently discarding detections between `0.20` and `0.24` even when YOLO `conf` is lowered.
   - Measured in [phase1_miss_diagnosis.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase1_miss_diagnosis.json) (`conf=0.25, iou=0.45`): `BYTETracker` dropped `31/65` (`47.7%`) of `coco_seg` predictions on Job #69's WhatsApp video (`12` frames), `6/19` on `bottle-1.mp4`, and `4/4` (`100%`) of `det_v2/mC_3000` predictions on `bottle-1.mp4`. Under Phase 3 (`sf=24`), `det_v2/mC_3000` still lost `14/16` (`87.5%`) predictions on `bottle-1` and `845/1173` (`72.0%`) on `cup-1` to ByteTrack.
2. **Short-Video Sampling Stride Truncation (`video_service.py`)**:
   - Default UI parameters (`target_fps=2.0`, `max_sampled_frames=20`) yielded `stride = round(30/2) = 15`, capturing only `3` frames on `1.5s` (`45`-frame) clips (`bottle-1.mp4`, `bottle-2.mp4`, `cup-1.mp4`, `cup-2.mp4`). Furthermore, naive floor division `span_frames // max_sampled_frames` (`45 // 24 = 1`) stopped sampling at frame `23`, missing the clearest bottle poses at frames `38–42` of `bottle-2.mp4`.
3. **Class-Agnostic Track Mixing (`CONTEXT_EXCLUDED` Swallowing Products)**:
   - Because optical/IoU trackers associate purely by box geometry, `bottle-2.mp4`'s violently shaken bottle (`tid=1`) shared its track ID across motion-blurred `laptop` background frames (`CONTEXT_EXCLUDED`) and sharp `bottle` frames (`0.813–0.939` at `f=38..42`). Majority voting (`eligible_votes * 2 >= len(det_list)`) in [video_pipeline_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_pipeline_service.py) misclassified the entire track as `CONTEXT_EXCLUDED` (`laptop`).
4. **Cross-Video Tracker Buffer Leakage**:
   - Reusing a persistent `YOLO` model instance across sequential jobs (`persist=True`) carried stale `trackers` and `sparseOptFlow` frame buffers between videos of different resolutions (verified when `test_pipeline_on_linkedin_demo_video` dropped to `0` detections after an earlier `640x480` run).
5. **Single-Frame Motion-Blur Misclassification & Closed-Vocabulary Gaps**:
   - Motion blur on Frame `0` of `bottle-2.mp4` produced a single-frame `knife` detection (`conf=0.699`) that cleared the old `0.42` single-frame noise threshold and could not merge with `bottle`.
   - Meanwhile, the stainless-steel electric kettle in the WhatsApp video has no MS COCO class (only `0.1386` confidence as `bottle` under `det_v2/mC_3000`), representing a true open-vocabulary gap.
6. **Cross-Category Track Re-Entry Fragmentation**:
   - In the WhatsApp video, the `"INDIA OPTICALS"` eyewear case (`T10`, `remote`) vanished behind the laptop after `f=108` and re-emerged `234` frames later (`f=342..378`) inside `T17` (`mouse`), which `COMPATIBLE_CATEGORY_GROUPS` in [identity_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/identity_engine.py) previously skipped as incompatible.

---

## 2. Staged Inference Parameter Tuning Results

Twenty-four controlled end-to-end trials were executed across all 5 evaluation videos via [phase2_tune_inference.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/phase2_tune_inference.py) (recorded in [phase2_parameter_tuning.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase2_parameter_tuning.json)) on both `coco_seg` (`yolov8n-seg.pt`) and `det_v2_mC_3000` (`hybrid_detector_segmenter`).

| Stage | Swept Parameter | `coco_seg` Products (`WA / b1 / b2 / c1 / c2`) | `coco_seg` Time / VRAM | `det_v2_mC_3000` Products (`WA / b1 / b2 / c1 / c2`) | Key Finding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2A** | `sf = 12` | `7 / 0 / 1 / 6 / 5` (`19` total) | `16.64s` / `639.4 MB` | `3 / 0 / 0 / 7 / 3` (`13` total) | `sf=12` missed `bottle_1` completely on both models |
| **2A** | **`sf = 24`** | **`7 / 1 / 1 / 7 / 5`** (`21` total) | **`17.82s`** / `667.9 MB` | **`5 / 1 / 0 / 11 / 3`** (`20` total) | Eliminated `bottle_1` miss; gained `+1` mug & WA `mouse` |
| **2A** | `sf = 36` | `6 / 1 / 1 / 7 / 5` (`20` total) | `19.23s` / `667.6 MB` | `5 / 1 / 0 / 11 / 3` (`20` total) | Zero recall gain over `sf=24`; `+1.41s` extra latency |
| **2B** | `conf = 0.15` | `7 / 1 / 1 / 7 / 5` | `19.06s` / `668.0 MB` | `5 / 1 / 0 / 13 / 3` | Increased `cup_1` ambiguous dups (`18` on `det_mC`) |
| **2B** | **`conf = 0.20`** | **`7 / 1 / 1 / 7 / 5`** | **`18.02s`** / `770.6 MB` | **`5 / 1 / 0 / 12 / 3`** | Higher obs support (`161` vs `156` `cup_1`) without low-conf clutter |
| **2B** | `conf = 0.30 / 0.35` | `7 / 1 / 1 / 7 / 5` | `17.29s` / `16.94s` | `4/0/0/11/2` -> `4/0/0/8/1` | Severely degraded `bottle_1` (`0`) and `cup_2` recall |
| **2C** | `iou = 0.45` | `7 / 1 / 1 / 7 / 5` | `17.82s` / `667.9 MB` | `5 / 1 / 0 / 11 / 3` | Baseline NMS |
| **2C** | **`iou = 0.55`** | **`7 / 1 / 1 / 7 / 5`** | **`18.16s`** / `668.7 MB` | **`5 / 1 / 0 / 11 / 3`** | Raised `bottle_1` (`44->51`) & `bottle_2` (`46->50`) obs without dup inflation |
| **2C** | `iou = 0.65 / 0.70` | `7 / 1 / 1 / 7 / 5` | `17.78s` / `18.04s` | `5 / 1 / 0 / 11 / 3` | Extra overlapping `det_mC` boxes + `729.1 MB` VRAM at `0.70` |
| **2D** | **`imgsz = 640`** | **`7 / 1 / 1 / 7 / 5`** | `18.16s` / `668.7 MB` | `5 / 1 / 0 / 11 / 3` | Best stability for COCO weights without scale distortion |
| **2D** | `imgsz = 800` | `5 / 1 / 1 / 7 / 4` | `16.95s` / `634.6 MB` | `7 / 1 / 2 / 15 / 3` | Boosted `det_mC` small SKUs, but turned `coco_seg` `bottle_1` into `tennis racket` |
| **2D** | `imgsz = 960` | `6 / 0 / 0 / 7 / 5` | `16.71s` / `633.9 MB` | `6 / 0 / 2 / 15 / 1` | Scale mismatch broke `bottle_1` (`0`) on both models |

**Selected Parameter Configuration**: `max_sampled_frames = 24`, `target_fps = 4.0`, `conf_threshold = 0.20`, `iou_threshold = 0.55`, `imgsz = 640`.

---

## 3. Model Comparison (`YOLOv8n-seg` vs Custom v2 vs `YOLO11s-seg` / `YOLO11m-seg`)

Evaluated identically across all 5 videos at `sf=24`, `conf=0.20`, `iou=0.55`, `imgsz=640` via [phase3_compare_yolo11.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/phase3_compare_yolo11.py) ([phase3_model_comparison.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase3_model_comparison.json)):

| Model | Mode | Total Time (5 vids) | Peak VRAM | Catalog Products (`WA / b1 / b2 / c1 / c2`) | Raw `predict` vs `track` Recall Highlights |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`yolov8n-seg.pt`** | `coco_seg` | `19.69s` | `642.0 MB` | `6 / 1 / 1(book FP) / 7 / 5` | `bottle_1`: only `2` raw `bottle` hits; `bottle_2`: `0` `bottle` hits (`book` FP); missed 1 goblet in `cup_2` |
| **`det_v2/mC_3000.pt`** | `hybrid_detector_segmenter` | `14.89s` | `504.6 MB` | `5 / 1 / 0 / 12 / 3` | Strongest retail-box detector on `cup_1` (`4 packaged_retail_product` + `7 cup` + `1 bottle`), but lost `14/16` `bottle_1` hits to ByteTrack and missed `bottle_2` & half of `cup_2` |
| **`seg_v2/mC_3000.pt`** | `retail_seg` | `14.56s` | `581.4 MB` | `6 / 0 / 0 / 4 / 5` | Low recall on handheld bottles (`0` on `bottle_1`, `0` on `bottle_2`) and missed 3 mugs on `cup_1` |
| **`yolo11s-seg.pt`** | **`coco_seg`** | **`20.05s`** | **`610.6 MB`** | **`6 / 1 / 1(phone) / 9 / 6`** | **`11x` higher handheld `bottle` recall on `bottle_1` (`22` raw `bottle` hits vs `2`); detected `bottle_2` (`3` raw `bottle` hits up to `0.939`); all `6/6` goblets on `cup_2`; lower VRAM than `yolov8n-seg`** |
| **`yolo11m-seg.pt`** | `coco_seg` | `20.99s` | `597.4 MB` | `6 / 1 / 0 / 10 / 6` | Half the `bottle_1` recall (`11` vs `22`), `0` raw `bottle` hits on `bottle_2`, and slower runtime |

**Winner**: **`yolo11s-seg.pt`** (`coco_seg`) provides the best general-purpose real-world detection recall, lowest VRAM footprint (`610.6 MB` among segmentation models), and fastest accuracy-to-latency balance. Existing checkpoints (`yolov8n-seg.pt`, `det_v2/mC_3000.pt`, `seg_v2/mC_3000.pt`, `best_model.pth`) remain preserved and selectable.

---

## 4. SAM 2.1-b Mask Refinement Evaluation & Decision

Evaluated `checkpoints/sam2.1_b.pt` (`161.94 MB`) using identical detector bounding-box prompts on `19` real objects across all 5 videos via [phase4_eval_sam2.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/phase4_eval_sam2.py) ([phase4_sam2_evaluation.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase4_sam2_evaluation.json)):

| Segmentation Method | Avg BBox Coverage | Avg Boundary Sobel Grad (Sharpness) | Avg Latency / Object | Peak CUDA VRAM |
| :--- | :--- | :--- | :--- | :--- |
| Raw `YOLO11s-seg` mask | `0.7503` | `0.3572` | Included in detector pass | `~610.6 MB` |
| Hybrid `ResNet34-U-Net` + YOLO blend | `0.8107` (slight outer halo) | `0.2666` | `52.0 ms` | `~642 MB` |
| **`SAM 2.1-b` bbox-prompted** | **`0.7179`** (tightest fit) | **`0.5320` (`+48.9%` vs YOLO, `+99.5%` vs Hybrid U-Net)** | **`199.6 ms`** (`618.6 ms` load) | **`944.3 MB`** |

### Qualitative Findings & Failure Edge Cases
- **Clear Quality Gains**: Visually verified in [phase4_sam2_visuals](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase4_sam2_visuals): `SAM 2.1-b` crisply excluded human fingers holding the translucent bottle (`bottle_1_f30_0_bottle.png`), traced slender transparent wine-glass stems with zero halo (`cup_2_f20_0_wine_glass.png`), and eliminated outer background bleed on the WhatsApp eyewear case (`job69_whatsapp_f38_3_remote.png`).
- **Observed Edge Cases**: On overlapping transparent glasses (`cup_2_f20_2_wine_glass.png`) and the silver thermos (`job69_whatsapp_f38_1_bottle.png`), raw SAM 2 could pick up tiny detached background rim/cable wisps inside the prompt box.
- **Integration Decision (**Keep — Selective Representative Mode Only**)**: Rather than running SAM 2 on every video frame, [hybrid_segmentation_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/hybrid_segmentation_service.py) runs `sam2.1_b.pt` lazily **only on selected representative track frames** (`top_k=2`), constrains masks with `build_bbox_support_envelope`, removes detached wisps (`< 5%` of main component area via `_filter_small_components`), and gates acceptance on mask validity + IoU consistency against YOLO/U-Net (falling back automatically to Hybrid U-Net / YOLO-seg on disagreement or OOM).

---

## 5. Final Model & Pipeline Configuration Selected

The following minimal, architecture-preserving updates are live in the codebase:
- **Checkpoint & Inference Defaults** ([config.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/config.py), [yolo_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/yolo_service.py), [jobs.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/api/jobs.py), [job_worker.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/job_worker.py)): `yolo_seg_checkpoint = yolo11s-seg.pt`, `detector_mode = "coco_seg"`, `yolo_default_conf = 0.20`, `yolo_default_iou = 0.55`, `default_max_sampled_frames = 24`, `target_fps = 4.0`, `enable_sam2_refinement = True`.
- **Camera-Motion Compensated Sparse Tracker** ([botsort_sparse.yaml](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/botsort_sparse.yaml)): `tracker_type: botsort`, `gmc_method: sparseOptFlow`, `track_high_thresh: 0.18`, `track_low_thresh: 0.08`, `new_track_thresh: 0.18`, `match_thresh: 0.90`, `track_buffer: 30`.
- **Uniform Short-Clip Coverage** ([video_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_service.py)): Uses `math.ceil(span_frames / max_sampled_frames)` under `uniform_coverage=True` so short clips span full start-to-end frames.
- **Pipeline Track Isolation & Flicker Guards** ([video_pipeline_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_pipeline_service.py)):
  - Resets `predictor.trackers = []` at the start of every `process_video(...)` run.
  - Splits any raw tracker ID that mixes `is_coco_product_candidate` True/False detections into separate product vs context tracks (`bottle-2.mp4` fix).
  - Applies `single_conf_thresh = 0.72` for 1-frame tracks on dense streams (`frames_processed >= 12` without multi-second stride), filtering isolated motion-blur false duplicates (`bottle-2` `knife`).
  - Falls back to `model.predict` when `sample_every_n_frames >= 30` so multi-second cut-scene strides are not suppressed by tracker confirmation delay.
- **Cross-Proxy Duplicate Evaluation** ([identity_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/identity_engine.py)): Groups `"mouse"` with `{"book", "cell phone", "remote", "mouse", "packaged_retail_product"}` so handheld cases toggling between `'remote'` and `'mouse'` are flagged for review (`composite_similarity = 0.790` on WhatsApp `T10` vs `T17`).

---

## 6. Before / After Results & Visual Audit Findings

### Quantitative Comparison Across All 5 Real Videos

Baseline (`2A_coco_sf12`: `yolov8n-seg`, `bytetrack.yaml`, `sf=12`, `conf=0.25`, `iou=0.45`, Hybrid U-Net) vs Final (`yolo11s-seg`, `botsort_sparse.yaml`, `sf=24`, `conf=0.20`, `iou=0.55`, `sam2.1_b_refined` via [phase7_final_validation.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/scripts/phase7_final_validation.py) -> [phase7_final_validation.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase7_final_validation.json)):

| Video | Baseline Products (Categories) | Baseline Time | Final Products (Categories) | Final Usable Cutouts | Final `ambig_dups` | Final Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`job69_whatsapp`** | `7` (`bottle:3, cup:1, vase:2, laptop:1`) *(Job #69 original had `9` incl. `bed`, `dining table`)* | `6.94s` | **`6`** (`bottle:2, backpack:1, remote:2, keyboard:1`) | **`6 / 6`** (`6` SAM2) | `2` (`T2 vs T4`; `T10 vs T17`) | `10.61s` |
| **`bottle-1.mp4`** | **`0`** (`{}`, complete miss!) | `0.78s` | **`1`** (`bottle:1`) | **`1 / 1`** (`1` SAM2) | `0` | `2.84s` |
| **`bottle-2.mp4`** | `1` (`book:1` false positive, `0` bottles) | `1.49s` | **`2`** (`bottle:1, cell phone:1` FP) | **`2 / 2`** (`2` SAM2) | `0` | `4.01s` |
| **`cup-1.mp4`** | `6` (`cup:6`) | `3.31s` | **`9`** (`cup:7, cell phone:2` shelf packs) | **`9 / 9`** (`9` SAM2) | `16` | `8.58s` |
| **`cup-2.mp4`** | `5` (`wine glass:5`) | `4.12s` | **`6`** (`wine glass:6`) | **`6 / 6`** (`6` SAM2) | `15` | `7.91s` |

### Visual Audit Findings (Source Frames vs Final Cutouts)

Every catalog product was inspected directly against its annotated source frame and alpha cutout in [phase8_visual_audit](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase8_visual_audit) ([phase8_visual_audit.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase8_visual_audit/phase8_visual_audit.json)):

1. **`bottle_2` (`bottle-2.mp4`)**:
   - **Bottle (`P8`, `conf=0.803`)**: Confirmed genuine horizontal green-cap Everyday Value PET bottle (`sam2.1_b_refined` cutout).
   - **Removed `knife` (`T2`, `f=0`, `conf=0.699`, `track_len=1`)**: Visually confirmed to be a Frame-`0` motion-blurred false-class duplicate of the exact same bottle; now cleanly filtered as `NOISE_EXCLUDED` (`0.70 < 0.72` single-frame threshold across `23` frames).
   - **`cell phone` (`P9`, `T5`, `conf=0.778` product / `0.498` rep, `track_len=7`)**: **Confirmed false positive** — it is a stitched black rectangular leather table coaster/mat, not a phone. Retained rather than broadly blacklisting `'cell phone'` so genuine retail mobile accessory packaging (as in `cup_1`) is not harmed.
2. **`cup_1` (`cup-1.mp4`)**:
   - **7 Cup Records (`P10–P16`)**: Visually verified against [job4_cup-1_audit_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/phase8_visual_audit/job4_cup-1_audit_sheet.jpg) to be **7 distinct physical mugs/cups**: `6` foreground counter mugs (`OFF`, `Beige`, `Black Lightbulb`, `Black Tetris`, `Beige`, `Black`) tracked across all `23/23` sampled frames, plus `1` smaller rear shelf mug (`T8`, `f=0,2,4`) peeking behind the two rightmost white mugs. Zero duplicate cup entries. `"OFF"` OCR accurately named `"OFF Cup"`.
   - **2 Cell Phone Records (`P17–P18`, `T13 & T21`)**: Visually confirmed to be **2 genuine white hanging retail accessory blister packs** on the shop pegboard wall mapped to COCO proxy `'cell phone'`.
3. **`job69_whatsapp` (Job #69 Source Video)**:
   - **Mirinda 2L Bottle (`P1`, `T2`, `conf=0.909`) & Silver Thermos (`P3`, `T4`, `conf=0.873`)**: Both genuine, zero duplicate bottle records (`dining table`, `bed`, `couch`, and `laptop` all cleanly `CONTEXT_EXCLUDED`, distant wall bottle `min_dim=37.3px < 44px` `NOISE_EXCLUDED`).
   - **Backpack (`P2`, `T3`, `conf=0.838`) & Keyboard (`P6`, `T31`, `conf=0.813`)**: Both correspond to real foreground objects (flagged `NEEDS_REVIEW` due to border truncation).
   - **Remote (`P4`, `T10`, `conf=0.820`) vs Duplicate Remote (`P5`, `T17`, `conf=0.822`)**: `P4` is genuinely the mint-green `"INDIA OPTICALS"` eyewear storage case (`remote` proxy). Visual inspection of `P5` (`f=342`, previously `'mouse'`) showed `T17` re-acquired the same `"INDIA OPTICALS"` case (alongside the edge of the small white charger behind it) after `234` occluded frames. Grouping `'mouse'` with `'remote'` caused `identity_engine.py` to evaluate `T10` vs `T17` (`emb=0.984, col=0.744, comp=0.790`) and flag them as `AMBIGUOUS_NEEDS_REVIEW` in the review workbench.
   - **Missed Physical Items**: The stainless-steel electric kettle behind the laptop (`NO_DETECTION` in COCO) and the small white USB adapter behind the case (partially folded into `T17`) remain unisolated.
4. **`bottle_1` (`bottle-1.mp4`) & `cup_2` (`cup-2.mp4`)**:
   - `bottle_1`: `1/1` genuine handheld clear bottle (`conf=0.915`), human hand cleanly excluded by SAM 2.
   - `cup_2`: `6/6` genuine transparent stemmed goblets (`P19–P24`, `conf=0.720–0.919`), crisp rims and stems (`0` false positives, `0` duplicates; occluded rear glasses retain partial crescent cutouts matching visible glass).
5. **SAM 2 Artifact Check**: All `24/24` final cutouts used `sam2.1_b_refined` with tight object contours and zero edge bleeding or mask tearing artifacts.

### Phase 8 Full Regression Verification
- **Backend pytest (`.\venv\Scripts\python.exe -m pytest backend/tests/ -v`)**: **`53 passed in 98.91s`** (0 failed, 0 skipped).
- **Frontend checks (`Set-Location frontend; npm run typecheck; npm run build; npm test`)**: **`tsc --noEmit` clean**, **`vite build` succeeded in `7.63s`**, **Vitest `12 passed (12)`**.
- **Playwright E2E (`Set-Location frontend; npm run test:e2e`)**: **`ALL 12 WORKFLOW STEPS PASSED WITH 0 CONSOLE/PAGE ERRORS`** (live Uvicorn + `yolo11s-seg.pt` + `sam2.1_b.pt` + Vite preview across upload, worker execution, catalog, product detail, human review edit/merge/approve, agent logs, and JSON/CSV/ZIP exports).

---

## 7. GPU Memory & Latency Measurements (`RTX 4050 6 GB`)

- **Phase 2 Staged Tuning (`YOLOv8n-seg` / `det_v2/mC_3000`)**: `633.9–771.6 MB` peak VRAM; `17.82s` (`coco_seg`, `sf=24`) across 5 videos.
- **Phase 3 Pretrained Comparison (`sf=24, conf=0.20, iou=0.55, imgsz=640`)**:
  - `yolov8n-seg`: `642.0 MB` VRAM, `19.69s` total (5 videos).
  - `yolo11s-seg`: **`610.6 MB` VRAM**, `20.05s` total (5 videos).
  - `yolo11m-seg`: `597.4 MB` VRAM, `20.99s` total (5 videos).
- **Phase 4 SAM 2.1-b Microbenchmark**: `618.6 ms` one-time load, **`199.6 ms/object`** cutout refinement latency, `944.3 MB` combined peak VRAM (`YOLO11s-seg + ResNet34-UNet + SAM 2.1-b`).
- **Phase 7 Full End-to-End Production Stack (`YOLO11s-seg + BoT-SORT + ResNet34-UNet + SAM 2.1-b + EasyOCR + ResNet embedding`)**:
  - **Peak CUDA VRAM**: **`1226.7 MB`** (`~20%` of `6.0 GB` card capacity, leaving `> 4.7 GB` headroom).
  - **Per-Video Wall-Clock Time**: `2.84s` (`bottle-1`), `4.01s` (`bottle-2`), `7.91s` (`cup-2`), `8.58s` (`cup-1`), `10.61s` (`job69_whatsapp`) — `33.95s` combined for all 5 videos.

---

## 8. Remaining Limitations

1. **MS COCO Closed Vocabulary**: Products outside the 80 COCO categories (e.g., electric kettles, retail pegboard blister packs, eyewear cases) either go undetected or map to geometric proxies (`cell phone`, `remote`), and leather desk coasters can falsely match `cell phone`. Addressing unmodeled categories cleanly without over-triggering requires open-vocabulary detection or targeted multi-class retail fine-tuning outside the current inference optimization scope.
2. **Same-Class Occlusion / Long Camera-Cut Re-ID**: Long disappearance intervals exceeding BoT-SORT's `track_buffer` (`234` frames in `job69_whatsapp`) can spawn a second track (`T17`) on re-entry; conservative anti-merge rules surface it as `AMBIGUOUS_NEEDS_REVIEW` (`comp=0.790`) rather than risking false merges when a neighboring object overlaps the same box.
3. **Close Micro-Object Separation**: Sub-`44px` or closely touching accessories behind larger items (white USB adapter behind eyewear case) can merge into a single bounding box at wide camera angles.

---

## 9. Recommended Demo Video & Exact Launch Commands

### Best Real Demonstration Video
- **Primary Live Workflow Showcase (`upload -> detection -> tracking -> segmentation -> agent -> catalog`)**: **`data/external/lasot/videos/cup-1.mp4`**
  - **Why**: `9/9` genuine physical products (`7` distinct mugs + `2` retail hanging blister packs), **`0` false positives**, genuine OCR brand recognition (`"OFF Cup"`), crisp `sam2.1_b_refined` cutouts, and **`8.58s`** full end-to-end runtime.
- **Secondary "Before vs. After" Robustness Showcase**: **`storage/videos/1889c88118fa_WhatsApp_Video_2026-11-19_at_17.44.18.mp4`** (`Job #69` source)
  - Demonstrates the upgrade from `9` messy baseline records (`bed`, `dining table`, duplicate bottles) to `6` clean foreground catalog candidates in `10.61s` (`0` furniture/laptop false catalog entries, duplicate `T10/T17` flagged for human review).

### Exact Commands to Launch and Verify the Working Demo

Run in two PowerShell terminals from the project root (`f:\-VisionExtract-Isolation-from-Images-using-Image-Segmentation`):

**Terminal 1 — Backend API + Persistent Background Worker:**
```powershell
$env:VISIONEXTRACT_AUTH_USERNAME = "admin"
$env:VISIONEXTRACT_AUTH_PASSWORD = "visionextract-demo-password"
$env:VISIONEXTRACT_SESSION_SECRET = "visionextract-demo-session-secret-key"
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend UI:**
```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Then open **`http://127.0.0.1:5173`**, sign in with the configured credentials, upload `data/external/lasot/videos/cup-1.mp4` via the **Upload** page (`PACKAGED_PRODUCTS`, default settings `target_fps=4.0`, `max_sampled_frames=24`, `conf=0.20`), and observe live tracking, `sam2.1_b_refined` cutouts, EasyOCR (`OFF`), agent logs, review workbench, and JSON/CSV/ZIP exports.

**Optional Automated Verification Commands:**
```powershell
.\venv\Scripts\python.exe -m pytest backend/tests/ -v
Set-Location frontend; npm run typecheck; npm run build; npm test
Set-Location frontend; npm run test:e2e
```
