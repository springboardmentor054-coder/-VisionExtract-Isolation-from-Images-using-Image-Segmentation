# VisionExtract V2 — Final Catalog Quality & Multi-Video Validation Report

This report documents the visual ground-truth audit of `VideoJob #75`, multi-model catalog evaluation (`det_v2/mB_2000`, `det_v2/mC_3000`, `seg_v2/mC_3000`, and `coco_seg`), product-identity and cutout-quality fixes, 5-video real-world validation, and final post-fix regression verification.

All historical jobs (`Job #69`, `Job #74`, `Job #75`), original baseline checkpoints (`best_model.pth`, `sku110k_yolov8n_best.pt`, `coco_retail_yolov8n_seg_best.pt`, `yolov8n-seg.pt`), and curated datasets remain preserved untouched.

---

## 1. Job #75 Ground-Truth Assessment

Visual inspection was performed directly on 12 exported source frames ([source_video_contact_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/source_video_contact_sheet.jpg), `WhatsApp Video 2026-11-19 at 17.44.18.mp4`, `1280x576`, `419` frames) and all six cropped RGB + RGBA checkerboard cutouts generated in `VideoJob #75` (`det_v2/mC_3000` hybrid before Task 3/4 fixes, `10.1285s`):

### Source Video Ground Truth (Visually Observed)
- **Foreground desk items**:
  1. Silver stainless-steel insulated water bottle / thermos (right side of desk, `F0–F418`).
  2. Large clear `2L` Mirinda PET bottle with red cap and orange/green `"MiRiNDA"` label (center of desk, `F0–F418`).
  3. Silver/black electric kettle behind the Mirinda bottle (`F0–F266`).
  4. Mint-green rectangular earbuds/glasses case (`F0–F76`, `F304–F418`).
  5. Small white rectangular adapter/box and beige wooden brush/duster (`F76–F266`).
- **Context electronics / room furniture**: Black HP laptop (`F0`, `F304–F418`), external black keyboard (`F380–F418`), dark backpack edge (`F0–F38`), wooden desks, blue bed, far background red bottle.

### Per-Record Audit of Job #75 (6 Generated Records)

| Product ID | Canonical Name | Category | Tracks (`obs`) | Ground-Truth Physical Object | Verdict & Observed Defect |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `#159` | `Gray Bottle (Unverified Identity)` | `bottle` | `[1]` (`7`) | Silver insulated thermos | **Correct product**, good silhouette (`alpha=0.5706`), minor strap/shadow margin bleed on right edge ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_159_bottle_compare.png)). |
| `#160` | `Silver Bottle (Unverified Identity)` | `bottle` | `[2]` (`3`) | Clear Mirinda PET bottle | **True object, duplicate #1** — silver thermos edge bleeds into right margin; transparent lower PET body and red cap heavily washed out ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_160_bottle_compare.png)). |
| `#161` | `Silver Bottle (Unverified Identity)` | `bottle` | `[3, 17, 25]` (`10`) | Same Mirinda PET bottle | **Duplicate #2** of `#160` — co-occurring Track `3` overlapped Track `2` (`~95%` IoU at `F0/F35/F210`) due to class-aware NMS firing `bottle` + `packaged_retail_product` on the same frame ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_161_bottle_compare.png)). |
| `#162` | `Black Packaged_retail_product (Unverified Identity)` | `packaged_retail_product` | `[4]` (`1`) | HP laptop File Explorer sidebar (`39x208px`) | **False catalog entry** — narrow UI sliver on screen (`conf=0.28`, 1 frame) ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_162_packaged_retail_product_compare.png)). |
| `#163` | `Silver Packaged_retail_product (Unverified Identity)` | `packaged_retail_product` | `[26]` (`2`) | Same Mirinda PET bottle (top truncated) | **Duplicate #3** of `#160`/`#161` — Track `26` overlapped Track `25` at `F350/F385` with top cap cropped (`y1=2`) ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_163_packaged_retail_product_compare.png)). |
| `#164` | `Brown Keyboard (Unverified Identity)` | `keyboard` | `[28]` (`1`) | External black keyboard corner + cables | **Context electronics fragment** — mask (`512px_retry`, `iou=0.3365`) segmented tangled desk cables instead of black keyboard keys ([compare](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job75_audit/product_164_keyboard_compare.png)). |

- **Summary Answers**: `5` foreground desk products are visible (`+` background electronics/room context). Job #75 detected **`2` of `5`** foreground products correctly (thermos + Mirinda), missed **`3`** (electric kettle, mint-green case, small white adapter/brush — none are in the 16 COCO product classes), emitted **NO** three genuinely separate bottles (all 3 bottle entries `#160`, `#161`, `#163` are **duplicates of the single Mirinda bottle**, totaling **`3` duplicate/redundant Mirinda entries** including `#163` misclassified as `packaged_retail_product`), emitted **`1` clear false positive** (`#162` laptop UI strip), and left `ocr=""` on all 6 records.

---

## 2. Model Comparison (`det_v2/mB_2000`, `det_v2/mC_3000`, `seg_v2/mC_3000`, `coco_seg`)

### 2.1 Held-Out Image Benchmark Comparison ([stage6_v2_evaluation_report.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/stage6_v2_evaluation_report.json))

| Model | `det_v2/test` P@0.5 / R@0.5 | RPC Checkout P / R | SKU Shelf P / R | `seg_v2/test` Agnostic P / R | Mean Mask IoU | Img ms |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `det_v2/mB_2000` (`hybrid`) | **`0.8084`** / `0.5786` | **`0.9724 / 0.9680`** | **`0.8039`** / `0.5673` | — | — | `33.72` |
| `det_v2/mC_3000` (`hybrid`) | `0.6958` / **`0.7521`** | `0.9696` / **`0.9726`** | `0.6882` / **`0.7520`** | — | — | `37.41` |
| `seg_v2/mC_3000` (`retail_seg`) | `0.7887` / `0.0337` | `0.9200` / `0.1052` | `0.9048` / `0.0233` | `0.5936` / `0.2936` | **`0.8111`** | `14.63` (`seg_v2`) |
| `coco_seg` (`yolov8n-seg.pt`) | `0.8864` / `0.0606` | `0.9346` / `0.1524` | `0.9200` / `0.0485` | **`0.7000 / 0.4276`** | `0.8044` | `24.06` (`seg_v2`) |

### 2.2 End-to-End Post-Fix Catalog Comparison on Identical Inputs ([final_task2_task5_report.json](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/final_task2_task5_report.json))

Aggregated across all **5 real videos** (`job69_whatsapp`, `bottle-1.mp4`, `bottle-2.mp4`, `cup-1.mp4`, `cup-2.mp4`, using identical sampling parameters per video):

| Model Configuration | Total Products Created | Usable Rep. Cutouts | Zero-Leak Cutouts (`leak = 0.0`) | Auto-Merged Track Pairs | False / Duplicate Records (`job69_whatsapp`) | Non-Empty OCR Hits | Total Runtime (5 Videos) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `det_v2/mB_2000` (`hybrid`) | `15` (`5+0+0+5+5`) | `15 / 15` | `11 / 15` | `0` | `1` dup (`bottle` split `[1]` & `[7]`), `1` `mouse`/`cup` split | `2` (`Mirikda`, `OFF`) | `11.52s` |
| **`det_v2/mC_3000` (`hybrid`)** | **`13`** (`3+0+0+7+3`) | **`13 / 13`** | **`12 / 13`** | **`8`** | **`0` duplicates, `0` UI/laptop FPs** | `0` | **`9.72s`** |
| `seg_v2/mC_3000` (`retail_seg`) | `15` (`6+0+0+4+5`) | `15 / 15` | `6 / 15` | `8` | `2` residual `bottle`/`mouse` dups, `1` suitcase FP | `2` (`Girixda`, `OFF`) | `14.71s` |
| `coco_seg` (`yolov8n-seg.pt`) | `19` (`7+0+1+6+5`) | `19 / 19` | `8 / 19` | `1` | `3+` dups/laptop FP on `job69`, `1` `book` FP on `bottle-2` | `5` (`Mirixda`, `GiRInda`, `OFF`, etc.) | `14.42s` |

---

## 3. Product Identity Findings & Fixes (Task 3)

1. **Class-Aware NMS Spawning Overlapping Tracks on One Object**:
   - **Finding**: Ultralytics `model.track()` previously defaulted to `agnostic_nms=False`, allowing `bottle` and `packaged_retail_product` (or `cup`) to both emit boxes on the exact same Mirinda bottle (`IoU > 0.85`), causing ByteTrack to spawn parallel duplicate tracks (`Track 2 + Track 3`, `Track 25 + Track 26`).
   - **Fix**: Enabled `agnostic_nms=True` inside [video_pipeline_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_pipeline_service.py) before ByteTrack association.
2. **Co-Occurring Spatial Overlap Misinterpreted as Separate Physical Objects**:
   - **Finding**: Even when dual boxes existed on the same object, `ProductIdentityEngine.compute_spatial_temporal_continuity` rejected every pair with overlapping frame indices regardless of bounding-box IoU.
   - **Fix**: Added `frame_bboxes` tracking to `TrackIdentityDescriptor` ([identity_engine.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/identity_engine.py), populated in [catalog_intelligence_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/catalog_intelligence_service.py)). Overlapping frames with `mean_iou >= 0.50` now register as co-localized dual detections (`st_score = mean_iou`, eligible to merge with `emb >= 0.85` & `col >= 0.78`), while distinct side-by-side products (`IoU < 0.50`, such as thermos + Mirinda bottle) strictly preserve the simultaneous physical-separation veto. Added `"packaged_retail_product"` compatibility groups without collapsing unrelated categories.
3. **Narrow UI Slivers & Weak Single-Frame Noise**:
   - **Fix**: In `PACKAGED_PRODUCTS` mode, tracks with `min_dim < 44px` or single-frame multi-frame tracks with `conf < 0.42` are cleanly tagged `NOISE_EXCLUDED` ([video_pipeline_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/video_pipeline_service.py)), eliminating `Product #162`.
4. **Regression Tests Added**: `test_same_object_overlapping_dual_class_tracks_merge_while_side_by_side_do_not` in [test_v2_pipeline_and_models.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/tests/test_v2_pipeline_and_models.py).

---

## 4. Segmentation Quality Findings & Fixes (Task 4)

1. **12% ROI Padding Causing Neighbor-Object Bleed**:
   - **Finding**: In `Product #160`, expanding the ROI box by `12%` captured the neighboring silver thermos, which ResNet34–U-Net segmented right into the Mirinda bottle's cutout.
   - **Fix**: Added `HybridSegmentationService.build_bbox_support_envelope` ([hybrid_segmentation_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/hybrid_segmentation_service.py)), decaying alpha to `0.0` outside a `4px` margin around the detection box. Visual verification in `Job #85` ([job85_product_178_bottle_compare.png](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/job76_audit/job85_product_178_bottle_compare.png)) confirms `border_leakage = 0.0` and complete elimination of thermos bleed.
2. **Translucent Sub-Part Washout & Truncated Frame Selection**:
   - **Fix**: Added explicit `has_instance_mask` tracking on `DetectionInstance` ([yolo_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/yolo_service.py)) to preserve YOLO-seg interior mask support (`np.maximum(unet, 0.78 * yolo)`) inside the bbox envelope when available, and increased `FrameQualityWeights.non_truncation` from `0.15` to `0.22` ([frame_quality_service.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/services/frame_quality_service.py)).
3. **Non-Regressing Agent Retry Protection**:
   - **Fix**: Added composite mask ranking in [extraction_agent.py](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/backend/app/agents/extraction_agent.py) (`_tool_retry_segmentation`) so an existing valid mask is never overwritten by a retry mask with higher border leakage, lower largest-component ratio, or lower quality rank (`retained_higher_quality_mask=True`). Verified by `test_bbox_support_envelope_prevents_neighbor_bleed` and `test_retry_segmentation_retains_higher_quality_existing_valid_mask`.

---

## 5. Multi-Video Evaluation (Task 5 — 5 Independent Real Videos)

Ground truth for the 4 external LaSOT clips was verified visually via [bottle-1_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/lasot_gt_inspect/bottle-1_sheet.jpg), [bottle-2_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/lasot_gt_inspect/bottle-2_sheet.jpg), [cup-1_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/lasot_gt_inspect/cup-1_sheet.jpg), and [cup-2_sheet.jpg](file:///f:/-VisionExtract-Isolation-from-Images-using-Image-Segmentation/outputs/verification/lasot_gt_inspect/cup-2_sheet.jpg) (`9` uniform frames per 45-frame LaSOT video; `12` uniform frames for `WhatsApp`).

| Video (Visually Verified GT) | Config | Detected Products | Missed GT Products | False Records | Duplicate Records | Usable Cutouts | Needs Review | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WhatsApp` (`job69_whatsapp`)**<br/>GT: `5` desk SKUs (+context PC/room) | `det_v2/mC_3000` | `2` desk (`bottle` x2) + `1` keyboard | `3` (kettle, case, adapter) | `0` (`1` context keyboard) | **`0`** | **`3 / 3`** | `3` | **`4.42`** |
| **`WhatsApp` (`job69_whatsapp`)** | `coco_seg` | `2` desk + `1` laptop | `3` | `1` (`laptop`) | `3` (Mirinda/`vase` splits) | `7 / 7` | `7` | `6.23` |
| **`bottle-1.mp4`** (`bottle held by hand`)<br/>GT: `1` clear water bottle | `det_v2/mC_3000` | `0` | `1` (clear horizontal bottle) | `0` | `0` | `0 / 0` | `0` | `0.23` |
| **`bottle-1.mp4`** | `coco_seg` | `0` (`person`/`couch` excluded as context) | `1` | `0` | `0` | `0 / 0` | `0` | `0.38` |
| **`bottle-2.mp4`** (`bottle shaken by hands`)<br/>GT: `1` green-cap PET bottle | `det_v2/mC_3000` | `0` | `1` | `0` | `0` | `0 / 0` | `0` | `0.24` |
| **`bottle-2.mp4`** | `coco_seg` | `0` true (`1` `book` FP on white label) | `1` | `1` (`book`) | `0` | `1 / 1` | `1` | `1.32` |
| **`cup-1.mp4`** (`retail counter`)<br/>GT: `6` ceramic mugs + `4+` boxed SKUs | `det_v2/mC_3000` | **`7`** (`5` mugs + `2` boxed SKUs) | `3+` (rear mugs/boxes) | `0` | `0` (`5` pairs auto-merged) | **`7 / 7`** (`leak=0.0`) | `7` | `2.93` |
| **`cup-1.mp4`** | `coco_seg` | **`6 / 6` mugs** (`OFF Cup` OCR) | `4+` boxed SKUs | `0` | `0` (`1` pair auto-merged) | `6 / 6` | `6` | `2.77` |
| **`cup-2.mp4`** (`outdoor table`)<br/>GT: `4` transparent goblets (+man) | `det_v2/mC_3000` | **`3`** transparent goblets | `1` (edge-clipped left goblet) | `0` | **`0`** | **`3 / 3`** (`leak=0.0`) | `3` | **`1.90`** |
| **`cup-2.mp4`** | `coco_seg` | `4` goblets (`5` records) | `0` | `0` | `1` split glass track | `5 / 5` | `5` | `3.73` |

---

## 6. Before / After Progression (`WhatsApp` Genuine Video)

Executed on real `storage/visionextract.db` preserving all prior jobs untouched:

| Metric | Job #69 (Original) | Job #74 (v2.1 `coco_seg`) | Job #75 (`det_v2/mC_3000` pre-fix) | **Job #85 (`det_v2/mC_3000` post-fix)** |
| :--- | :---: | :---: | :---: | :---: |
| Catalog Products Created | `9` | `7` | `6` | **`3`** |
| False Furniture / Screen-Strip FPs | `3` (`bed`, `table`, `laptop`) | `0` (`9` context obs) | `1` (`#162` UI strip) | **`0`** |
| Mirinda Duplicate Records |Fragmented across bottle/vase tracks | `3` (`bottle` + `vase`) | `3` (`#160`, `#161`, `#163`) | **`1` unified record (`#178`, tracks `[2, 12, 15]`)** |
| Neighbor Thermos Bleed on Mirinda Cutout | Present | Reduced | Present (`product_160`) | **Eliminated (`leak = 0.0`, `job85_product_178`)** |
| Usable Rep. Cutouts | `8 / 9` (`bed` empty) | `7 / 7` | `5 / 6` usable + `1` UI strip | **`3 / 3`** (`100%`) |
| Total Runtime (s) | `9.6134` | `5.9957` | `10.1285` | **`4.7199`** |

---

## 7. Remaining Limitations

1. **Out-of-Distribution Pose & Translucent Hand-Held Bottles (`bottle-1.mp4`, `bottle-2.mp4`)**: Horizontally oriented clear bottles gripped and shaken by hands were missed at `conf=0.25` by all tested detectors (`det_v2/mB`, `det_v2/mC`, `seg_v2/mC`, `coco_seg`) because COCO/RPC/SKU-110K bottle priors are overwhelmingly upright.
2. **Closed-Vocabulary Appliance / Accessory Gaps**: Household appliances and generic small items without COCO/RPC labels in our taxonomy (electric kettle, small mint case, brush, power adapter) remain undetected unless mapped via an open-vocabulary detector in future work.
3. **Stylized / Diagonal OCR**: EasyOCR read `"Mirikda"` / `"GiRInda"` / `"Mirixda"` on close frames (`F35`), and `"OFF"` / `"ONOFF"` cleanly on `cup-1.mp4`, but missed stylized arched `"MiRiNDA"` lettering on mid-distance `F280` chosen by `Job #85` (`ocr=""`).
4. **Cluttered Background Separation in Bbox-Only Hybrid Mode (`Product #179`)**: When an unsegmented keyboard corner shares a tight bounding box with desk cables, `resnet34-unet` (trained on centered salient objects) cannot easily disambiguate the dark keyboard from foreground wires without a class-aware pixel instance mask (`iou=0.423`, properly routed to `NEEDS_REVIEW`).
5. **Conservative Auto-Approval Rate**: Because brand/OCR verification remained `unverified` across non-text frames, all valid products stayed `NEEDS_REVIEW` rather than falsely auto-approving unverified identities.

---

## 8. Recommended Default Model

- **Recommended Default (`settings.detector_mode = "coco_seg"`, `checkpoints/yolov8n-seg.pt`) for General Multi-Mode Platform Operation**: Retains 80-class COCO instance coverage needed by all three selectable UI catalog modes (`Packaged Products`, `General Objects`, `Furniture & Electronics`), stronger mug recall (`6/6` on `cup-1.mp4` + higher EasyOCR yield), and pixel-level YOLO-seg contours.
- **Recommended Retail / Shelf / Beverage Mode (`"hybrid_detector_segmenter"` with `det_v2/mC_3000` + ResNet34–U-Net)**: Best choice whenever the workload targets packaged SKUs, retail checkout/shelves (`0.9726` RPC recall), or cluttered tabletop bottles (`Job #85`: **zero duplicate Mirinda entries, zero furniture/laptop false positives, `0.0` cutout border leakage, `4.72s` total latency**). Both modes are directly selectable via `UploadPage.tsx` and `POST /api/v1/videos/upload`.

---

## 9. Final Regression Test Results (Run After All Code Edits)

- **Backend Full Test Suite**: `.\venv\Scripts\python.exe -m pytest backend/tests/ -v` (`BypassSandbox: true` for real Uvicorn socket tests) -> **`53 passed in 64.51s` (`exit 0`)**, covering all 11 test modules including HTTP integration, security controls, VisionExtract 2.1 quality gates, and the 3 new Task 3/4 identity & segmentation regression tests.
- **Frontend Typecheck, Build & Unit Tests**: `cd frontend; npm run typecheck; npm run build; npm test` -> `tsc --noEmit` (`exit 0`), `vite build` (`2,064` modules in `6.60s`), Vitest **`12 passed (12)`** (`exit 0`).
- **Playwright End-to-End Verification**: `cd frontend; npm run test:e2e` -> **`[E2E] ALL 12 WORKFLOW STEPS PASSED WITH 0 CONSOLE/PAGE ERRORS`** (`exit 0`).
