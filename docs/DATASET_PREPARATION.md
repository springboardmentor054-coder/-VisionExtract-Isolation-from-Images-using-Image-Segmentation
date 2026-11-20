# VisionExtract 2.0 — External Dataset Acquisition & Preparation Guide

This document provides reproducible instructions, licenses, annotation schemas, split structures, and validation commands for the external datasets under `data/external/` (excluded from Git via `.gitignore`).

## 1. Directory Structure (`data/external/`)

```text
data/external/
├── dataset_manifest.json              # Machine-readable validation & baseline manifest
├── mvtec_d2s/
│   ├── metadata_and_blocker.json      # Official MVTec registration blocker documentation
│   ├── annotations/
│   │   └── d2s_60_categories.json     # Official 60 supermarket product categories
│   └── coco_retail_subset/            # 40-image 10-class retail instance segmentation subset
│       ├── yolo_retail_seg.yaml
│       ├── annotations/instances_{train,val,test}.json
│       ├── images/{train,val,test}/
│       └── labels/{train,val,test}/
├── rpc/                               # Retail Product Checkout (RPC) 200-SKU subset
│   ├── rpc_yolo.yaml
│   ├── annotations/rpc_subset_annotations.json
│   ├── annotations/rpc_categories_200.json
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── lasot/                             # LaSOT video tracking subset (cup-1, cup-2, bottle-1, bottle-2)
│   ├── annotations/lasot_subset_index.json
│   ├── sequences/{cup-1,cup-2,bottle-1,bottle-2}/
│   └── videos/{cup-1,cup-2,bottle-1,bottle-2}.mp4
└── sku110k/                           # SKU-110K crowded retail shelf subset
    ├── sku110k_yolo.yaml
    ├── annotations/sku110k_subset_annotations.json
    ├── images/{train,val,test}/
    └── labels/{train,val,test}/
```

## 2. Official Sources, Versions & License Restrictions

| Dataset | Official Source | Access / Mirror Used | License & Usage Restrictions |
| :--- | :--- | :--- | :--- |
| **MVTec D2S** | `https://www.mvtec.com/company/research/datasets/mvtec-d2s` | Official portal + `vllabnthu/R2SM` | **CC BY-NC-SA 4.0** — Strictly non-commercial research/educational use. Raw images require manual registration token on `mvtec.com`. |
| **RPC (Retail Product Checkout)** | `https://rpc-dataset.github.io/` | Hugging Face `benjamintli/retail-product-checkout` | Academic Research License (Wei et al., CVPR 2019). |
| **LaSOT** | `http://vision.cs.stonybrook.edu/~lasot/` | Hugging Face `l-lt/LaSOT` | LaSOT Benchmark Academic Research License (Fan et al., CVPR 2019). |
| **SKU-110K** | `https://github.com/eg4000/SKU110K_CVPR19` | Hugging Face `benjamintli/sku110k` | Academic Research License (Goldman et al., CVPR 2019). |

## 3. Reproducible Acquisition & Validation Commands

```powershell
# 1. Acquire subsets, convert annotations to YOLO & COCO formats, validate integrity, and run baseline checks
.\venv\Scripts\python.exe backend\scripts\acquire_and_validate_datasets.py

# 2. Run automated dataset validation & loader tests
.\venv\Scripts\python.exe -m pytest backend\tests\test_dataset_milestone.py -v
```
