# ORBITRA — Project Master Plan

**ORBITRA: Satellite Image Triage under Limited Downlink**
*Resource-Aware Satellite Image Triage and Mission Prioritisation System*

> **Status of this document:** updated project specification reflecting confirmed Stage 1–3 outcomes. Stage 1 is complete; Stage 2 core training/evaluation/FP32 export are complete (INT8 investigated and rejected); Stage 3 research computations and held-out test evaluation are complete (code/report archival pending); Stage 4 (backend + frontend) is planned and not started.

---

## 1. Project Overview

ORBITRA is an **offline, software-based research simulation** investigating whether lightweight AI-based satellite image segmentation can improve the prioritisation and delivery of useful Earth-observation imagery under constrained downlink bandwidth.

**Central research question:**

> Can lightweight AI-based satellite image segmentation improve useful information delivery under limited downlink bandwidth while maintaining acceptable segmentation quality and computational efficiency?

ORBITRA is **not** a deployed satellite system. It does **not** involve physical satellite hardware, actual satellite communication, RF transmission, ground-station integration, or real orbital control.

## 2. Scope and Exclusions

**In scope:** offline dataset engineering, model training, ONNX export, INT8 investigation, baseline comparison, full-resolution downlink simulation, statistical evaluation, documentation, and a planned research dashboard (Stage 4).

**Out of scope:** physical satellites, ground stations, RF/link-budget modelling, real contact scheduling, onboard flight software, and claims of deployment readiness.

## 3. Dataset

- **Dataset:** CloudSEN12+ L1C expert-labelled subset (TACO format): <https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>
- **Size:** 10,847 observations (`label_type == high`).
- **Bands:** 13 Sentinel-2 L1C bands on a common 10 m stored grid (coarser native bands resampled nearest-neighbour).
- **Classes:** `0` Clear · `1` Thick Cloud · `2` Thin Cloud · `3` Cloud Shadow · `255` Ignore / invalid.
- **Official geographic ROI-based splits:** Train `9,175` · Validation `612` · Test `1,060`.
- **Radiometric offset:** `DN × 0.0001` retained with no extra correction (35 observations carry `-1000` original product metadata; release already corrected stored TIFFs).
- **Licence:** CC0-1.0.

## 4. Model, Baselines, and Optimisation

- **Proposed model:** U-Net + MobileNetV3-Large (`B02, B03, B04, B08`, 4 classes, 6,023,108 params, Decision 25 4-channel stem).
- **Augmentation:** NumPy flips and `k·90°` rotations (`src/data/augment.py`).
- **Selected deployable model:** **FP32** ONNX (`opset 17`, dynamic batch, fixed `512 × 512` spatial input, **22.98 MB**, SHA-256 `ffc57398cb5ea8fd5584582494315293d35efb51b8ada7c01922606100dc0654`).
- **INT8 investigation:** static INT8 quantisation produced unacceptable accuracy degradation; **no INT8 model was selected for deployment**.
- **Baselines:** Brightness (`B02, B03, B04`) and `s2cloudless` (official 10-band config; no explicit cloud-shadow class).

## 5. Downlink Simulation & Strategies

- **Useful-pixel definition:** Class `0` (Clear) only (explicit mission assumption).
- **Cost denominator:** original compressed TACO TIFF payload byte sizes.
- **Full-resolution tiling:** non-overlapping `512 × 512` tiles with full-image pre-tile validity masking (`612` val / `1,767` tiles; `1,060` test / `2,335` tiles).
- **Ranking formula:** `Score = predicted clear pixels / original payload bytes` (greedy selection, skipping items exceeding remaining budget, deterministic `sample_id` tie-breaking).
- **Strategies:** FIFO, Random (30 seeds), Brightness, `s2cloudless`, U-Net FP32, **Oracle Greedy** (ground-truth Clear px/byte; distinct from the fractional-knapsack upper bound), and All-Clear reference.
- **Budgets:** 10%, 25%, 50%, 75%.
- **Deferred:** non-uniform mission-priority experiment `Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`.

## 6. Key Verified Outcomes

- **Stage 2 held-out test (4-class):** mIoU **69.02%**, Pixel Accuracy **88.35%**, Clear **87.23%**, Thick **84.23%**, Thin **46.38%**, Shadow **58.24%**. (Best val checkpoint: Epoch 15, mIoU `0.7156399936824754`; stopped Epoch 20.)
- **Stage 3 held-out test downlink (% GT Clear delivered):** U-Net FP32 delivers **18.23% / 42.36% / 76.19% / 94.85%** vs. `s2cloudless` **16.66% / 40.06% / 72.61% / 92.04%** and Oracle Greedy **18.67% / 43.05% / 78.04% / 96.63%** at 10/25/50/75% budgets.
- **Test ROI-cluster bootstrap (280 ROIs, 1,000 resamples):** all four 95% CIs for U-Net minus `s2cloudless` exclude zero (`+1.2923`, `+2.1948`, `+3.2061`, `+2.8363` pp).
- Full tables and caveats: [README.md](../README.md) and [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md).

## 7. Stage 4 Product Layer (Planned — Not Started)

- **Backend:** Python + FastAPI (+ Pydantic).
- **Frontend:** React + TypeScript + Vite with Plotly.js ("ORBITRA Mission Console"; **Streamlit rejected**).

## 8. Four-Stage Development Roadmap

| Stage | Weeks | Focus | Status |
|---|---|---|---|
| 1 | 1–2 | Dataset & feasibility | **Completed** |
| 2 | 3–5 | Model development & optimisation | **Core completed** (FP32 selected; INT8 rejected) |
| 3 | 6–8 | Satellite downlink intelligence | **Research completed** (archival/organisation pending) |
| 4 | 9–10 | Product development & demonstration | **Planned / not started** |

See [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md), [RESEARCH_METHODOLOGY.md](RESEARCH_METHODOLOGY.md), [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md), and [DECISION_LOG.md](DECISION_LOG.md).
