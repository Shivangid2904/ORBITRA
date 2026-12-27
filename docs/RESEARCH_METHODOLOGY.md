# ORBITRA — Research Methodology

Technical specification of the dataset, models, baselines, Stage 2 crop-based evaluation, Stage 3 full-resolution downlink simulation, and statistical protocol, verified directly against the organised reports in `reports/` and artifacts in `artifacts/`.

> **Code organisation note:** Core Stage 1–3 pipeline components are now extracted into reusable, tested modules under `src/` (`src/data/tiling.py`, `src/data/manifest.py`, `src/models/inference.py`, `src/baselines/brightness.py`, `src/baselines/s2cloudless_runner.py`, `src/evaluation/bootstrap.py`, `src/optimization/onnx_export.py`, `src/triage/ranking.py`, `src/triage/simulator.py`). Historical one-off experiments (INT8 investigations, radiometric offset audit, Kaggle session tooling) remain preserved unmodified in [`notebooks/ORBITRA_Research_Experiments.ipynb`](../notebooks/ORBITRA_Research_Experiments.ipynb).

---

## 1. Dataset

### 1.1 Source & official splits

**CloudSEN12+ expert-labelled subset (L1C)** in TACO format:
<https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>

| Property | Value |
|---|---|
| Observations | 10,847 (`label_type == high`) |
| Bands | 13 Sentinel-2 L1C bands |
| Stored grid | Common **10 m** grid for all bands (coarser native bands resampled nearest-neighbour) |
| Classes | 4 semantic classes + ignore index `255` |
| Official splits (geographic ROI-based) | Train: **9,175** · Validation: **612** (184 ROIs) · Test: **1,060** (280 ROIs) |
| Licence | CC0-1.0 |

Geographic ROI separation reduces spatial data leakage. Access uses direct `.tacocat` parquet joins (`src/data/cloudsen12_dataset.py`) with HTTP range reads (`source="hf"`) or local snapshots (`source="local"`).

### 1.2 Annotation scheme

| ID | Class |
|---|---|
| 0 | Clear |
| 1 | Thick Cloud |
| 2 | Thin Cloud |
| 3 | Cloud Shadow |
| 255 | Ignore / invalid (structural padding and nodata) |

### 1.3 Input band configuration

| Method | Bands (contract indices) | Layout |
|---|---|---|
| U-Net + MobileNetV3-Large | `B02(1), B03(2), B04(3), B08(7)` | Channels-first `(4, H, W)` |
| Brightness baseline | `B02(1), B03(2), B04(3)` | Channels-first `(3, H, W)` |
| `s2cloudless` | Official 10 bands: `B01(0), B02(1), B04(3), B05(4), B08(7), B8A(8), B09(9), B10(10), B11(11), B12(12)` | Channels-last `(N, H, W, C)` |

### 1.4 Preprocessing, normalisation, and augmentation

- **Scaling:** `reflectance = DN × 0.0001`.
- **Validity masking:** structural zero-padded borders and nodata masked to ignore index `255` (`src/data/preprocessing.py`).
- **Normalisation (`configs/normalization.json`):** global per-channel mean/std accumulated in `float64` over **valid pixels only** from a deterministic 1,000-sample subset of the **training split only** (`259,081,000` valid pixels/channel, 0 skipped; channel order `B02, B03, B04, B08`):
  - Mean: `[0.2050119500679515, 0.20554592669732746, 0.2329434360719419, 0.30139656250510627]`
  - Std: `[0.14014374926495182, 0.13861095263423892, 0.16190741446294224, 0.15073558557056635]`
- **Augmentation (`src/data/augment.py`):** NumPy horizontal/vertical flips and `k·90°` rotations applied jointly to image and mask (Albumentations is not used).

### 1.5 Radiometric offset handling

Audited across all official splits (`data/raw/cloudsen12plus-l1c-high/.tacocat/sample.parquet` and `reports/dataset/radiometric_offset_audit.json`):

| Split | Total observations | Offset 0 | Offset −1000 |
|---|---:|---:|---:|
| Train | 9,175 | 9,146 | 29 |
| Validation | 612 | 609 | 3 |
| Test | 1,060 | 1,057 | 3 |
| **Total** | **10,847** | **10,812** | **35** |

- **Affected validation observations (verified in `reports/dataset/radiometric_offset_audit.json`):**
  - `ROI_12166__20220826T215101_20220826T215101_T15XWK`
  - `ROI_13600__20220309T064721_20220309T064721_T43WFU`
  - `ROI_15885__20220422T053639_20220422T053636_T47WNV`
- **Affected test observations (verified directly in `sample.parquet`):**
  - `ROI_12983__20220806T073619_20220806T074202_T38TQK`
  - `ROI_13870__20220301T031649_20220301T032247_T49SFD`
  - `ROI_14543__20220705T110631_20220705T110948_T29TQH`

`ml:radio_add_offset` preserves original Sentinel-2 product metadata for traceability; the dataset release already shifted the stored TIFF values by `+1000 DN`. ORBITRA retains `reflectance = DN × 0.0001` with **no additional radiometric offset correction** across U-Net FP32, Brightness, and `s2cloudless`.

---

## 2. Model, Training, and FP32 Export

- **Architecture (`src/models/unet_mobilenetv3.py`):** U-Net with MobileNetV3-Large encoder (`6,023,108` parameters, 4 output classes). The encoder input convolution was adapted from 3 → 4 channels by copying pretrained ImageNet RGB weights to `B02, B03, B04` and zero-initialising `B08` (NIR).
- **Training configuration (`configs/train.yaml`):** FP32 precision, Cross Entropy (`ignore_index=255`) + soft-Dice (`dice_weight=1.0`), `AdamW` (`encoder_lr=1e-4`, `decoder_lr=1e-3`, `weight_decay=1e-4`), cosine LR schedule, `batch_size=4`, `crop_size=512`, `early_stopping_patience=5` on validation mIoU, `seed=42`.
- **Training outcome:** maximum 25 epochs; stopped at **Epoch 20**; best checkpoint **Epoch 15** (best validation mIoU: `0.7156399936824754`). Checkpoints preserved in `artifacts/checkpoints/` (git-ignored).
- **Selected deployable model (`artifacts/onnx/orbitra_fp32_metadata.json`):** FP32 ONNX (`opset 17`, dynamic batch dimension, fixed `512 × 512` spatial input, **22.98 MB**, SHA-256 `ffc57398cb5ea8fd5584582494315293d35efb51b8ada7c01922606100dc0654`).
- **CPU inference timing (`reports/stage3/validation/unet_brightness_pixel_metrics.json`):** mean **`133.21 ms` per `512 × 512` tile** (`235.38 s` across `1,767` validation tiles, Kaggle CPU). Measures **model inference only** (excludes preprocessing and data loading). **Peak RAM was not measured.**

### 2.1 INT8 quantisation investigation (validation split only)

Static INT8 quantisation was investigated exclusively on the **validation split** (held-out test split was never used for INT8 tuning/selection):

- **Full validation (`612` observations, `158,548,687` valid pixels, crop-based):**
  - FP32 reference: **`71.56%` mIoU** (`0.7156402`, pixel accuracy `89.12%`).
  - Static MinMax (`orbitra_int8.onnx`, 128 val cal): **`33.51%` mIoU** (`0.3350831`, pixel accuracy `66.54%`) — `reports/stage2/int8_validation_comparison.json`.
  - Static MinMax v2 (`orbitra_int8_v2.onnx`, 100 train cal, `reduce_range=true`): **`18.55%` mIoU** (`0.1854836`, pixel accuracy `52.65%`) — `reports/stage2/int8_v2_validation_comparison.json`.
- **Fixed 50-image diagnostic validation subset (`12,972,428` valid pixels — NOT full validation):**
  - FP32: **`74.13%` mIoU** (`0.7413164`) — `reports/stage2/int8_diagnostic_step4_same50.json`.
  - Static INT8 diagnostic: **`37.14%` mIoU** (`0.3714239`).
  - Percentile 99.9% with SE layers excluded: **`64.94%` mIoU** (`0.6494099`) — `reports/stage2/int8_p99_9_noSE_fixed50.json`.

All static INT8 configurations caused unacceptable accuracy degradation. **No INT8 model was selected for deployment; FP32 ONNX remains official.**

---

## 3. Baseline Configurations

### Brightness baseline (`reports/stage3/validation/brightness_threshold.json`)
- Input bands: `B02, B03, B04`; brightness = `(B02 + B03 + B04) / 3` (reflectance `DN × 0.0001`).
- Prediction rule: Clear when mean reflectance `<= 0.27239999175071716`.
- Calibrated on **200 training scenes** (`seed=42`, `2,000,000` pixels; training-subset F1 `0.7651`). Validation and test labels were **not** used for threshold selection.

### `s2cloudless` baseline (`reports/stage3/test/frozen_test_evaluation_config.json`)
- Version: **`1.7.3`**.
- Threshold: **`0.4`**.
- Parameters: `all_bands=False`, `average_over=1`, `dilation_size=1`, official 10-band input.
- Limitation: `s2cloudless` does not explicitly produce a cloud-shadow class; shadowed pixels may be treated as Clear.

---

## 4. Stage 2 Crop-Based vs. Stage 3 Full-Resolution Evaluation

| Aspect | Stage 2 (4-class segmentation test) | Stage 3 (binary Clear downlink evaluation) |
|---|---|---|
| Spatial coverage | **One `512 × 512` crop per observation** (large `2048 × 2048` scenes use a **centre crop**) | **Full spatial resolution** (`512 × 512` directly; `2048 × 2048` via **16 non-overlapping `512 × 512` tiles**) |
| Validity masking | Per-crop after padding detection | Computed on **full original image before tiling** |
| Validation totals | 612 obs · `158,548,687` valid px | 612 obs (`535 × 512²`, `77 × 2048²`) · 1,767 tiles · `427,080,613` valid px · `262,133,336` GT Clear px · `2,520,116,887` bytes |
| Test totals | 1,060 obs (crop-based) | 1,060 obs (`975 × 512²`, `85 × 2048²`) · 2,335 tiles · 280 ROIs · `583,545,975` valid px · `353,240,288` GT Clear px · `3,452,391,979` bytes |
| Metrics | 4-class mIoU, Pixel Accuracy, per-class IoUs (`reports/stage2/final_test_evaluation.json`) | Validation: binary Clear P/R/F1 + downlink %. Test: downlink % (per-observation Clear counts only; **test pixel-level P/R/F1 unavailable**) |

Stage 2 crop-based metrics are **never** described as full-resolution and are **not** directly comparable with Stage 3 full-resolution binary Clear metrics.

---

## 5. Downlink Simulation & Ranking Protocol

- **Useful-pixel definition:** only **Class 0 (Clear)** counts as useful for the primary mission objective (an explicit mission assumption).
- **Cost denominator:** original compressed **TACO TIFF payload byte sizes**.
- **Budgets:** **10%, 25%, 50%, 75%** of total split payload bytes.
- **Selection:** greedy ranking, skipping observations that exceed remaining budget and continuing to the next eligible observation, with deterministic `sample_id` tie-breaking.

| Strategy | Ranking score / selection rule |
|---|---|
| **FIFO** | Catalog / arrival order |
| **Random** | Uniform random selection across **30 seeds** (mean and std reported) |
| **Brightness** | `predicted_clear_pixels / original_payload_bytes` |
| **`s2cloudless`** | `predicted_clear_pixels / original_payload_bytes` |
| **U-Net FP32** | `predicted_clear_pixels / original_payload_bytes` |
| **All-Clear** | `valid_pixels / original_payload_bytes` (treats every valid pixel as useful; **not** `1 / bytes` and **not** a cloud detector) |
| **Oracle Greedy** | `ground_truth_clear_pixels / original_payload_bytes` (non-deployable greedy reference; **not** an exact `0/1 knapsack`) |

The **fractional-knapsack upper bound** is computed separately from Oracle Greedy and reported alongside simulation results in `reports/stage3/validation/downlink_simulation_results.csv` and `reports/stage3/test/test_fractional_upper_bound.csv`.

---

## 6. Statistical Protocol (Bootstraps)

All bootstrap comparisons evaluate **U-Net FP32 minus `s2cloudless`** across **1,000 resamples**:

- **Paired observation-level bootstrap (validation only):** resamples individual observations (`reports/stage3/validation/paired_bootstrap_1000_summary.csv`). Not performed on test data.
- **Validation ROI-cluster bootstrap (184 ROI clusters):** preserves within-ROI spatial correlation (`reports/stage3/validation/roi_cluster_bootstrap_1000_summary.json`). Supported U-Net advantage **only at the 75% budget**.
- **Test ROI-cluster bootstrap (280 ROI clusters):** preserves within-ROI spatial correlation (`reports/stage3/test/test_roi_cluster_bootstrap_summary.csv`). All four 95% CIs exclude zero.

Exact tables are recorded in [`docs/EXPERIMENT_TRACKER.md`](EXPERIMENT_TRACKER.md).

---

## 7. Deferred Experiment

The non-uniform mission-priority experiment `Rᵢ = (Âᵢ × Vᵢ) / Bᵢ` (simulated mission priorities `Vᵢ`) remains **deferred**.
