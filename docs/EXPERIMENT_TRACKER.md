# ORBITRA — Experiment Tracker

Central log of ORBITRA experiments, audits, and verified results linked directly to `reports/` and `artifacts/`.

---

## 1. Stage 1 — Dataset & Feasibility

| ID | Objective | Split | Status | Evidence |
|---|---|---|---|---|
| EXP-A1 | Verify CloudSEN12+ TACO access and official splits | All (10,847) | **Completed** | `9,175` train / `612` val / `1,060` test (`docs/DATASET_DOCUMENTATION.md`, `tests/test_task22.py`) |
| EXP-A2 | Band compatibility check across methods | All | **Completed** | `scripts/check_band_compatibility.py` |
| EXP-A3 | Image–mask visualisation sanity check | Train/Val/Test | **Generated** | `data/processed/viz/*.png` (7 figures) |
| EXP-A4 | TinyUNet ONNX export / ORT feasibility | Synthetic | **Completed** | `scripts/feasibility_task18.py` (`experiments/artifacts/tiny_unet_feasibility.onnx`, git-ignored) |
| EXP-A5 | End-to-end real-sample feasibility | Train (1 sample) | **Completed** | `scripts/end_to_end_feasibility.py` (ORT parity max\|diff\| `1.9e-5`) |
| EXP-A6 | Task 2.2 training pipeline smoke + normalisation | Train (1,000) | **Completed** | `configs/normalization.json` (`259,081,000` valid px/ch); `66 passed` unit/integration tests |
| AUDIT-RAD1 | Radiometric offset (`ml:radio_add_offset`) audit | All (10,847) | **Completed** | `reports/dataset/radiometric_offset_audit.{csv,json}` (val); 35 `-1000` metadata obs total (29 train / 3 val / 3 test); retain `DN × 0.0001` |

---

## 2. Stage 2 — Model Development & INT8 Investigation

| ID | Objective | Split | Precision | Status | Key Result & Source |
|---|---|---|---|---|---|
| EXP-B0 | FP32 training (max 25 epochs, patience 5) | Train / Val (crop) | FP32 | **Completed** | Stopped **Epoch 20**; best checkpoint **Epoch 15**; best val mIoU **`0.7156399936824754`** (`artifacts/checkpoints/`) |
| EXP-B1 | Crop-based 4-class segmentation test | Test (1,060 crops) | FP32 | **Completed** | mIoU **69.02%**, Pixel Acc **88.35%**, Clear **87.23%**, Thick **84.23%**, Thin **46.38%**, Shadow **58.24%** (`reports/stage2/final_test_evaluation.json`) |
| EXP-B2 | Brightness threshold calibration (`B02,B03,B04`) | Train (200, seed 42) | N/A | **Completed** | Clear if mean `<= 0.27239999175071716`; cal F1 `0.7651` (`reports/stage3/validation/brightness_threshold.json`, `reports/stage2/training_brightness_summary.json`) |
| EXP-B3 | `s2cloudless` full-res validation inference | Validation (612) | N/A | **Completed** | v1.7.3, thr `0.4`, `all_bands=False`, `average_over=1`, `dilation_size=1`; binary Clear P **84.93%**, R **93.54%**, F1 **89.03%** (`reports/stage3/validation/s2cloudless_validation_summary.json`) |
| EXP-C1 | FP32 ONNX export & CPU inference timing | Validation (1,767 tiles) | FP32 | **Completed** | Official selected model: opset 17, dynamic batch, `512 × 512`, **22.98 MB**, SHA-256 `ffc57398...`, **`133.21 ms/tile`** inference only; **peak RAM not measured** (`artifacts/onnx/orbitra_fp32_metadata.json`, `reports/stage3/validation/unet_brightness_pixel_metrics.json`) |
| EXP-C2 | Static INT8 quantisation (full validation) | Validation (612, crop) | INT8 vs FP32 | **Completed — rejected** | FP32 **71.56%** vs MinMax **33.51%** (`int8_validation_comparison.json`) vs MinMax v2 **18.55%** (`int8_v2_validation_comparison.json`) |
| EXP-C2d | INT8 diagnostic subset (NOT full validation) | Validation (50 fixed) | INT8 vs FP32 | **Completed — rejected** | FP32 **74.13%** vs INT8 diag **37.14%** (`int8_diagnostic_step4_same50.json`) vs P99.9 no-SE **64.94%** (`int8_p99_9_noSE_fixed50.json`; note: rounded `65.00%` cited previously differs slightly from exact JSON `0.64940989`) |

---

## 3. Stage 3 — Validation Full-Resolution Results

Totals: **612** observations (`535 × 512²`, `77 × 2048²`, **1,767** tiles), **184** ROIs, `427,080,613` valid px, `262,133,336` GT Clear px, `2,520,116,887` payload bytes.

### 3.1 Binary Clear Pixel Metrics (`reports/stage3/validation/`)

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| U-Net FP32 | 92.98% | 96.13% | 94.53% |
| `s2cloudless` | 84.93% | 93.54% | 89.03% |
| Brightness | 71.60% | 81.48% | 76.22% |

### 3.2 Validation Downlink Simulation (`downlink_simulation_results.csv`, `downlink_random_seed_results.csv`)

Percentage of all ground-truth Clear pixels delivered:

| Strategy | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| Fractional Upper Bound (separate bound) | 18.9036% | 42.8673% | 77.3771% | 96.4508% |
| Oracle Greedy | 18.8778% | 42.8246% | 77.3704% | 96.4313% |
| U-Net FP32 | 18.5394% | 41.2590% | 75.1444% | 95.9813% |
| `s2cloudless` | 17.9712% | 40.9643% | 73.5801% | 93.8229% |
| Brightness | 14.8827% | 34.2367% | 64.8436% | 83.5004% |
| Random (30-seed mean ± std) | 10.1112% ± 1.3498% | 24.7160% ± 2.0327% | 50.2482% ± 1.9070% | 74.9843% ± 2.0079% |
| All-Clear (`valid_px / bytes`) | 10.4095% | 23.6924% | 48.4826% | 74.1251% |
| FIFO | 4.8658% | 22.4097% | 48.3226% | 73.5936% |

### 3.3 Validation Bootstraps (U-Net FP32 vs. `s2cloudless`, 1,000 resamples)

**Paired observation-level bootstrap (validation only)** — `reports/stage3/validation/paired_bootstrap_1000_summary.csv`:

| Budget | Mean diff (pp) | 95% CI (pp) | P(U-Net better) |
|---|---:|---:|---:|
| 10% | +0.5199 | −0.1599 to +1.2795 | 0.911 |
| 25% | +0.8232 | −1.7052 to +2.5411 | 0.809 |
| 50% | +1.8107 | −1.0281 to +4.3836 | 0.916 |
| 75% | +2.1766 | +0.3537 to +4.5357 | 0.995 |

**Validation ROI-cluster bootstrap (184 ROI clusters)** — `reports/stage3/validation/roi_cluster_bootstrap_1000_summary.json`:

| Budget | Mean diff (pp) | 95% CI (pp) | P(U-Net better) |
|---|---:|---:|---:|
| 10% | +0.5170 | −0.1916 to +1.2689 | 0.912 |
| 25% | +0.7600 | −1.9431 to +2.4100 | 0.788 |
| 50% | +1.7565 | −1.2936 to +4.3878 | 0.885 |
| 75% | +2.2624 | +0.3222 to +4.8018 | 0.997 |

Only the **75% budget** 95% CI excludes zero on validation.

---

## 4. Stage 3 — Held-Out Test Full-Resolution Results

Totals (`reports/stage3/test/test_full_resolution_audit_summary.json`): **1,060** observations (`975 × 512²`, `85 × 2048²`, **2,335** tiles), **280** unique ROIs, `583,545,975` valid px, `353,240,288` GT Clear px, `3,452,391,979` payload bytes.

*(Test pixel-level Precision, Recall, and F1 were **not computed**; test inference stored per-observation predicted Clear counts only.)*

### 4.1 Test Downlink Simulation (`test_downlink_simulation_results.csv`, `test_downlink_random_summary.csv`, `test_fractional_upper_bound.csv`)

Percentage of all ground-truth Clear pixels delivered:

| Strategy | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| Fractional Upper Bound (separate bound) | 18.6712% | 43.0524% | 78.0674% | 96.6337% |
| Oracle Greedy | 18.6676% | 43.0459% | 78.0369% | 96.6267% |
| U-Net FP32 | **18.2302%** | **42.3570%** | **76.1892%** | **94.8528%** |
| `s2cloudless` | 16.6633% | 40.0560% | 72.6097% | 92.0358% |
| Brightness | 13.0082% | 33.9146% | 65.0721% | 82.3305% |
| Random (30-seed mean ± std) | 9.9888% ± 1.2937% | 25.0230% ± 1.6724% | 49.9557% ± 2.3239% | 74.8679% ± 1.6609% |
| All-Clear (`valid_px / bytes`) | 9.7185% | 22.4439% | 49.9034% | 75.0035% |
| FIFO | 9.0358% | 23.8084% | 47.6593% | 70.7776% |

### 4.2 Test ROI-Cluster Bootstrap (`test_roi_cluster_bootstrap_summary.csv`)

Paired comparison **U-Net FP32 vs. `s2cloudless`** (**280 ROI clusters**, **1,000 resamples**; no observation-level bootstrap performed on test):

| Budget | Mean diff (pp) | 95% CI (pp) | P(U-Net better) |
|---|---:|---:|---:|
| 10% | +1.2923 | +0.4048 to +2.8116 | 0.998 |
| 25% | +2.1948 | +0.8491 to +3.8602 | 1.000 |
| 50% | +3.2061 | +1.6274 to +5.0858 | 1.000 |
| 75% | +2.8363 | +1.1845 to +4.9068 | 1.000 |

All four 95% confidence intervals exclude zero on the held-out test split.

---

## 5. Deferred Work

| ID | Objective | Status |
|---|---|---|
| EXP-G1 | Non-uniform mission-priority experiment (`Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`, simulated `Vᵢ`) | **Deferred / not executed** |
