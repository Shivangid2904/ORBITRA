# ORBITRA — Experiment Tracker

Central log for all ORBITRA experiments. **No experiments have been performed** — every entry below is `Not started`. Update this file (and MLflow) as experiments complete; never record results that were not measured.

---

## 1. Tracker template

| Field | Description |
|---|---|
| Experiment ID | Unique ID, e.g. `EXP-001` |
| Date | Run date (YYYY-MM-DD) |
| Research objective | What question this experiment answers |
| Dataset split | train / validation / test |
| Model or strategy | Model name or prioritisation strategy |
| Configuration | Key config reference (YAML path / MLflow run ID) |
| Input bands | Bands used (e.g. B02,B03,B04,B08) |
| Precision | FP32 / INT8 / N/A |
| Parameters | Notable hyperparameters |
| Metrics | Metric names recorded |
| Results | Measured values (fill only after running) |
| Observations | Notes, anomalies, failure cases |
| Status | `Not started` / `In progress` / `Completed` / `Blocked` |

### Entry template

```markdown
| EXP-___ | YYYY-MM-DD | <objective> | <split> | <model/strategy> | <config> | <bands> | <precision> | <params> | <metrics> | <results> | <notes> | Not started |
```

---

## 2. Planned experiment categories

### Category A — Dataset feasibility (Stage 1)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-A1 | Verify CloudSEN12+ TACO access and splits | all | — | all 13 | — | sample counts, split sizes | Not started |
| EXP-A2 | Band compatibility check | all | — | per-model sets | — | presence, resolution, dtype | Completed — Task 1.6, `scripts/check_band_compatibility.py`, DATASET_DOCUMENTATION §13.4 |
| EXP-A3 | Image–mask visualisation sanity check | train | — | RGB+NIR | — | qualitative review | In progress — figures generated (Task 1.5, `data/processed/viz/`); automated checks done, human visual review pending |
| EXP-A4 | ONNX export/inference feasibility | train (tiny) | tiny U-Net | B02,B03,B04,B08 | FP32 | export success, latency | Completed — Task 1.8, `scripts/feasibility_task18.py` + `tests/test_tiny_unet.py` |
| EXP-A5 | End-to-end real-sample feasibility + Stage-1 audit | train (1 sample) | tiny U-Net | B02,B03,B04,B08 | FP32 | pipeline integrity, loss masking, ORT parity, latency | Completed — Task 1.9, `scripts/end_to_end_feasibility.py` + `tests/test_end_to_end.py` |

### Category B — Segmentation performance (Stage 2)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-B1 | U-Net + MobileNetV3 segmentation quality | test | U-Net+MobileNetV3 | B02,B03,B04,B08 | FP32 | IoU, P, R, F1, macro, per-class, confusion matrix | Not started |
| EXP-B2 | Brightness baseline segmentation quality | test | Brightness | RGB | — | same metric set | Not started |
| EXP-B3 | s2cloudless baseline quality | test | s2cloudless | official bands | — | same metric set | Not started |

### Category C — FP32 vs INT8 (Stage 2)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-C1 | INT8 quantisation accuracy degradation | test | U-Net+MobileNetV3 | B02,B03,B04,B08 | FP32 vs INT8 | IoU/F1 deltas | Not started |
| EXP-C2 | INT8 inference efficiency | — | U-Net+MobileNetV3 | B02,B03,B04,B08 | FP32 vs INT8 | size (MB), latency (ms), peak RAM (MB) | Not started |

### Category D — Downlink simulation (Stage 3)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-D1 | Observation metadata + encoded-size pipeline | — | — | — | — | byte-size distribution, record completeness | Not started |
| EXP-D2 | Simulator correctness check | — | all | — | — | budget enforcement, identical collections | Not started |

### Category E — Bandwidth sensitivity (Stage 3)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-E1 | Budget sweep 10/25/50/75% | test GT for scoring | all six | — | per model | useful px, utility, px/MB, bytes, count, % delivered, gap to Oracle | Not started |

### Category F — Strategy comparison (Stage 3)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-F1 | Six-strategy comparison | test GT for scoring | FIFO, Random, Brightness, s2cloudless, DL, Oracle | — | FP32 & INT8 separately | full metric set; Random ≥ 30 seeds | Not started |
| EXP-F2 | Random-seed robustness | test GT for scoring | Random | — | — | mean ± variance over ≥30 seeds | Not started |

### Category G — Mission-priority analysis (Stage 3)

| ID | Objective | Dataset split | Model/strategy | Bands | Precision | Metrics | Status |
|---|---|---|---|---|---|---|---|
| EXP-G1 | Non-uniform mission priorities `Rᵢ=(Âᵢ×Vᵢ)/Bᵢ` | test GT for scoring | DL + simulated Vᵢ | — | FP32 & INT8 | mission-weighted utility vs uniform baseline | Not started |

> Non-uniform mission priorities in EXP-G1 are **simulated scenarios** unless genuine mission-priority data is obtained; label results accordingly.

---

## 3) Results log

*Append completed-run summaries below as experiments finish. Link MLflow run IDs and artifact paths.*

| Experiment ID | Run date | Headline result | Artifact / MLflow run | Notes |
|---|---|---|---|---|
| EXP-A4 | 2026-12-23 | TinyUNet (29,724 params) forward/backward OK; ONNX opset-17 export + ORT CPU inference verified; PyTorch-vs-ONNX max\|diff\|=1.6e-6, mean\|diff\|=2.0e-7 on random (1,4,64,64) input | `experiments/artifacts/tiny_unet_feasibility.onnx` (138 KB, git-ignored) | Feasibility only — synthetic tensors, no training/accuracy claims. torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.23.2 installed as minimum deps. MobileNetV3 4-channel adaptation remains open (DECISION_LOG O9). |
| EXP-A5 | 2026-12-23 | Real CloudSEN12+ sample (train-cloudy, 512²) through full chain: preprocess → TinyUNet → ONNX(dynamic H/W) → ORT CPU; padding/nodata/ignore-255 loss masking verified; ORT-vs-PyTorch max\|diff\|=1.9e-5 on real input; ORT latency 64²≈5.7 ms, 256²≈53 ms mean (20 runs, CPU) | `experiments/artifacts/tiny_unet_dynamic.onnx` (138 KB, git-ignored) | Prototype measurements only — NOT final-model performance. Process peak working set ≈966 MB (whole process incl. torch+ORT). Stage-1 readiness audit: all 9 tasks have verified evidence; open items = TACO `open_dataset` incompatibility, O5/O6/O9 decisions. |
| EXP-A6 | 2026-12-24 | Task 2.2 pipeline smoke: `train.py --smoke` (synthetic 64² tensors, 1 epoch, CPU) completes save-checkpoint/resume plumbing; normalisation stats computed on 3 real train samples (mean≈0.25, std≈0.20 reflectance) to validate the accumulation path | `data/processed/smoke_ckpt/` (git-ignored), `data/processed/norm_smoke.json` (git-ignored) | Plumbing verification only — NOT a training run, no accuracy claims. Full FP32 training pending on Colab/Kaggle GPU. |

---

## 4) Conventions

- Every run must record: dataset split, bands, precision, seed(s), config reference.
- Random strategy: report mean and variance across ≥ 30 seeds.
- FP32 and INT8 results are never merged into a single number.
- Ground truth is used for scoring only, never for prediction-based selection (except Oracle, by design).
- Blocked experiments keep status `Blocked` with the reason in Observations.
