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
| EXP-A2 | Band compatibility check | all | — | per-model sets | — | presence, resolution, dtype | Not started |
| EXP-A3 | Image–mask visualisation sanity check | train | — | RGB+NIR | — | qualitative review | Not started |
| EXP-A4 | ONNX export/inference feasibility | train (tiny) | tiny U-Net | B02,B03,B04,B08 | FP32 | export success, latency | Not started |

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
| — | — | — | — | No experiments run yet |

---

## 4) Conventions

- Every run must record: dataset split, bands, precision, seed(s), config reference.
- Random strategy: report mean and variance across ≥ 30 seeds.
- FP32 and INT8 results are never merged into a single number.
- Ground truth is used for scoring only, never for prediction-based selection (except Oracle, by design).
- Blocked experiments keep status `Blocked` with the reason in Observations.
