# ORBITRA — Development Roadmap

Official **four-stage, ten-week** roadmap. All tasks are **planned** — none are completed. The repository currently contains documentation only.

---

## Stage 1 — Dataset & Feasibility (Weeks 1–2)

**Objective:** prove the data pipeline and model tooling work end-to-end on real CloudSEN12+ samples before committing to full training.

| # | Task |
|---|---|
| 1.1 | Repository setup and Python environment |
| 1.2 | Dataset documentation and verification against the dataset card |
| 1.3 | TACO reader setup (`taco` / `tacoreader`) |
| 1.4 | Dataset inspection (bands, splits, label distribution) |
| 1.5 | Image–mask visualisation sanity checks |
| 1.6 | Band compatibility check for U-Net (B02/B03/B04/B08), brightness (RGB) and s2cloudless inputs |
| 1.7 | Preprocessing pipeline prototype (normalisation, patching) |
| 1.8 | Tiny U-Net feasibility test (forward/backward pass) |
| 1.9 | ONNX export and ONNX Runtime inference feasibility test |

**Expected output:** verified dataset access, working preprocessing, a trivial training step, and a successful ONNX round-trip.

**Completion criteria:** all nine tasks done; band/resolution compatibility documented; any incompatibility reported (not silently worked around); feasibility results logged in `EXPERIMENT_TRACKER.md`.

**Dependencies:** none (first stage).

---

## Stage 2 — Model Development & Optimisation (Weeks 3–5)

**Objective:** train and evaluate the segmentation model and all baselines; produce FP32 and INT8 variants with benchmarked efficiency.

| # | Task |
|---|---|
| 2.1 | U-Net + MobileNetV3 implementation |
| 2.2 | FP32 training with augmentation and MLflow logging |
| 2.3 | Segmentation evaluation (IoU, F1, per-class, confusion matrix) |
| 2.4 | Brightness baseline implementation |
| 2.5 | s2cloudless baseline integration |
| 2.6 | ONNX export of trained model |
| 2.7 | INT8 quantisation via ONNX Runtime |
| 2.8 | FP32 vs INT8 benchmark comparison (size, latency, RAM, accuracy degradation) |

**Expected output:** trained FP32 checkpoint, INT8 ONNX model, segmentation metrics, baseline comparisons, efficiency benchmark report.

**Completion criteria:** metrics computed on the official test split; FP32/INT8 deltas quantified; provisional targets (≤25 MB, ≤512 MB RAM, ≤1 s/patch) explicitly evaluated and reported as met or missed.

**Dependencies:** Stage 1 (data pipeline, ONNX feasibility).

---

## Stage 3 — Satellite Downlink Intelligence (Weeks 6–8)

**Objective:** build the observation pipeline and prioritisation engine, then run the full bandwidth-constrained evaluation.

| # | Task |
|---|---|
| 3.1 | Observation metadata generation (id, timestamp, path, real byte size, predicted fractions, priority, reserved GT) |
| 3.2 | Encoded image size calculation with consistent encoding settings |
| 3.3 | Downlink simulator core |
| 3.4 | FIFO policy |
| 3.5 | Random policy (≥ 30 seeds) |
| 3.6 | Brightness policy |
| 3.7 | s2cloudless policy |
| 3.8 | Deep Learning policy (FP32 and INT8 evaluated separately) |
| 3.9 | Oracle (ground-truth 0/1 knapsack) |
| 3.10 | Bandwidth experiments at 10/25/50/75% |
| 3.11 | Random-seed evaluation |
| 3.12 | Mission-priority experiment (`Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`, simulated priorities) |
| 3.13 | Research results compilation and failure-case documentation |

**Expected output:** working simulator, all six strategies, experiment results across budgets and seeds, mission-priority analysis.

**Completion criteria:** identical observation collections across strategies; fair-ranking formula verified; ≥30 seeds for Random; FP32/INT8 reported separately; gap-to-Oracle computed; limitations documented.

**Dependencies:** Stage 2 (trained FP32/INT8 models and baseline predictors producing class fractions).

---

## Stage 4 — Product Development & Demonstration (Weeks 9–10)

**Objective:** expose the pipeline through the Mission Console and finalise the deliverable.

| # | Task |
|---|---|
| 4.1 | Backend integration and FastAPI development (planned endpoints per `SYSTEM_ARCHITECTURE.md`) |
| 4.2 | React + TypeScript + Vite frontend scaffold |
| 4.3 | Mission Overview page |
| 4.4 | Image Explorer page |
| 4.5 | Model Benchmark page |
| 4.6 | Downlink Simulator page |
| 4.7 | Strategy Comparison page |
| 4.8 | Research Results page |
| 4.9 | Testing (Pytest suite) |
| 4.10 | Docker packaging |
| 4.11 | Final documentation |
| 4.12 | Demonstration and presentation |

**Expected output:** running FastAPI backend, six-page React frontend, containerised deployment, test suite, final docs and demo.

**Completion criteria:** all six pages functional against real experiment artifacts; tests pass; Docker image builds; documentation consistent with implementation.

**Dependencies:** Stages 2–3 (models, baselines, simulation results to visualise).

---

## Stage summary

```mermaid
flowchart LR
    S1["Stage 1 · Weeks 1–2<br/>Dataset & Feasibility"] --> S2["Stage 2 · Weeks 3–5<br/>Model Dev & Optimisation"]
    S2 --> S3["Stage 3 · Weeks 6–8<br/>Downlink Intelligence"]
    S3 --> S4["Stage 4 · Weeks 9–10<br/>Product & Demo"]
```

**Current status:** **Stage 1 complete — all nine tasks done with verified evidence** (environment; dataset documentation; TACO reader; dataset inspection; image–mask visualisation with human review; band compatibility; preprocessing prototype with padding/nodata masking; tiny-U-Net + ONNX/ORT round-trip on synthetic AND real samples — see `docs/DATASET_DOCUMENTATION.md` §13.2–13.5, `docs/EXPERIMENT_TRACKER.md` EXP-A1–A5). Carry-forward open items: `taco-eo` 0.17.0 `open_dataset` incompatibility (workaround in place), MobileNetV3 4-channel adaptation (O9), normalisation/augmentation/brightness-threshold decisions (O5/O6) — all deferred to Stage 2 by design. Next stage: Stage 2 model development & optimisation.
