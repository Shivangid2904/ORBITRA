# ORBITRA — Project Master Plan

**ORBITRA: Satellite Image Triage under Limited Downlink**
*Resource-Aware Satellite Image Triage and Mission Prioritisation System*

> **Status of this document:** authoritative project specification. Everything described as *planned* has not been implemented. The repository currently contains documentation only.

---

## 1. Project overview

ORBITRA is a software-only research prototype that investigates whether lightweight AI-based satellite image segmentation can improve the prioritisation and delivery of useful Earth-observation information under limited downlink bandwidth.

The system analyses satellite imagery, identifies clear and cloudy regions, optimises segmentation models for efficient CPU inference, and simulates the selection of observations under constrained transmission budgets.

**Central research question:**

> Can lightweight AI-based satellite image segmentation improve useful information delivery under limited downlink bandwidth while maintaining acceptable segmentation quality and computational efficiency?

ORBITRA is **not** a satellite operating system, a spacecraft communication system, a real-time satellite control system, an autonomous spacecraft, or a physical hardware implementation. All experiments are offline software simulations.

---

## 2. Problem statement

Earth-observation satellites acquire far more imagery than their downlink can transmit during a single ground-station contact. A large fraction of optical acquisitions is also contaminated by cloud cover of limited value to downstream users. The problem ORBITRA addresses is therefore a **triage problem**: given a queue of candidate observations — each with a real encoded size and a predicted composition — which subset maximises useful (clear-sky) information delivered per byte transmitted?

## 3. Motivation

- Downlink bandwidth is among the most constrained resources in EO missions.
- Cloud-contaminated imagery consumes scarce transmission budget.
- Prior work (e.g., ESA Φ-sat-1) demonstrated onboard AI cloud detection; ORBITRA extends the idea from binary onboard filtering to resource-aware prioritisation under explicit bandwidth budgets.
- A rigorous, reproducible offline benchmark is needed before any such capability could be considered for deployment.

## 4. Research question

See §1. Operationally, the question decomposes into three sub-questions:

1. Can a lightweight segmentation model (U-Net + MobileNetV3, INT8-quantised) achieve acceptable cloud/shadow segmentation quality on CPU within provisional resource targets?
2. Do predicted useful-pixel fractions enable better observation selection than scheduling baselines (FIFO, Random) or simple heuristics?
3. How close can a deployable prediction-based strategy get to an Oracle upper bound that uses ground truth?

## 5. Project objectives

- Build and evaluate a four-class cloud segmentation pipeline on CloudSEN12+.
- Quantise the model to INT8 via ONNX Runtime and benchmark size, latency, RAM and accuracy against FP32.
- Implement a bandwidth-constrained downlink simulator using real encoded file sizes.
- Compare six prioritisation strategies under identical experimental conditions.
- Conduct a separate mission-priority experiment with non-uniform priorities.
- Produce reproducible research results and a demonstration dashboard.

## 6. Scope and exclusions

**In scope:** offline simulation, dataset engineering, model training/quantisation, baseline comparison, downlink simulation, evaluation, documentation, and a research dashboard.

**Out of scope (explicit exclusions):**

- No physical satellite, ground station, Jetson, Raspberry Pi or other edge hardware.
- No real RF/link-budget or contact-scheduling model.
- No onboard flight software or spacecraft integration.
- No claims of deployment readiness.

Any change to scope must be recorded in [`DECISION_LOG.md`](DECISION_LOG.md).

## 7. Research contribution

Planned contributions:

- A reproducible benchmark for resource-aware satellite image triage under constrained downlink.
- A fair-comparison protocol ensuring predictive strategies share an identical scoring formula.
- An explicit Oracle upper bound (ground-truth 0/1 knapsack) quantifying the headroom available to prediction-based strategies.
- An honest FP32-vs-INT8 efficiency/accuracy trade-off study for CPU inference.

## 8. Dataset overview

- **Dataset:** CloudSEN12+ expert-labelled subset (L1C), distributed in TACO format via Hugging Face: <https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>
- **Size:** 10,847 samples.
- **Bands:** all 13 Sentinel-2 L1C bands stored on a common 10 m grid (natively coarser bands resampled with nearest-neighbour; stored resolution ≠ native resolution).
- **Labels:** four classes — `0` Clear, `1` Thick Cloud, `2` Thin Cloud, `3` Cloud Shadow.
- **Splits:** official train/validation/test separation preserved.
- **Licence:** CC0-1.0 for the TACO repackaging, subject to the dataset card.

Full details: [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md).

## 9. Machine-learning approach

- **Architecture:** U-Net with MobileNetV3 encoder, four output classes.
- **Training:** FP32 baseline trained on GPU (Colab/Kaggle); inference evaluated on CPU.
- **Optimisation:** ONNX export → INT8 quantisation via ONNX Runtime.
- **Inputs:** U-Net uses B02, B03, B04, B08 (RGB + NIR); s2cloudless uses its official required bands; brightness baseline uses RGB.

## 10. Baselines

1. **Brightness threshold** — RGB brightness heuristic producing a predicted clear-pixel fraction.
2. **s2cloudless** — Sentinel Hub's established pixel-based cloud detector.
3. **U-Net + MobileNetV3** — the proposed deep-learning predictor (FP32 and INT8 variants evaluated separately).

## 11. Model optimisation

ONNX Runtime INT8 quantisation, compared against FP32 on model size, CPU latency, peak RAM, IoU, F1 and quantisation-related accuracy degradation. Provisional targets (256×256, batch 1, not yet measured): ≤ 25 MB model, ≤ 512 MB peak RAM, ≤ 1 s/patch CPU latency.

## 12. Downlink simulation

A simulated observation queue where each observation carries an image ID, acquisition timestamp, encoded image path, **actual encoded byte size**, predicted class fractions, mission priority and reserved ground-truth labels. All strategies share identical observation collections, encoding settings and cost denominators.

## 13. Prioritisation strategies

Six primary strategies: **FIFO, Random, Brightness, s2cloudless, Deep Learning, Oracle**.

Predictive strategies share one ranking principle: `Score = predicted useful pixels / actual encoded bytes`. Oracle uses ground truth with 0/1 knapsack — an idealised, non-deployable upper bound. A separate experiment evaluates non-uniform mission priorities via `Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`.

## 14. Frontend and backend

- **Backend:** Python + FastAPI (+ Pydantic) serving the ML pipeline and simulation results.
- **Frontend:** React + TypeScript + Vite single-page application with Plotly.js visualisations ("ORBITRA Mission Console"). **Streamlit is explicitly rejected.**

## 15. Expected outputs

- Trained FP32 model and INT8 ONNX artefact.
- Segmentation benchmark report (IoU, F1, per-class metrics, confusion matrix).
- Efficiency benchmark (size, latency, RAM, quantisation degradation).
- Downlink simulation results across budgets 10/25/50/75% and ≥ 30 random seeds.
- Strategy comparison and mission-priority analysis.
- ORBITRA Mission Console (backend + frontend), containerised with Docker.

## 16. Evaluation criteria

- Segmentation: IoU, precision, recall, F1, macro-averages, per-class and confusion-matrix analysis.
- Efficiency: model size, CPU latency, peak RAM vs. provisional targets.
- Triage: total useful pixels delivered, mission-weighted utility, useful pixels/MB, transmitted bytes, observations selected, % useful pixels delivered, gap to Oracle.

## 17. Hardware and software requirements

- **Development:** laptop, CPU inference benchmarking.
- **Training:** Google Colab or Kaggle GPU.
- **Stack:** Python, PyTorch, ONNX/ONNX Runtime, NumPy, Rasterio, OpenCV, Pandas, Albumentations, MLflow, FastAPI, Pydantic, React + TypeScript + Vite, Plotly.js, Pytest, Docker.

## 18. Limitations

Offline simulation only; dataset/annotation limits; segmentation uncertainty; simplified downlink assumptions; hardware-dependent inference figures; clear-sky usefulness is mission-dependent; Oracle requires ground truth. Full list in the [README](../README.md#limitations--honest-caveats).

## 19. Four-stage development roadmap

| Stage | Weeks | Focus |
|---|---|---|
| 1 | 1–2 | Dataset & feasibility |
| 2 | 3–5 | Model development & optimisation |
| 3 | 6–8 | Satellite downlink intelligence |
| 4 | 9–10 | Product development & demonstration |

Details: [`DEVELOPMENT_ROADMAP.md`](DEVELOPMENT_ROADMAP.md).

## 20. Final project deliverables

- Source code for the full pipeline (`src/`), tests, and Dockerfile.
- Trained model artefacts and ONNX exports (distributed via release artifacts, not Git history).
- Experiment logs (MLflow) and result reports under `experiments/` and `reports/`.
- ORBITRA Mission Console (FastAPI backend + React frontend).
- Final documentation set under `docs/`.

---

*Companion documents: [Research Methodology](RESEARCH_METHODOLOGY.md) · [System Architecture](SYSTEM_ARCHITECTURE.md) · [Development Roadmap](DEVELOPMENT_ROADMAP.md) · [Experiment Tracker](EXPERIMENT_TRACKER.md) · [Decision Log](DECISION_LOG.md)*
