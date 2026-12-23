# ORBITRA — System Architecture

Proposed software architecture for the ORBITRA research prototype. **Status: design specification — no components are implemented yet.**

---

## 1. Architectural overview

ORBITRA separates three planes:

- **Research/ML pipeline** — offline data engineering, model training, quantisation, simulation and evaluation. Runs as Python modules and notebooks; produces artifacts consumed by the API.
- **Backend API** — FastAPI service exposing observations, models, benchmarks, simulation and experiment results.
- **Frontend** — React + TypeScript + Vite single-page application ("ORBITRA Mission Console") with Plotly.js visualisations.

```mermaid
flowchart TB
    subgraph Data["Data Layer"]
        DS["CloudSEN12+ (TACO)<br/>10,847 samples · 13 bands · 10 m grid"]
        PRE["Preprocessing<br/>band extraction · normalisation · patches"]
        ENC["Encoder<br/>consistent image encoding"]
        DS --> PRE --> ENC
    end

    subgraph ML["Research / ML Pipeline (offline)"]
        TR["Training<br/>U-Net + MobileNetV3 (FP32)"]
        EXP["ONNX export + INT8<br/>quantisation (ONNX Runtime)"]
        B1["Brightness baseline"]
        B2["s2cloudless baseline"]
        SEG["Segmentation inference<br/>FP32 / INT8"]
        TR --> EXP --> SEG
        PRE --> TR
        PRE --> B1
        PRE --> B2
    end

    subgraph Sim["Downlink Simulation"]
        META["Observation metadata<br/>id · timestamp · path · bytes · fractions · priority · GT"]
        ENG["Prioritisation engine<br/>FIFO · Random · Brightness · s2cloudless ·<br/>Deep Learning · Oracle"]
        META --> ENG
    end

    subgraph Eval["Evaluation & Tracking"]
        MET["Metrics<br/>IoU · F1 · latency · RAM ·<br/>useful px · utility · gap to Oracle"]
        MLF["MLflow experiment logs"]
        SEG --> MET
        ENG --> MET
        MET --> MLF
    end

    subgraph Serve["Serving Layer"]
        API["FastAPI backend<br/>REST endpoints"]
        DB[("Result store<br/>experiments/ artifacts")]
        MET --> DB --> API
    end

    subgraph UI["ORBITRA Mission Console"]
        FE["React + TS + Vite frontend<br/>6 pages · Plotly charts"]
        API --> FE
    end

    SEG -->|predicted fractions| META
    ENC -->|encoded images + real sizes| META
    DS -.->|ground-truth labels| MET
```

---

## 2. Component responsibilities

### 2.1 Data layer

| Component | Responsibility |
|---|---|
| `src/data/` | Load CloudSEN12+ via TACO catalog (`cloudsen12_dataset.py`, hf range-reads or local snapshot), `prepare_*` band extraction/normalisation, padding + ignore-index masking, approved geometric augmentation (`augment.py`), preserve official splits |
| Encoded-image generation | Produce the canonical observation payload with **consistent encoding settings**; record actual byte sizes |

### 2.2 Research / ML pipeline

| Component | Responsibility |
|---|---|
| `src/models/` | U-Net + MobileNetV3 definition (**implemented**: `unet_mobilenetv3.py`, 4-ch stem per decision 25, untrained); ONNX export |
| `src/training/` | FP32 training loop (`train.py` + `configs/train.yaml`), CE+soft-Dice loss with ignore-index 255, discriminative encoder/decoder LRs, early stopping on val mIoU, best/last checkpoints, resume, MLflow logging (`orbitra-seg-fp32`) |
| `src/baselines/` | Brightness-threshold and s2cloudless predictors producing class fractions |
| `src/optimization/` | ONNX INT8 quantisation; size/latency/RAM benchmarking |
| Inference adapters | Uniform interface so FP32, INT8, brightness and s2cloudless outputs feed the same observation schema |

### 2.3 Downlink simulation (`src/triage/`)

- **Observation metadata generation** — assembles the observation record (ID, timestamp, encoded path, real byte size, predicted fractions, mission priority, reserved ground truth).
- **Prioritisation engine** — implements the six strategies with the shared scoring formula `predicted useful pixels / actual encoded bytes`; Oracle via 0/1 knapsack on ground truth.
- All strategies consume identical observation collections; only the scoring source (predicted vs. ground truth vs. scheduling order) differs.

### 2.4 Evaluation (`src/evaluation/`)

- Segmentation metrics (IoU, P/R/F1, macro, confusion matrix, class-wise).
- Efficiency metrics (model size, CPU latency, peak RAM, quantisation degradation).
- Triage metrics (useful pixels, mission-weighted utility, pixels/MB, transmitted bytes, count selected, % delivered, gap to Oracle) at budgets 10/25/50/75% and ≥ 30 seeds.

### 2.5 Backend (`src/api/`)

FastAPI + Pydantic service exposing pipeline outputs to the frontend. Stateless where possible; heavy artifacts (images, ONNX models) referenced by path/ID rather than inlined.

### 2.6 Frontend (`frontend/`)

React + TypeScript + Vite SPA implementing the six Mission Console pages with Plotly.js charts and CSS-based responsive layout. Consumes the FastAPI API only — no direct dataset or model access.

---

## 3. Data flow

1. CloudSEN12+ samples → preprocessing → model-specific band tensors.
2. Trained FP32 model → ONNX → INT8 quantised model.
3. Inference (FP32 / INT8 / brightness / s2cloudless) → predicted class fractions per patch.
4. Patch fractions + encoded image metadata → observation records.
5. Prioritisation engine selects subsets under byte budgets.
6. Ground-truth labels score selections → metrics → MLflow + `experiments/` artifacts.
7. API serves observations, models, benchmarks and experiment results → frontend renders dashboards.

---

## 4. Planned API endpoints

> **Planned — not implemented.** Schemas are open decisions (see `DECISION_LOG.md`).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health check |
| GET | `/observations` | List observation records (filters: budget, strategy) |
| GET | `/observations/{id}` | Single observation with metadata and label references |
| POST | `/segment` | Run segmentation on a submitted patch/image; returns class fractions |
| GET | `/models` | Available models (FP32, INT8, baselines) with metadata |
| GET | `/benchmarks` | Model efficiency benchmark results |
| POST | `/simulate` | Run downlink simulation for a strategy + budget; returns selection and metrics |
| GET | `/experiments` | List logged experiments |
| GET | `/experiments/{id}` | Experiment detail and metrics |

---

## 5. Separation of concerns

| Layer | Owns | Must not |
|---|---|---|
| ML pipeline | Data, training, quantisation, prediction | Serve HTTP or render UI |
| Simulation/evaluation | Selection logic, metrics, experiment records | Depend on frontend frameworks |
| FastAPI backend | API contracts, artifact serving, validation (Pydantic) | Contain model-training logic |
| React frontend | Presentation, interaction, Plotly charts | Access data/models directly or reimplement scoring |

The scoring formula and observation schema are defined once in the pipeline and consumed identically by simulator, API and UI — preventing divergent implementations of the ranking rule.

---

## 6. Repository layout (planned)

See the README repository-structure section and `PROJECT_MASTER_PLAN.md` §20. Datasets, checkpoints and large artifacts are git-ignored; MLflow runs live under `experiments/`.
