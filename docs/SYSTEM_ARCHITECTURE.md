# ORBITRA — System Architecture

Architecture of the ORBITRA offline research system, distinguishing:
1. **Reusable modules implemented in `src/` and `scripts/`.**
2. **Core Stage 2–3 research modules extracted into `src/`** (tiling, manifest loading, shared FP32 ONNX inference, Brightness and optional `s2cloudless` baselines, ranking, downlink simulator, bootstraps, and FP32 ONNX export). Historical one-off experiments (INT8 investigations, radiometric offset audit, Kaggle session tooling) remain in [`notebooks/ORBITRA_Research_Experiments.ipynb`](../notebooks/ORBITRA_Research_Experiments.ipynb).
3. **Planned Stage 4 serving and UI components** (not started).

---

## 1. Architectural Overview

```mermaid
flowchart TB
    subgraph Repo["Repository Core Modules (src/, scripts/, configs/)"]
        DS["CloudSEN12+ L1C (TACO)<br/>10,847 scenes · 13 bands · 10 m grid"]
        PRE["preprocessing.py · cloudsen12_dataset.py<br/>augment.py · normalization.json"]
        TR["train.py · unet_mobilenetv3.py · metrics.py<br/>FP32 training, atomic checkpoints, resume"]
        DS --> PRE --> TR
    end

    subgraph NB["Research Notebook Pipeline (notebooks/ORBITRA_Research_Experiments.ipynb)"]
        ONNX["FP32 ONNX Export (opset 17, 22.98 MB)<br/>INT8 investigated & rejected"]
        B1["Brightness Baseline (B02, B03, B04)"]
        B2["s2cloudless v1.7.3 (10 bands)"]
        TILE["Full-Res Tiling (512×512, pre-tile mask)"]
        SIM["Downlink Simulator (10/25/50/75%)<br/>FIFO · Random(30) · Brightness · s2cloudless ·<br/>U-Net FP32 · All-Clear · Oracle Greedy"]
        STAT["Bootstraps & Reports (reports/)"]
        TR --> ONNX --> TILE
        PRE --> B1 --> TILE
        PRE --> B2 --> TILE
        TILE --> SIM --> STAT
    end

    subgraph S4["Stage 4 Application Layer (Planned — Not Started)"]
        API["FastAPI Backend (src/api/)"]
        FE["React + TypeScript + Vite<br/>Mission Console (frontend/)"]
        API --> FE
    end

    STAT -.->|verified CSV/JSON/PNG reports| API
```

---

## 2. Component Status Matrix

| Component | Actual Location | Status | Notes |
|---|---|---|---|
| CloudSEN12+ TACO ingestion | `src/data/taco_dataset.py`, `src/data/cloudsen12_dataset.py` | **Implemented in `src/`** | Direct `.tacocat` parquet join; `source="hf"` & `source="local"`; official splits (`9,175 / 612 / 1,060`). |
| Preprocessing & validity masking | `src/data/preprocessing.py` | **Implemented in `src/`** | `DN × 0.0001` (no extra radiometric offset correction); padding/nodata → ignore `255`. |
| Normalisation statistics | `scripts/compute_normalization.py`, `configs/normalization.json` | **Implemented in repo** | Deterministic 1,000-sample train-split valid-pixel stats (`B02, B03, B04, B08`). |
| Geometric augmentation | `src/data/augment.py` | **Implemented in `src/`** | NumPy flips and `k·90°` rotations (joint image/mask). |
| U-Net + MobileNetV3-Large | `src/models/unet_mobilenetv3.py` | **Implemented in `src/`** | 4-channel stem (RGB pretrained, `B08` zero-init); `6,023,108` params. |
| Feasibility model | `src/models/tiny_unet.py` | **Implemented in `src/`** | Stage 1 tooling/ONNX feasibility only. |
| FP32 training & checkpointing | `src/training/train.py`, `configs/train.yaml` | **Implemented in `src/`** | CE + soft-Dice (`ignore=255`), discriminative LRs, cosine schedule, atomic checkpoints, full resume, optional MLflow logging. |
| Segmentation metrics | `src/evaluation/metrics.py` | **Implemented in `src/`** | Ignore-aware IoU, Precision, Recall, confusion matrix, soft-Dice loss. |
| Brightness baseline | `src/baselines/brightness.py` | **Extracted & tested** | Frozen threshold `0.27239999175071716`; preserves historical `<=` (val) vs `<` (test) via explicit `inclusive` flag. |
| `s2cloudless` baseline | `src/baselines/s2cloudless_runner.py` | **Extracted & tested (optional dep)** | v1.7.3, thr `0.4`, `all_bands=False`, `average_over=1`, `dilation_size=1`, 10 official bands, no shadow class. |
| ONNX export & parity | `src/optimization/onnx_export.py` | **Extracted & tested** | FP32 opset 17, dynamic batch, `512 × 512`, SHA-256 & parity check (static INT8 study remains notebook-only, rejected). |
| Full-res tiling, inference, manifest | `src/data/tiling.py`, `src/models/inference.py`, `src/data/manifest.py` | **Extracted & tested** | Non-overlapping `512 × 512` tiles, pre-tile mask, CPU/ORT scene inference, schema-validated val/test loaders. |
| Ranking & downlink simulator | `src/triage/ranking.py`, `src/triage/simulator.py` | **Extracted & tested** | Exact integer equality against both validation & held-out test CSVs (incl. 30-seed Random & fractional UB). |
| Statistical bootstraps | `src/evaluation/bootstrap.py` | **Extracted & tested** | Paired observation-level (val only) & ROI-cluster (val 184 / test 280 ROIs) bootstraps. |
| Research reports & chart | `reports/` (`dataset/`, `stage2/`, `stage3/`, `figures/`) | **Organised & verified** | See [`reports/REPORTS_INVENTORY.md`](../reports/REPORTS_INVENTORY.md). |
| FastAPI backend | `src/api/` (`.gitkeep` only) | **Planned (Stage 4)** | Not started. |
| Mission Console frontend | `frontend/` (absent) | **Planned (Stage 4)** | React + TypeScript + Vite + Plotly.js; Streamlit rejected. Not started. |

---

## 3. Data Flow (Executed Research Pipeline)

1. **Ingestion & preprocessing:** CloudSEN12+ `.tacocat` resolves 13-band inputs and 4-class masks; `DN × 0.0001` scaling with no extra radiometric offset correction; validity mask computed **on the full original image before tiling**.
2. **Inference (full resolution in Stage 3):**
   - U-Net FP32 ONNX (`B02, B03, B04, B08`, `512 × 512` tiles, `133.21 ms/tile` Kaggle CPU inference only).
   - `s2cloudless` v1.7.3 (10 official bands, thr `0.4`, no explicit shadow class).
   - Brightness (`B02, B03, B04`, mean reflectance `<= 0.27239999175071716`).
3. **Greedy ranking:** `Score = predicted clear pixels / original compressed TACO TIFF bytes` (All-Clear uses `valid_pixels / bytes`; Oracle Greedy uses `ground_truth_clear_pixels / bytes`). Skips items exceeding remaining budget; deterministic `sample_id` tie-breaking.
4. **Statistical evaluation:** 10/25/50/75% budgets, 30-seed Random baseline, fractional-knapsack upper bound (separate from Oracle Greedy), validation observation-level bootstrap (1,000 resamples), validation ROI-cluster bootstrap (184 ROIs, 1,000 resamples), and test ROI-cluster bootstrap (280 ROIs, 1,000 resamples).

---

## 4. Planned Stage 4 API (Not Implemented)

Schemas remain open (`docs/DECISION_LOG.md`). Planned endpoints: `GET /health`, `GET /observations`, `GET /observations/{id}`, `POST /segment`, `GET /models`, `GET /benchmarks`, `POST /simulate`, `GET /experiments`, `GET /experiments/{id}`.

---

## 5. Separation of Concerns

- **Core ML & research pipeline:** data, model, training, inference, ranking, simulation, and statistical evaluation — independent of HTTP/UI frameworks.
- **Backend API (planned):** Pydantic validation and artifact serving — no model training logic.
- **Frontend (planned):** presentation and Plotly visualisations only — consumes API outputs rather than reimplementing ranking logic.
