# ORBITRA — Development Roadmap

Official **four-stage, ten-week** roadmap reflecting verified project progress:
- **Stage 1:** Completed.
- **Stage 2:** Core model training, four-class evaluation, and FP32 ONNX export completed. Static INT8 quantisation investigated and rejected (no deployable INT8 model).
- **Stage 3:** Research computations, held-out test evaluation, report archival (`reports/`), and core `src/` modular extraction completed.
- **Stage 4:** FastAPI backend (M1–M3) and React + TypeScript + Vite frontend (M4–M6) implemented locally. Docker packaging and live Chrome screenshot QA remain pending.

---

## Stage 1 — Dataset & Feasibility (Weeks 1–2)

| # | Task | Status |
|---|---|---|
| 1.1 | Repository setup and Python environment | **Completed** |
| 1.2 | Dataset documentation and verification against dataset card | **Completed** |
| 1.3 | TACO reader setup (`taco` / `tacoreader` catalog integration) | **Completed** |
| 1.4 | Dataset inspection (bands, splits, label distribution) | **Completed** |
| 1.5 | Image–mask visualisation sanity checks | **Generated** (`data/processed/viz/`) |
| 1.6 | Band compatibility check (U-Net, brightness, `s2cloudless`) | **Completed** |
| 1.7 | Preprocessing pipeline prototype | **Completed** |
| 1.8 | Tiny U-Net feasibility test | **Completed** |
| 1.9 | ONNX export and ORT inference feasibility test | **Completed** |

---

## Stage 2 — Model Development & Optimisation (Weeks 3–5)

| # | Task | Status |
|---|---|---|
| 2.1 | U-Net + MobileNetV3-Large implementation (`cff9281`) | **Completed** |
| 2.2 | FP32 training pipeline (`fe5b924`, `ae50f3b`) & GPU training run | **Completed** (best Epoch 15, val mIoU `0.7156399936824754`, stopped Epoch 20) |
| 2.3 | Four-class segmentation evaluation (held-out test) | **Completed** (mIoU 69.02%, Pixel Acc 88.35%) |
| 2.4 | Brightness baseline (`B02, B03, B04`) | **Completed** (`src/baselines/brightness.py`, `reports/stage3/validation/brightness_threshold.json`) |
| 2.5 | `s2cloudless` baseline (official 10 bands) | **Completed** (`src/baselines/s2cloudless_runner.py`, optional dep) |
| 2.6 | ONNX export of trained FP32 model | **Completed** (opset 17, 22.98 MB, official deployable model) |
| 2.7 | Static INT8 quantisation investigation | **Completed — rejected** (unacceptable accuracy degradation) |
| 2.8 | FP32 CPU inference timing report | **Completed** (`133.21 ms/tile` inference only; peak RAM not measured) |

---

## Stage 3 — Satellite Downlink Intelligence (Weeks 6–8)

| # | Task | Status |
|---|---|---|
| 3.1 | Radiometric offset audit (`AUDIT-RAD1`) | **Completed (2026-12-27)** |
| 3.2 | Full-resolution validation & test audits/tiling | **Completed** (`1,767` val / `2,335` test tiles) |
| 3.3 | Downlink simulator core (original TACO payload bytes) | **Completed** (`src/triage/ranking.py`, `src/triage/simulator.py`) |
| 3.4 | FIFO policy | **Completed** |
| 3.5 | Random policy (30 seeds) | **Completed** |
| 3.6 | Brightness policy | **Completed** |
| 3.7 | `s2cloudless` policy | **Completed** |
| 3.8 | U-Net FP32 policy | **Completed** |
| 3.9 | Oracle Greedy & All-Clear reference | **Completed** |
| 3.10 | Bandwidth experiments at 10/25/50/75% | **Completed** |
| 3.11 | Paired ROI-cluster bootstrap (val & test) | **Completed** (`src/evaluation/bootstrap.py`, `reports/stage3/`) |
| 3.12 | Mission-priority experiment (`Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`) | **Deferred** |
| 3.13 | Code consolidation, report archival & formal closure | **Completed** (`src/`, `reports/REPORTS_INVENTORY.md`) |

---

## Stage 4 — Product Development & Demonstration (Weeks 9–10)

| # | Task | Status |
|---|---|---|
| 4.1 | FastAPI backend (`src/api/`) | **Completed (M1–M3)** — observation catalog, archived results, experiments, strategy catalogue, live simulator (`POST /api/simulations`), and metadata-only model status. Optional live ONNX scene inference deferred. |
| 4.2 | React + TypeScript + Vite frontend scaffold | **Completed** (`frontend/`, code-split production build, `node --test` unit suite) |
| 4.3–4.8 | Six Mission Control pages | **Completed** (Overview, Observation Explorer, Triage Simulator, Strategy Comparison, Research & Model, About) |
| 4.9 | End-to-end API/UI testing | **In progress** (112 backend tests + 5 frontend unit tests + 11/11 live proxy endpoint checks pass; Chrome DevTools screenshot QA pending) |
| 4.10 | Docker packaging | **Planned / not started** |
| 4.11 | Final documentation | **In progress** (`README.md`, `DEVELOPMENT_ROADMAP.md` updated) |
| 4.12 | Demonstration and presentation | **Ready for local demo** (`http://127.0.0.1:5173`) |

**Implementation plan:** [`docs/STAGE4_TECHNICAL_IMPLEMENTATION_PLAN.md`](STAGE4_TECHNICAL_IMPLEMENTATION_PLAN.md) — backend Milestones M1–M3 committed (`133c9d8`, `8c1d040`); frontend Milestones M4–M6 implemented locally (uncommitted); Docker packaging M7 pending.

---

## Stage Summary

```mermaid
flowchart LR
    S1["Stage 1 · Weeks 1–2<br/>Completed"] --> S2["Stage 2 · Weeks 3–5<br/>Core Done · INT8 Rejected"]
    S2 --> S3["Stage 3 · Weeks 6–8<br/>Completed · Modularised"]
    S3 --> S4["Stage 4 · Weeks 9–10<br/>Planned / Not Started"]
```
