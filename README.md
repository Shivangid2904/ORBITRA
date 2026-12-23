# ORBITRA

**ORBITRA: Satellite Image Triage under Limited Downlink**

*A resource-aware satellite image triage and mission prioritisation system built on lightweight computer vision, deep learning and edge-AI principles — evaluated entirely in an offline software simulation.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)](#current-project-status)
[![License](https://img.shields.io/badge/license-TBD-lightgrey)](#license)

---

## Overview

Downlink bandwidth remains one of the most constrained resources in Earth observation. When a satellite passes over a region of interest, it may collect far more imagery than it can transmit to the ground. ORBITRA investigates whether **lightweight AI-based cloud segmentation can improve which observations are worth transmitting** — without sending every full-resolution image.

The central research question:

> **Can lightweight AI-based satellite image segmentation improve useful information delivery under limited downlink bandwidth, while maintaining acceptable segmentation quality and computational efficiency?**

ORBITRA is a **software-only research prototype**. It is *not* a satellite operating system, a spacecraft communication system, or an autonomous spacecraft. All experiments run offline on a laptop (CPU) and cloud GPUs for training.

---

## Problem & motivation

- **Bandwidth is scarce.** EO satellites routinely discard or defer imagery because the downlink cannot carry everything acquired in one pass.
- **Clouds waste bandwidth.** A large fraction of optical acquisitions are dominated by cloud cover that provides little value to downstream users.
- **Onboard AI already exists.** ESA's Φ-sat-1 mission demonstrated an on-board neural network (CloudScout) for cloud detection on the Myriad 2 accelerator — ORBITRA builds on this lineage rather than claiming to invent it.

ORBITRA extends this idea from *binary onboard filtering* to a **triage problem**: given a queue of candidate observations with real encoded sizes and limited transmission budget, which images maximise useful (clear-sky) information per byte?

---

## Key features (planned)

- **Four-class cloud segmentation** on Sentinel-2 imagery: Clear, Thick Cloud, Thin Cloud, Cloud Shadow.
- **U-Net + MobileNetV3** segmentation model, quantized FP32 → INT8 via ONNX Runtime for CPU-efficient inference.
- **Classical baselines** for honest comparison: brightness thresholding and [s2cloudless](https://github.com/sentinel-hub/sentinel2-cloud-detector).
- **Bandwidth-constrained downlink simulator** using real encoded file sizes — never assumed sizes.
- **Six prioritisation strategies** compared under identical conditions, including an Oracle upper bound.
- **Planned** "ORBITRA Mission Console": a FastAPI backend with a React + TypeScript + Vite frontend for mission overview, image exploration, model benchmarks, downlink simulation and strategy comparison.

> ⚠️ **Nothing in this repository is implemented yet.** See [Current project status](#current-project-status).

---

## System architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        DS["CloudSEN12+<br/>(Sentinel-2 L1C)"]
        ENC["Image encoder<br/>(consistent settings)"]
        DS --> ENC
    end

    subgraph Models["Segmentation Models"]
        B1["Brightness baseline"]
        B2["s2cloudless"]
        DL["U-Net + MobileNetV3<br/>FP32 / INT8 (ONNX)"]
    end

    subgraph Sim["Downlink Simulator"]
        Q["Observation queue<br/>size, timestamp, predicted fractions"]
        OPT["Prioritisation engine<br/>FIFO · Random · Brightness ·<br/>s2cloudless · Deep Learning · Oracle"]
        Q --> OPT
    end

    subgraph Eval["Evaluation"]
        M["Metrics: useful pixels,<br/>utility, pixels/MB, gap to Oracle"]
    end

    ENC --> Models
    Models -->|predicted clear fraction| Q
    OPT -->|selected observations| M
    DS -.->|ground-truth labels| M
```

---

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| Dataset | [CloudSEN12+](https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco) (TACO format) |
| Processing | NumPy, Rasterio, OpenCV |
| Deep learning | PyTorch — U-Net + MobileNetV3 |
| Augmentation | Albumentations |
| Cloud baseline | [s2cloudless](https://github.com/sentinel-hub/sentinel2-cloud-detector) |
| Experiment tracking | MLflow |
| Optimisation | ONNX export + [ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) INT8 quantization |
| Backend / Frontend | FastAPI + Pydantic / React + TypeScript + Vite + Plotly |
| Testing | Pytest |
| Packaging | Docker |
| GPU training | Google Colab / Kaggle |

---

## Installation

> **Environment scaffold only** — the dataset pipeline and ML stack are not yet implemented; heavy dependencies are added at later stages.

```bash
git clone https://github.com/Shivangid2904/ORBITRA.git
cd ORBITRA
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
pip install -e ".[dev]"
pytest
```
```

Dataset access requires cloning the TACO reader and pulling the CloudSEN12+ release — see the collapsed methodology appendix at the bottom of this file.

---

## Repository structure

```text
ORBITRA/
├── configs/          # YAML configs: model, data, training, simulation parameters
├── data/
│   ├── raw/          # Downloaded CloudSEN12+ samples (git-ignored)
│   ├── processed/    # Preprocessed patches, encoded images, feature caches
│   └── samples/      # Small example observations for quickstart/demos
├── notebooks/        # Exploratory analysis and feasibility notebooks
├── src/
│   ├── data/         # Dataset loading, band extraction, preprocessing
│   ├── models/       # U-Net + MobileNetV3 definition, ONNX export
│   ├── training/     # Training loop, losses, MLflow logging
│   ├── baselines/    # Brightness and s2cloudless predictors
│   ├── optimization/ # ONNX INT8 quantization and benchmarking
│   ├── triage/       # Observation queue and prioritisation strategies
│   ├── evaluation/   # Segmentation metrics and downlink evaluation
│   └── api/          # FastAPI backend endpoints
├── frontend/          # React + TypeScript + Vite app (Mission Console)
│   └── src/pages/     # Mission Overview, Image Explorer, Model Benchmark,
│                      # Downlink Simulator, Strategy Comparison, Research Results
├── experiments/      # Experiment configs, runs, and result artifacts
├── tests/            # Pytest suite
├── reports/          # Figures, tables, and write-ups from experiments
├── Dockerfile
├── pyproject.toml
├── .gitignore
└── README.md
```

**Large datasets and model checkpoints are never committed.** `data/raw/`, `data/processed/`, checkpoints and MLflow artifacts are git-ignored; see `.gitignore`.

---

## Roadmap

| Week | Milestone |
|---|---|
| 1 | Environment setup and dataset feasibility |
| 2 | Dataset engineering |
| 3 | Deep-learning baseline |
| 4 | Classical and existing baselines |
| 5 | Model optimization (ONNX INT8) |
| 6 | Downlink simulator |
| 7 | Prioritisation engine |
| 8 | Research evaluation |
| 9 | Backend and frontend (Mission Console) |
| 10 | Testing and finalization |

## Current project status

**Repository created. Implementation has not started.**

> **Next milestone:** environment setup and CloudSEN12+ dataset feasibility testing — verifying that the required Sentinel-2 bands (B02, B03, B04, B08, plus the bands s2cloudless needs), resolutions and annotations are available and compatible before any model work begins.

---

## Planned application: ORBITRA Mission Console

A professional, aerospace-inspired research dashboard (planned, not implemented):

1. **Mission Overview** — current queue, budget, and delivery state
2. **Image Explorer** — browse observations with segmentation overlays
3. **Model Benchmark** — FP32 vs INT8 size, latency, RAM and accuracy
4. **Downlink Simulator** — run prioritisation under constrained budgets
5. **Strategy Comparison** — FIFO, Random, Brightness, s2cloudless, Deep Learning, Oracle
6. **Research Results** — aggregated metrics and gap-to-Oracle analysis

Visual direction: deep black/navy background, restrained electric-blue accents, clean technical typography, interactive Plotly charts, satellite imagery with segmentation overlays.

---

## Documentation

The `docs/` directory contains the authoritative project specification:

- [Dataset Documentation](docs/DATASET_DOCUMENTATION.md) — verified CloudSEN12+ dataset facts, bands, labels, licensing
- [Project Master Plan](docs/PROJECT_MASTER_PLAN.md) — source of truth: scope, objectives, deliverables
- [Research Methodology](docs/RESEARCH_METHODOLOGY.md) — dataset, models, baselines, simulation and evaluation protocol
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md) — components, data flow and planned API
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md) — four-stage, ten-week plan
- [Experiment Tracker](docs/EXPERIMENT_TRACKER.md) — experiment log template and planned experiments
- [Decision Log](docs/DECISION_LOG.md) — confirmed and open decisions, change control

---

## References

- Aybar, C., et al. *CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow detection in Sentinel-2.* Data in Brief, 2024. [DOI:10.1016/j.dib.2024.110852](https://doi.org/10.1016/j.dib.2024.110852) · [Dataset (TACO)](https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco) · [Project page](https://cloudsen12.github.io/)
- Greco, A., et al. *The Φ-Sat-1 Mission: The First On-Board Deep Neural Network Demonstrator for Satellite Earth Observation.* IEEE Transactions on Geoscience and Remote Sensing, 2022. [IEEE Xplore](https://ieeexplore.ieee.org/document/9600851)
- Ronneberger, O., Fischer, P., & Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Howard, A., et al. *Searching for MobileNetV3.* ICCV, 2019. [arXiv:1905.02244](https://arxiv.org/abs/1905.02244)
- Sentinel Hub. *s2cloudless — cloud detector for Sentinel-2 imagery.* [GitHub](https://github.com/sentinel-hub/sentinel2-cloud-detector) · [PyPI](https://pypi.org/project/s2cloudless/)
- ONNX Runtime. *Quantize ONNX models.* [Documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- TACO specification. [asterisk.coop/taco](https://asterisk.coop/taco/spec/)

---

## Limitations & honest caveats

- **Offline simulation.** No real spacecraft, ground station, or RF link is modelled; downlink is a byte budget, not a channel.
- **Dataset limits.** CloudSEN12+ labels cover specific regions and sensors; annotation noise and class imbalance (especially thin cloud and shadow) will affect results.
- **Segmentation uncertainty.** Model predictions drive selection but ground truth drives evaluation — prediction errors propagate into triage decisions.
- **Simplified downlink.** The simulator assumes a fixed budget and instant delivery; real scheduling involves contacts, latency and retransmission.
- **Hardware dependence.** CPU latency/RAM figures are machine-specific and will be reported with the benchmark hardware.
- **Clear-sky ≠ universally useful.** Some missions prioritise clouds (e.g., weather), snow or specific phenomena; ORBITRA assumes clear-sky utility as the default objective.
- **Oracle is not deployable.** It uses ground-truth labels and knapsack optimisation — an upper bound, not a strategy.

---

## License

To be determined before public release. Dataset usage follows the CloudSEN12+ license (CC0-1.0 for the TACO repackaging); see the [dataset card](https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco) for details.

---

<details>
<summary><strong>Methodology & evaluation protocol</strong> (technical appendix)</summary>

### Dataset & input bands

- **Dataset:** CloudSEN12+ L1C expert-labelled subset, accessed via [TACO](https://asterisk.coop/taco/spec/) / `tacoreader`. Official train/validation/test splits are preserved.
- **Bands & resolution:** CloudSEN12+ provides all **13 Sentinel-2 L1C bands on a common 10 m grid**. Bands that are natively acquired at coarser resolutions (20 m and 60 m) are resampled to 10 m using **nearest-neighbour interpolation** — the *stored* resolution is 10 m for every band, which is distinct from each band's *native* acquisition resolution. Any additional resampling required by a model's input size is documented separately.
- **Planned classes:** `0` Clear · `1` Thick Cloud · `2` Thin Cloud · `3` Cloud Shadow.
- **Main U-Net input:** Sentinel-2 B02, B03, B04 (RGB) + B08 (NIR). s2cloudless uses its own required bands (B01, B02, B04, B05, B08, B8A, B09–B12) per the official implementation. Brightness baseline uses RGB only.
- Band availability, resolution and annotation compatibility will be verified in Week 1; any resampling/normalization is documented, and incompatibilities are reported rather than silently worked around.

### Model optimisation

- Train FP32 U-Net + MobileNetV3 → export ONNX → INT8 quantization via ONNX Runtime.
- Compared on: model size, CPU latency, peak RAM, IoU, F1, quantization degradation.
- Provisional targets (256×256, batch 1): ≤ 25 MB model, ≤ 512 MB peak RAM, ≤ 1 s/patch CPU latency.

### Downlink simulation

Each observation record: image ID, acquisition timestamp, encoded image path, **actual encoded byte size**, predicted clear/cloud/thin-cloud/shadow fractions, mission priority, and reserved ground-truth labels. All strategies share identical observation collections and encoding settings; the transmission-cost denominator is consistent across strategies.

### Prioritisation strategies & fair ranking

| Strategy | Selection |
|---|---|
| FIFO | Oldest first |
| Random | Uniform random (≥ 30 seeds) |
| Brightness | `predicted useful pixels / actual encoded bytes` |
| s2cloudless | same scoring principle |
| Deep Learning | same scoring principle (FP32 and INT8 evaluated separately) |
| Oracle | ground-truth useful area, 0/1 knapsack — idealised upper bound |

**Brightness baseline.** The brightness baseline estimates useful clear-sky pixels from RGB brightness alone: pixels whose brightness exceeds a fixed threshold are counted as "clear-like". It produces a predicted useful-pixel fraction per observation and ranks observations with the **same scoring formula** as the other predictive strategies — `predicted useful pixels / actual encoded bytes` — using only image data, never ground-truth labels during selection.

Brightness, s2cloudless and Deep Learning use the **identical** scoring formula — no strategy receives a more favourable ranking rule. With uniform mission priority (V = 1), a "Deep Learning + Mission Value" variant is mathematically identical and is therefore **not** listed as a separate strategy; instead, a separate experiment uses non-uniform priorities:

`Rᵢ = (Âᵢ × Vᵢ) / Bᵢ` — reported as simulated scenarios unless genuine mission-priority data exists.

### Evaluation protocol

- Bandwidth budgets: **10%, 25%, 50%, 75%** of total encoded bytes.
- Metrics: total useful pixels delivered, mission-weighted utility, useful pixels per MB, total transmitted bytes, number selected, % of useful pixels delivered, gap to Oracle.
- Selection uses predicted fractions; final scoring uses ground-truth segmentation only.

</details>
