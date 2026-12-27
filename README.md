# ORBITRA

**Satellite Image Triage under Limited Downlink**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/Model-ONNX%20FP32-purple.svg)](https://onnxruntime.ai/)
[![Research](https://img.shields.io/badge/Research-Stage%203-success.svg)](#project-status)

**Live demo:** [ORBITRA — Satellite Image Triage](https://orbitra-satellite.netlify.app/)

An offline research simulation testing whether AI-based cloud segmentation can improve the delivery of useful Sentinel-2 imagery under constrained downlink bandwidth.

## Key Result

**On 1,060 held-out test observations, U-Net ranking delivered 76.19% of all ground-truth Clear pixels using 50% of the payload bytes, against 72.61% for s2cloudless and 47.66% for FIFO.**

U-Net delivered more Clear pixels than s2cloudless at all four test budgets. Paired ROI-cluster bootstrap intervals excluded zero at every budget. Note that U-Net uses 4 spectral bands (`B02`, `B03`, `B04`, `B08`), while the `s2cloudless` baseline uses 10 bands.

**Held-out test downlink results**

| Strategy | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| Oracle Greedy | 18.67% | 43.05% | 78.04% | 96.63% |
| **U-Net FP32** | **18.23%** | **42.36%** | **76.19%** | **94.85%** |
| s2cloudless | 16.66% | 40.06% | 72.61% | 92.04% |
| Brightness | 13.01% | 33.91% | 65.07% | 82.33% |
| Random (30-seed mean) | 9.99% | 25.02% | 49.96% | 74.87% |
| All-Clear | 9.72% | 22.44% | 49.90% | 75.00% |
| FIFO | 9.04% | 23.81% | 47.66% | 70.78% |

*Values represent the percentage of all ground-truth Clear pixels delivered within each byte budget.*

![Held-out test downlink results](reports/figures/test_downlink_chart.png)

*Full-resolution held-out test split (1,060 observations, 280 ROIs, 583,545,975 valid pixels, 3,452,391,979 original payload bytes).*

All-Clear ranks observations by `valid pixels / original payload bytes`, treating every valid pixel as useful. Oracle Greedy ranks by ground-truth Clear pixels per byte. It is a non-deployable reference, not an exact 0/1 knapsack solution. A separate fractional-knapsack upper bound was calculated.

## The Problem

Earth-observation satellites can acquire more imagery than they can transmit. Cloud-covered scenes consume downlink capacity while offering less usable optical imagery.

> Given a queue of observations, their payload sizes and predicted Clear-pixel counts, which observations should be transmitted to deliver the most useful information within a byte budget?

ORBITRA investigates this as an offline software simulation. It does not implement spacecraft hardware, RF communication, ground stations or orbital control.

## How It Works

```mermaid
flowchart TD
    A["CloudSEN12+ Sentinel-2 observations"] --> B["Preprocessing and validity masking"]
    B --> C["Clear-pixel prediction"]
    C --> D["Brightness baseline"]
    C --> E["s2cloudless baseline"]
    C --> F["U-Net + MobileNetV3-Large"]
    D --> G["Predicted Clear pixels / payload bytes"]
    E --> G
    F --> G
    G --> H["Greedy downlink selection"]
    H --> I["10%, 25%, 50%, 75% byte budgets"]
    I --> J["Ground-truth evaluation and ROI bootstrap"]
```

**Dataset:** [CloudSEN12+ L1C expert-labelled subset](https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco) (CC0-1.0), containing 10,847 observations: 9,175 training, 612 validation and 1,060 test observations. The official splits are geographically separated by ROI.

**Model:** U-Net with a MobileNetV3-Large encoder. Inputs are B02, B03, B04 and B08; outputs are Clear, Thick Cloud, Thin Cloud and Cloud Shadow. The selected deployment model is FP32 ONNX (approximately 22.98 MB).

**Inference efficiency:** Approximately 133 ms per 512 × 512 tile using ONNX Runtime on Kaggle CPU. This measures model inference only, excluding preprocessing and data loading.

**INT8:** Static quantisation was investigated and rejected. Its best diagnostic result was 64.94% mIoU against 74.13% for FP32 on a 50-image validation subset. This was a diagnostic comparison, not a full validation evaluation.

**Baselines:**

- **Brightness:** Pixels with mean B02/B03/B04 reflectance below 0.2724 are predicted Clear. The threshold was selected using training data.
- **s2cloudless 1.7.3:** Threshold 0.4, `all_bands=False`, `average_over=1`, `dilation_size=1`, using the official 10-band configuration.

**Selection:** Predictive strategies rank observations by:

`predicted Clear pixels / original compressed payload bytes`

The simulator skips an observation that does not fit the remaining budget and continues to the next eligible observation. Ties are broken by sample ID.

## Results

### Held-out test: Downlink performance

The held-out test table and chart are shown under [Key Result](#key-result) above (1,060 observations across 280 ROIs, 583,545,975 valid pixels, 3,452,391,979 original payload bytes).

### Test statistical analysis

Paired ROI-cluster bootstrap comparing U-Net FP32 with s2cloudless across 280 ROI clusters and 1,000 resamples.

| Budget | Mean U-Net advantage | 95% confidence interval |
|---|---:|---:|
| 10% | +1.29 pp | +0.40 to +2.81 pp |
| 25% | +2.19 pp | +0.85 to +3.86 pp |
| 50% | +3.21 pp | +1.63 to +5.09 pp |
| 75% | +2.84 pp | +1.18 to +4.91 pp |

All four intervals exclude zero, supporting a U-Net advantage over s2cloudless on the held-out test split under the bootstrap assumptions.

### Validation: Full-resolution downlink performance

| Strategy | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| U-Net FP32 | **18.54%** | **41.26%** | **75.14%** | **95.98%** |
| s2cloudless | 17.97% | 40.96% | 73.58% | 93.82% |
| Brightness | 14.88% | 34.24% | 64.84% | 83.50% |
| FIFO | 4.87% | 22.41% | 48.32% | 73.59% |

Values are percentages of all validation ground-truth Clear pixels delivered.

![Validation Clear pixels delivered vs downlink budget](reports/figures/downlink_clear_pixels_vs_budget.png)

*Full-resolution validation split (612 observations, 262.1M ground-truth Clear pixels). This figure presents validation results, not held-out test results.*

**Validation ROI-cluster bootstrap:** U-Net versus s2cloudless, 184 ROI clusters and 1,000 resamples.

| Budget | Mean U-Net advantage | 95% confidence interval |
|---|---:|---:|
| 10% | +0.52 pp | -0.19 to +1.27 pp |
| 25% | +0.76 pp | -1.94 to +2.41 pp |
| 50% | +1.76 pp | -1.29 to +4.39 pp |
| 75% | +2.26 pp | +0.32 to +4.80 pp |

Only the 75% validation interval excludes zero.

### Validation: Full-resolution Clear segmentation

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| U-Net FP32 | **92.98%** | **96.13%** | **94.53%** |
| s2cloudless | 84.93% | 93.54% | 89.03% |
| Brightness | 71.60% | 81.48% | 76.22% |

These are binary Clear-versus-not-Clear metrics calculated across full-resolution validation images.

### Stage 2: Four-class segmentation test

| Metric | Result |
|---|---:|
| Mean IoU | 69.02% |
| Pixel accuracy | 88.35% |
| Clear IoU | 87.23% |
| Thick Cloud IoU | 84.23% |
| Thin Cloud IoU | 46.38% |
| Cloud Shadow IoU | 58.24% |

These four-class metrics use one 512 × 512 crop per observation, including a centre crop for large images. They are not directly comparable with Stage 3 full-resolution tiled results.

Stage 3 held-out test evaluation used full-resolution tiled observations and per-observation Clear-pixel counts. Test pixel-level Precision, Recall and F1 were not computed.

## Limitations

- **Simulation only:** No real satellite, RF link, ground station or contact scheduling.
- **Clear-only assumption:** Other missions may value thin cloud or cloud-shadow pixels.
- **Processed data:** Uses CloudSEN12+ Sentinel-2 L1C products, not raw onboard sensor data.
- **Payload model:** Transmission costs use original compressed TACO TIFF payload sizes, not a new compression pipeline.
- **Baseline limitation:** s2cloudless does not explicitly identify cloud shadow.
- **Hardware limitation:** Kaggle CPU inference timing does not establish onboard spacecraft performance.
- **Test metric limitation:** Full-image pixel-level Precision, Recall and F1 were not computed for the Stage 3 test set.

## Installation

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

Install dependencies and run tests:

```bash
pip install -e ".[dev]"
pytest
```

On preconfigured CUDA environments, avoid replacing the installed CUDA-enabled PyTorch build.

### Running the Stage 4 Web Application

Start the FastAPI backend:

```powershell
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the React + TypeScript frontend in a second terminal (`--strictPort` prevents silently switching away from port `5173`):

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173`. Optional environment variable in `frontend/.env.example`: `VITE_API_BASE_URL` (leave blank during local dev to use the Vite `/api` proxy to `http://127.0.0.1:8000`).

Run frontend checks:

```powershell
cd frontend
npm test
npx tsc --noEmit
npm run build
```

Note: The web application provides metadata-focused observation exploration and live byte-budget downlink simulation. Raw TACO GeoTIFF previews, live ONNX scene inference, Docker packaging, and real satellite telemetry are not included.

## Deployment

- **Frontend:** Hosted on Netlify at [https://orbitra-satellite.netlify.app/](https://orbitra-satellite.netlify.app/), built from `frontend/` with Vite (`npm run build` → `dist/`) and pointed at the backend via `VITE_API_BASE_URL`.
- **Backend:** FastAPI service hosted on Render's free tier (`requirements-api.txt`, `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`, health check `/api/health`, CORS configured via `ORBITRA_CORS_ORIGINS`).
- **Data & limitations:** The API serves archived Stage 2/3 research reports tracked in this repository and runs deterministic byte-budget downlink simulations from those tables. On Render's free tier, expect a **~30–60 second cold-start delay** after inactivity before the API wakes and responds. Validation `roi_id` metadata is unavailable in production because the local-only `sample.parquet` file is not committed to Git. Live ONNX model weights are not loaded by the API (`loaded=false`), and raw satellite imagery previews are not served.

## Project Status

| Stage | Focus | Status |
|---|---|---|
| 1 | Dataset and feasibility | Completed |
| 2 | Model development and optimisation | Core completed; INT8 investigated and rejected |
| 3 | Downlink intelligence and evaluation | Research evaluations & modular `src/` extraction completed |
| 4 | Backend, frontend and demonstration | Deployed (Netlify frontend + Render free-tier FastAPI backend); Docker packaging & automated browser QA pending |

Core Stage 2–3 research modules (tiling, manifest loading, shared FP32 ONNX inference, Brightness and optional `s2cloudless` baselines, ranking, downlink simulator, bootstraps, and FP32 ONNX export) have been extracted into `src/` and covered by automated unit and regression tests. One-off exploratory analyses (INT8 investigations, radiometric offset audit, Kaggle session backups) remain preserved in `notebooks/ORBITRA_Research_Experiments.ipynb`.

## References

- [CloudSEN12+ paper](https://doi.org/10.1016/j.dib.2024.110852)
- [CloudSEN12+ dataset](https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco)
- [U-Net](https://arxiv.org/abs/1505.04597)
- [MobileNetV3](https://arxiv.org/abs/1905.02244)
- [s2cloudless](https://github.com/sentinel-hub/sentinel2-cloud-detector)
- [ONNX Runtime quantisation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

See [`docs/`](docs/) for detailed methodology, architecture, dataset processing and experiment records.