# ORBITRA — Decision Log

Authoritative record of project decisions. **Any change to the dataset, model, bands, scoring formula, evaluation protocol, framework or research scope must be recorded here — with reason and impact — before being adopted.** Open decisions are listed separately and must never be silently treated as confirmed.

---

## 1. Confirmed decisions

| # | Decision | Official choice |
|---|---|---|
| 1 | Project name | ORBITRA |
| 2 | Project scope | Offline software-only research prototype |
| 3 | Dataset | CloudSEN12+ expert-labelled subset (TACO format, `isp-uv-es/cloudsen12plus-l1c-high-taco`) |
| 4 | Main model | U-Net + MobileNetV3 encoder, four classes |
| 5 | U-Net input bands | B02, B03, B04, B08 (RGB + NIR) |
| 6 | Brightness input | RGB (B02, B03, B04) |
| 7 | s2cloudless input | Official required Sentinel-2 bands per its implementation |
| 8 | Model precision | FP32 and INT8 (ONNX Runtime quantisation), evaluated separately *(superseded in deployment by Decision 28: FP32 selected, static INT8 rejected after investigation)* |
| 9 | Main baselines | Brightness threshold and s2cloudless |
| 10 | Primary strategies | Six: FIFO, Random, Brightness, s2cloudless, Deep Learning, Oracle |
| 11 | Ranking formula | `Score = predicted useful pixels / actual encoded bytes` — identical for all predictive strategies |
| 12 | Oracle | Ground-truth useful area, 0/1 knapsack — idealised upper bound, not deployable *(clarified in Decision 30: implemented strategy is **Oracle Greedy**; fractional-knapsack upper bound is separate)* |
| 13 | Evaluation budgets | 10%, 25%, 50%, 75% |
| 14 | Random seeds | At least 30 |
| 15 | Backend | Python + FastAPI (+ Pydantic) |
| 16 | Frontend | React + TypeScript + Vite |
| 17 | Visualisations | Plotly.js |
| 18 | Frontend framework rejected | **Streamlit** — explicitly excluded from architecture, plans and dependencies |
| 19 | Physical satellite hardware | Not required |
| 20 | GPU training | Google Colab or Kaggle when needed |
| 21 | Class scheme | 0 Clear · 1 Thick Cloud · 2 Thin Cloud · 3 Cloud Shadow |
| 22 | Ground-truth discipline | Predictions for selection; ground truth for final scoring and Oracle only |
| 23 | Encoded sizes | Actual encoded file sizes with consistent encoding settings; never assumed |
| 24 | Mission-priority variant | Separate experiment only (`Rᵢ = (Âᵢ × Vᵢ) / Bᵢ`); not a primary strategy since V=1 makes it identical |
| 25 | MobileNetV3 4-channel adaptation (O9, approved 2026-12-23) | Replace encoder first conv 3→4 channels; copy pretrained RGB weights into B02/B03/B04 channels; **zero-initialise B08/NIR channel**; preserve all other pretrained weights. Option A + zero-init. Adapter (4→3) rejected: compresses NIR into 3 channels, weakening the spectral info the 4-band input was chosen for. Architectural decision — **not** experimentally proven superior; ablation vs alternatives deferred to Stage 2 |
| 26 | Normalisation statistics (O5, approved for Task 2.2) | Global per-channel mean/std over **valid pixels only** (padding + nodata excluded) from the **train split only**, channels B02/B03/B04/B08 in that order; float64 sum/sumsq accumulation. Full train split, or fixed deterministic subset of first 1,000 catalog-ordered entries if impractical. Saved to `configs/normalization.json` with method metadata. Per-image or patch-level stats rejected: they would erase the radiometric/cloud signal the model needs |
| 27 | 2048×2048 sample handling (approved for Task 2.2) | Random 512×512 crops inside the valid (unpadded) region during training — never resize. Identical crop coordinates for image and mask. Validation/test loader uses a deterministic centre crop; **Stage 3 evaluation overrides centre cropping** with non-overlapping 512×512 full-resolution tiles and pre-tile validity masking |
| 28 | Official deployable precision (Stage 2) | **FP32 ONNX selected** (`opset 17`, dynamic batch, fixed `512 × 512`, `22.98 MB`, SHA-256 `ffc57398cb5ea8fd5584582494315293d35efb51b8ada7c01922606100dc0654`). Static INT8 quantisation investigated across multiple calibration approaches and **rejected** due to unacceptable accuracy degradation |
| 29 | Useful-pixel definition (O6, Stage 3) | Only **Class 0 (Clear)** counts as useful for the primary mission objective (explicit mission assumption; thin cloud and shadow may be useful for other EO tasks) |
| 30 | Oracle Greedy vs. fractional knapsack (Stage 3) | Implemented **Oracle Greedy** ranks observations by ground-truth Clear pixels per original TACO payload byte (skipping items that do not fit; deterministic `sample_id` tie-breaking). It is **not** an exact `0/1 knapsack`; the **fractional-knapsack upper bound** is reported separately |
| 31 | Radiometric offset retention (`AUDIT-RAD1`, 2026-12-27) | Retain `reflectance = DN × 0.0001` with **no additional correction**. The 35 observations carrying `ml:radio_add_offset = -1000` metadata were already shifted by +1000 DN in the dataset release |

---

## 2. Open decisions

The following remain unresolved. They must be decided explicitly — recorded here with rationale — before implementation locks them in.

| # | Open decision | Status / notes |
|---|---|---|
| O1 | Final frontend visual design (theme details, layout) | Direction set (dark/navy, electric-blue accents); specifics pending |
| O2 | Exact API request/response schemas (Pydantic models) | Endpoint list agreed; field-level schemas pending |
| O3 | Final model hyperparameters (learning rate, epochs, loss weighting) | **Resolved** via `configs/train.yaml` and Stage 2 training run (max 25 epochs, early stop Epoch 20, best Epoch 15) |
| O4 | Final training hardware (Colab vs Kaggle, GPU tier) | **Resolved** — Kaggle NVIDIA Tesla T4 GPU used |
| O5 | Dataset-specific preprocessing details | **Resolved 2026-12-24** → decisions 26 (normalisation) + 27 (2048² crops), plus Decision 31 (radiometric offset retention). Brightness threshold value pending archival from research notebook |
| O6 | Definition of "useful pixels" per class combination | **Resolved** → Decision 29 (Class 0 Clear only for primary mission objective) |
| O7 | Project licence | TBD before public release |
| O8 | Observation collection size / sampling strategy for simulation | Pending dataset engineering |
| O9 | MobileNetV3 encoder adaptation to 4-channel input (B02,B03,B04,B08) | **Resolved 2026-12-23** → confirmed decision 25 (Option A + zero-init 4th channel). Implemented in `src/models/unet_mobilenetv3.py` |

---

## 3. Change-control rule

Before adopting any change to a confirmed decision:

1. Record the proposed change here: what, why, and expected impact.
2. State which documents must be updated for consistency (README, master plan, methodology, architecture, roadmap).
3. Obtain explicit approval before implementing.
4. Update this log's status from *confirmed* to *superseded* (keeping history) or add a new decision row.

Silent changes are treated as documentation defects.

---

## 4. Decision history

| Date | Change | Reason | Impact |
|---|---|---|---|
| 2026-12-23 | Initial decision set recorded | Documentation foundation | Establishes source of truth |
| 2026-12-23 | Frontend fixed as React + TypeScript + Vite; Streamlit rejected | Official stack decision | README and docs aligned; no Streamlit anywhere |
| 2026-12-27 | Decisions 28–31 recorded; O3, O4, O6 resolved | Documentation audit after Stage 2/3 research completion | Aligns precision (FP32), useful pixels (Clear-only), Oracle Greedy terminology, and radiometric offset retention across all docs |
