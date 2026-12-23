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
| 8 | Model precision | FP32 and INT8 (ONNX Runtime quantisation), evaluated separately |
| 9 | Main baselines | Brightness threshold and s2cloudless |
| 10 | Primary strategies | Six: FIFO, Random, Brightness, s2cloudless, Deep Learning, Oracle |
| 11 | Ranking formula | `Score = predicted useful pixels / actual encoded bytes` — identical for all predictive strategies |
| 12 | Oracle | Ground-truth useful area, 0/1 knapsack — idealised upper bound, not deployable |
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
| 27 | 2048×2048 sample handling (approved for Task 2.2) | Random 512×512 crops inside the valid (unpadded) region during training — never resize. Identical crop coordinates for image and mask. Validation/test use a deterministic centre crop of the valid region. Crops outside the valid extent are impossible by construction, so every training crop contains valid pixels |

---

## 2. Open decisions

The following remain unresolved. They must be decided explicitly — recorded here with rationale — before implementation locks them in.

| # | Open decision | Status / notes |
|---|---|---|
| O1 | Final frontend visual design (theme details, layout) | Direction set (dark/navy, electric-blue accents); specifics pending |
| O2 | Exact API request/response schemas (Pydantic models) | Endpoint list agreed; field-level schemas pending |
| O3 | Final model hyperparameters (learning rate, epochs, loss weighting) | Pending Stage-2 experimentation |
| O4 | Final training hardware (Colab vs Kaggle, GPU tier) | Either acceptable; choose at Stage-2 start |
| O5 | Dataset-specific preprocessing details | **Resolved 2026-12-24** → decisions 26 (normalisation) + 27 (2048² crops). Remaining open part: normalisation constants for the other methods (brightness/s2cloudless) — only needed if those baselines are trained |
| O6 | Definition of "useful pixels" per class combination | Which predicted classes count as useful (e.g., Clear only vs Clear+Thin Cloud) — fix in config before Stage 3 |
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
