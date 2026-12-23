# ORBITRA — Research Methodology

Technical specification of the dataset, models, baselines, simulation and evaluation protocol. All performance figures referenced here are **provisional targets** until actually measured; no results exist yet.

---

## 1. Dataset

### 1.1 Source

**CloudSEN12+ expert-labelled subset (L1C)** in TACO format:
<https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>

| Property | Value |
|---|---|
| Samples | 10,847 (expert-labelled / `label_type == high` subset) |
| Bands | 13 Sentinel-2 L1C bands |
| Stored grid | Common **10 m** grid for all bands |
| Classes | 4 (see below) |
| Splits | Official train / validation / test (preserved) |
| Licence | CC0-1.0 for the TACO repackaging, subject to the dataset card |

Access is via the TACO reader (`taco` / `tacoreader`); installation details are pending Week-1 feasibility verification.

### 1.2 Annotation scheme

| ID | Class |
|---|---|
| 0 | Clear |
| 1 | Thick Cloud |
| 2 | Thin Cloud |
| 3 | Cloud Shadow |

### 1.3 Resolution: native vs. stored

Sentinel-2 bands have heterogeneous **native** resolutions (10 m, 20 m, 60 m). CloudSEN12+ stores **all 13 bands on a common 10 m grid**, with natively coarser bands resampled using **nearest-neighbour interpolation**. The *stored* resolution is therefore 10 m for every band; this must not be confused with each band's *native* acquisition resolution. Any further resampling required by model input sizes (e.g., 256×256 patches) is a separate, documented preprocessing step.

### 1.4 Input band configuration

| Component | Bands (contract indices) |
|---|---|
| U-Net + MobileNetV3 | B02(1), B03(2), B04(3) + B08(7) — channels-first (4,H,W) |
| Brightness baseline | B02(1), B03(2), B04(3) — channels-first (3,H,W) |
| s2cloudless | Official model bands B01(0), B02(1), B04(3), B05(4), B08(7), B8A(8), B09(9), B10(10), B11(11), B12(12); or all 13 bands — **channels-last (N,H,W,C)** per official implementation |

**Verified (Task 1.6, `docs/DATASET_DOCUMENTATION.md` §13.4):** all required bands are present in every sampled patch; stored uint16 DN converts to reflectance via ×10⁻⁴ (identical to s2cloudless's `DN/10000`); all bands share the common 10 m stored grid so no resampling is needed; s2cloudless excludes B03/B06/B07 while the U-Net uses B03 — inputs differ per method by design. The zero-padded patch borders must be masked before any method consumes the data.

**Feasibility gate (Week 1):** verify that the required bands, resolutions and annotations are present and compatible before implementation. Document all resampling and normalisation. If bands are unavailable or incompatible, report the issue — do not silently substitute inputs.

**Preprocessing prototype (Task 1.7):** `src/data/preprocessing.py` implements band extraction, DN→reflectance (×10⁻⁴), structural padding/nodata validity masking, per-method input preparation (U-Net 4ch, brightness 3ch channels-first; s2cloudless 10ch channels-last), and ignore-index-255 label handling. **Still open:** normalisation strategy/constants, augmentation, brightness threshold — see `DATASET_DOCUMENTATION.md` §13.5 and DECISION_LOG O5/O6.

### 1.5 Train/validation/test separation

The official geographic split is preserved; no sample may cross splits. The TACO packaging retains the release's own split labels for traceability.

---

## 2. Segmentation model

- **Architecture:** U-Net with a **MobileNetV3** encoder, four output classes.
- **Training precision:** FP32 baseline.
- **Deployment path:** PyTorch → ONNX export → ONNX Runtime → INT8 quantisation.
- **Augmentation:** Albumentations.
- **Experiment tracking:** MLflow.
- **Training hardware:** Google Colab or Kaggle GPU; inference benchmarking on laptop CPU.

### 2.1 Optimisation comparison

FP32 and INT8 variants are compared on:

- Model size (MB)
- CPU inference latency (batch 1, 256×256 input — provisional target ≤ 1 s/patch)
- Peak RAM consumption (provisional target ≤ 512 MB)
- IoU and F1-score
- Quantisation-related accuracy degradation

Provisional targets (not achieved results): model ≤ 25 MB, input 256×256, batch size 1.

Both FP32 and INT8 variants are evaluated **separately** in the downlink simulator under identical conditions.

---

## 3. Baselines

| # | Baseline | Role |
|---|---|---|
| 1 | **Brightness threshold** | Classical heuristic; RGB brightness threshold produces a predicted clear-sky pixel fraction |
| 2 | **s2cloudless** | Established Sentinel Hub pixel-based cloud detector; uses its own required bands |
| 3 | **U-Net + MobileNetV3** | Proposed deep-learning predictor; FP32 and INT8 variants |

The brightness baseline uses only image data — never ground-truth labels — during selection.

---

## 4. Segmentation evaluation metrics

- IoU (per class and mean)
- Precision, Recall, F1-score
- Macro-average metrics
- Confusion matrix
- Class-wise performance analysis
- Quantisation degradation (FP32 vs INT8 deltas)

---

## 5. Downlink simulation

### 5.1 Observation record

Each observation in the simulated queue contains:

| Field | Description |
|---|---|
| Image ID | Unique identifier |
| Acquisition timestamp | Observation time |
| Encoded image path | Path to the stored encoded image |
| Actual encoded size | Real file size in bytes — never assumed |
| Predicted class fractions | Clear / thick cloud / thin cloud / shadow fractions |
| Mission priority | Vᵢ (uniform = 1 in primary experiments) |
| Ground-truth labels | Reserved exclusively for final evaluation |

### 5.2 Consistency requirements

- All strategies use **identical observation collections** and **identical encoded files**.
- Consistent encoding settings for all observations.
- The canonical observation payload and its encoded size are identical across strategies; model-specific preprocessing must not change the transmission-cost denominator.

---

## 6. Prioritisation strategies

### 6.1 Six primary strategies

| Strategy | Selection method |
|---|---|
| FIFO | Oldest observations first |
| Random | Uniform random selection |
| Brightness | Predicted useful pixels from brightness heuristic |
| s2cloudless | Predicted useful pixels from s2cloudless |
| Deep Learning | Predicted useful pixels from U-Net (FP32 / INT8 reported separately) |
| Oracle | Ground-truth constrained optimisation — idealised upper bound |

### 6.2 Fair ranking requirement

Brightness, s2cloudless and Deep Learning **must** use the same scoring principle:

```
Score = predicted useful pixels / actual encoded bytes
```

No predictive strategy receives a different or more favourable formula. FIFO and Random are independent scheduling baselines. Useful-pixel definitions (e.g., which predicted classes count as "useful") are fixed in configuration and applied identically to all strategies.

### 6.3 Oracle

- Uses **ground-truth** useful-pixel area.
- Solved as a **0/1 knapsack** under the byte budget.
- Represents an idealised upper bound — **not deployable** and never used for prediction-based selection.

### 6.4 Separate mission-priority experiment

With uniform priority (Vᵢ = 1), a mission-weighted variant is mathematically identical to the plain Deep Learning strategy, so it is **not** listed as a separate primary strategy. A dedicated experiment instead uses non-uniform priorities:

```
Rᵢ = (Âᵢ × Vᵢ) / Bᵢ
```

where Âᵢ = predicted useful pixel area, Vᵢ = mission priority, Bᵢ = actual encoded bytes.

Non-uniform priorities are **simulated scenarios** unless genuine mission-priority data becomes available; they must be labelled as such in all reports.

---

## 7. Evaluation protocol

### 7.1 Bandwidth budgets

Experiments run at **10%, 25%, 50% and 75%** of the total encoded-byte budget.

### 7.2 Random seeds

Random selection is repeated with **at least 30 seeds**; mean and variance are reported.

### 7.3 Primary metrics

1. Total useful pixels delivered
2. Mission-weighted utility
3. Useful pixels per MB
4. Total transmitted bytes
5. Number of selected observations
6. Percentage of useful pixels delivered
7. Gap to Oracle

### 7.4 Ground-truth discipline

- Selection uses **predicted** fractions only.
- Final scoring uses **ground-truth** segmentation exclusively.
- Oracle may use ground truth (it is the upper bound); no other strategy may.

### 7.5 Reporting

- FP32 and INT8 results reported separately under identical conditions.
- Experimental limitations and failure cases documented.
- All numbers traceable to MLflow experiment logs and `experiments/` artifacts.
