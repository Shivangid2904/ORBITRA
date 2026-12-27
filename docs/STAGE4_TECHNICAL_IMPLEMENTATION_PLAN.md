# ORBITRA — Stage 4 Technical Implementation Plan

**Status:** Backend Milestones **M1–M3 implemented and verified**; frontend Milestones M4–M6 and packaging/E2E M7 pending.
**Implementation notes (M1–M3):**
- `GET /api/observations` and `GET /api/observations/{id}` strictly exclude `gt_clear_pixels`, `invalid_pixels`, and evaluation TP/FP/FN counts (enforced via column stripping + `extra="forbid"`).
- `GET /api/results/{validation,test,comparison}` return `source: "archived"` from verified CSV/JSON files and never mix validation and held-out test splits.
- `GET /api/experiments` and `GET /api/experiments/{experiment_id}` expose verified experiment metadata derived strictly from existing report files.
- `GET /api/strategies` distinguishes operational strategies (`fifo`, `random`, `brightness`, `s2cloudless`, `unet_fp32`), research references (`all_clear`, `oracle_greedy`), and theoretical bounds (`fractional_upper_bound`, non-executable).
- `POST /api/simulations` wraps `src.triage.simulator.run_downlink_simulation` directly (`source: "live"`), isolates GT evaluation metrics inside `evaluation` (`evaluation_only: true`), and reproduces archived validation and held-out test deterministic results and 30-seed Random means exactly.
- `GET /api/models/status` is metadata-only (never loads ONNX binaries) and marks static INT8 as `rejected` / `deployable: false`.
**Scope:** FastAPI backend + React/TypeScript/Vite "Mission Console" frontend exposing the completed Stage 1–3 research artifacts.
**Ground rules inherited from Stages 1–3:** research modules in `src/` are frozen contracts; `reports/` and `artifacts/` are read-only evidence; ground truth is never used for predictive ranking; historical results are loaded from files, never re-entered.

---

## 1. Architecture overview

```mermaid
flowchart TB
    subgraph FE["Mission Console (frontend/ — new)"]
        P1["Overview Dashboard"]
        P2["Observation Explorer"]
        P3["Triage Simulator"]
        P4["Strategy Comparison"]
        P5["Research & Model"]
        P6["About / Docs"]
    end

    subgraph API["FastAPI backend (src/api/ — new)"]
        R["Routers<br/>observations · simulations · results · models · health"]
        S["Services<br/>catalog · results · simulation · inference"]
        SCH["Pydantic schemas<br/>(API contracts)"]
        R --> S --> SCH
    end

    subgraph CORE["Existing research modules (read-only reuse)"]
        M1["src/data/manifest.py<br/>load_validation_table / load_test_table"]
        M2["src/triage/ranking.py + simulator.py<br/>frozen strategies & scoring"]
        M3["src/models/inference.py<br/>ONNX session + tiled inference"]
        M4["src/baselines/*<br/>brightness, s2cloudless"]
    end

    subgraph DATA["Evidence (read-only)"]
        RP["reports/stage3/{validation,test}/*.csv|json"]
        FIG["reports/figures/*.png"]
        ART["artifacts/onnx/orbitra_fp32*.json"]
        CAT[(".tacocat parquet<br/>(optional, on-demand)")]
    end

    FE -->|REST /api/*| API
    S --> M1 & M2 & M3 & M4
    S --> RP & FIG & ART & CAT
```

**Key architectural decisions**

| # | Decision | Rationale |
|---|---|---|
| D1 | Backend lives in `src/api/` (FastAPI + Pydantic + uvicorn); services are thin adapters over existing `src/` modules | Reuses verified loaders/simulator verbatim; zero changes to research code |
| D2 | Observation catalog is loaded **once at startup** into memory (~1,672 rows total) via `load_validation_table` / `load_test_table` | DataFrames are small; avoids per-request CSV parsing; pandas ops for filtering/pagination |
| D3 | Historical results are served by reading `reports/` CSV/JSON per request (with in-process cache) — **never** copied into code or DB | Preserves evidence chain; `REPORTS_INVENTORY.md` remains source of truth |
| D4 | `POST /api/simulations` executes `run_downlink_simulation` live on the merged observation table (deterministic, <1 s) and tags results `source: "live"`; archived report endpoints tag `source: "archived"` | Lets the UI demonstrate the simulator without mutating history; live runs are reproducible because inputs are frozen manifests |
| D5 | Ground-truth fields (`gt_clear_pixels`, delivered-clear metrics) appear **only** in simulation/results responses, clearly labelled `evaluation_only` | GT is required for scoring by design; it must never feed predictive ranking — enforced structurally because `ranking.py` never receives GT-dependent columns for predictive strategies |
| D6 | Live model inference is an **on-demand** endpoint only (`POST /api/inference/scene`), loading the ONNX session once at startup; all list/compare UI uses precomputed prediction columns | 133 ms/tile × up to 16 tiles/scene makes full-manifest inference impractical per request; precomputed Stage-3 predictions already exist for every observation |
| D7 | Charting: **Recharts** (React-native, lightweight). Note: older docs mention Plotly.js — superseded by this plan; DECISION_LOG O1 remains the place to record final approval | Recharts covers bar/line/comparison charts needed; no map view is justified (ROI IDs are not precise geometry) |
| D8 | No Leaflet — `roi_id`/`mgrs_tile` exist but no footprint geometry is stored; a map would be decorative, not research-meaningful | Explicitly out of scope (§14) |

---

## 2. Backend architecture

### 2.1 Layout

```
src/api/
├── main.py               # FastAPI app factory, CORS, router registration, startup/shutdown
├── deps.py               # Shared dependencies: settings, catalog store, results store, model session
├── schemas/
│   ├── observations.py   # Observation, ObservationPage, ObservationDetail
│   ├── simulations.py    # SimulationRequest, SimulationResult, BudgetResult, StrategyResult
│   ├── results.py        # ValidationResults, TestResults, ComparisonResponse, BootstrapCI
│   ├── models.py         # ModelStatus, ModelInfo
│   └── common.py         # Error envelope, pagination params
├── services/
│   ├── catalog.py        # Loads & caches validation/test tables via src.data.manifest
│   ├── results.py        # Reads reports/stage3/** into typed dicts (cached)
│   ├── simulation.py     # Wraps src.triage.simulator.run_downlink_simulation
│   └── inference.py      # Lazy ONNX session via src.models.inference
└── routers/
    ├── health.py
    ├── observations.py
    ├── simulations.py
    ├── results.py
    ├── models.py
    └── inference.py
```

Existing `src/` modules are imported, never modified.

### 2.2 Service responsibilities

**Catalog service (`services/catalog.py`)**
- Startup: `load_validation_table(canonical_observations.csv, brightness_validation_predictions.csv, unet_fp32_validation_predictions.csv, s2cloudless_validation_predictions.csv, sample_parquet=.tacocat)` → 612 rows; `load_test_table(test_observation_manifest.csv, test_full_resolution_audit.csv, *_test_predictions.csv ×3)` → 1,060 rows.
- Core merged columns actually returned by `src/data/manifest.py`: `sample_id, acquisition_datetime, payload_size_bytes, valid_pixels, gt_clear_pixels, fifo_rank, brightness_clear_pixels, s2cloudless_clear_pixels, unet_clear_pixels`, plus `roi_id` (always present on test manifest; on validation only when `sample_parquet` is provided). Additional fields (`height`, `width`, `source_archive`, `source_offset`, `source_split`, `radio_add_offset`, and per-method prediction extras such as `*_predicted_clear_fraction`, `*_predicted_clear_per_byte`, `unet_inference_seconds`, `unet_tiles_processed`) are **not** in the merged manifest output and require verified one-to-one left joins with the raw CSV/parquet sources (remaining `None` when absent).
- **Canonical test environment:** use `.venv` (`.venv\Scripts\python -m pytest tests/ -q` on Windows) for all backend and research tests.
- API: `list(split, filters, page, page_size)`, `get(split, sample_id)`, `strategies()`, `splits()` metadata.
- Filters: `split`, `roi_id`, `datetime` range, `min/max payload_size_bytes`, `has_prediction` per method, free-text `q` on `sample_id`.

**Results service (`services/results.py`)**
- Reads and caches: `downlink_simulation_results.csv`, `downlink_random_seed_results.csv`, `downlink_simulation_summary.json`, `paired_bootstrap_1000_summary.{csv,json}`, `roi_cluster_bootstrap_1000_summary.{csv,json}`, `unet_fp32_validation_summary.json`, `s2cloudless_validation_summary.json`, `unet_brightness_pixel_metrics.json`, `brightness_threshold.json`, `final_test_evaluation.json`, `FINAL_TEST_EVALUATION_SUMMARY.json`, `frozen_test_evaluation_config.json`, `test_downlink_simulation_results.csv`, `test_downlink_random_summary.csv`, `test_fractional_upper_bound.csv`, `test_roi_cluster_bootstrap_summary.csv`, `test_full_resolution_audit_summary.json`, `orbitra_fp32_metadata.json`.
- Returns split-labelled payloads (`split: "validation" | "test"`); every response carries `source: "archived"` and the report path it was read from.

**Simulation service (`services/simulation.py`)**
- Wraps `run_downlink_simulation(df, predicted_clear_cols={...})` with the canonical column mapping:
  `{"Brightness": "brightness_clear_pixels", "s2cloudless": "s2cloudless_clear_pixels", "U-Net FP32": "unet_clear_pixels"}`; adds `All-Clear` and `Oracle Greedy` internally.
- Budgets fixed to `(0.10, 0.25, 0.50, 0.75)`; Random uses the canonical 30 seeds.
- Returns per-strategy×budget summary rows; optional `include_selection` returns ordered `selected_sample_ids` (can be ~600 IDs — opt-in only).
- Live runs are deterministic: same manifest + same seeds ⇒ identical output (verified by Milestone-1 equivalence tests).

**Inference service (`services/inference.py`)**
- Startup (optional, flag-gated): `create_onnx_session(artifacts/onnx/orbitra_fp32.onnx)` once; `predict_scene_onnx` per request.
- Scene fetch uses `CloudSEN12Dataset`-style range reads via catalog `source_archive`/`source_offset` (fields already in manifests) — **no bulk download**.
- Disabled by default on machines without the ONNX file or when `ORBITRA_ENABLE_LIVE_INFERENCE=0`; `/api/models/status` reports availability honestly.

### 2.3 Startup & lifecycle

- `main.py` builds the `CatalogStore` and `ResultsStore` in a lifespan context; failures produce `503` with a clear message, not a crash.
- ONNX session is lazy: first `/api/inference/*` call loads it; status endpoint reports `loaded: false` until then.
- Config via env vars only: `ORBITRA_REPORTS_DIR` (default `reports/`), `ORBITRA_ARTIFACTS_DIR` (default `artifacts/`), `ORBITRA_TACOCAT_DIR` (default `data/raw/cloudsen12plus-l1c-high/.tacocat`), `ORBITRA_ENABLE_LIVE_INFERENCE`, `ORBITRA_CORS_ORIGINS`.

---

## 3. API contracts

All responses use a consistent envelope for errors: `{"detail": "...", "code": "..."}`. List endpoints use `?page=&page_size=` (max 200) returning `{items, total, page, page_size}`.

### 3.1 `GET /api/health`
- **Purpose:** liveness + capability report.
- **Response 200:**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "catalog": {"validation": 612, "test": 1060, "loaded": true},
  "reports_dir": "reports/",
  "live_inference": {"enabled": true, "model_loaded": false, "onnx_path": "artifacts/onnx/orbitra_fp32.onnx"}
}
```

### 3.2 `GET /api/observations`
- **Query:** `split=validation|test` (required), `q`, `roi_id`, `start`, `end` (ISO datetime), `min_bytes`, `max_bytes`, `method` (`unet|brightness|s2cloudless`), `page`, `page_size`.
- **Response 200:**
```json
{
  "items": [{
    "sample_id": "ROI_13071__20171219T095409_20171219T095410_T33SVB",
    "split": "validation",
    "roi_id": "ROI_13071",
    "acquisition_datetime": "2017-12-19T09:54:09+00:00",
    "height": 2048, "width": 2048,
    "payload_size_bytes": 25086653,
    "valid_pixels": 4000000,
    "predictions": {
      "unet_clear_pixels": 3396687, "unet_predicted_clear_fraction": 0.84917175,
      "brightness_clear_pixels": 3990923, "s2cloudless_clear_pixels": 3390000
    }
  }],
  "total": 612, "page": 1, "page_size": 50
}
```
- **GT policy:** `gt_clear_pixels` is **excluded** from list items; it appears only in `/api/observations/{id}` detail flagged `"evaluation_only": true`.
- **Errors:** `400` bad split/filter, `422` schema violation, `503` catalog not loaded.

### 3.3 `GET /api/observations/{observation_id}`
- **Query:** `split` (required — IDs are unique per split but the API requires explicit split to avoid ambiguity).
- **Response 200:** full observation incl. `source_archive`, `source_offset`, `radio_add_offset`, all prediction columns, `gt_clear_pixels` + `invalid_pixels` under `"ground_truth": {"evaluation_only": true, ...}`.
- **Errors:** `404` unknown ID, `400` missing split.

### 3.4 `GET /api/strategies`
- **Response 200:**
```json
{"items": [
  {"id": "fifo", "label": "FIFO", "kind": "scheduling", "deployable": true},
  {"id": "random", "label": "Random", "kind": "scheduling", "deployable": true, "seeds": 30},
  {"id": "brightness", "label": "Brightness", "kind": "predictive", "deployable": true},
  {"id": "s2cloudless", "label": "s2cloudless", "kind": "predictive", "deployable": true},
  {"id": "unet_fp32", "label": "U-Net FP32", "kind": "predictive", "deployable": true},
  {"id": "all_clear", "label": "All-Clear", "kind": "reference", "deployable": false},
  {"id": "oracle_greedy", "label": "Oracle Greedy", "kind": "reference", "deployable": false,
   "note": "Non-deployable upper-bound reference; uses ground truth."},
  {"id": "fractional_upper_bound", "label": "Fractional Upper Bound", "kind": "bound", "deployable": false}
]}
```

### 3.5 `GET /api/experiments`
- **Response 200:** catalogue of archived experiment/report groups:
```json
{"items": [
  {"id": "stage3_validation_downlink", "split": "validation", "kind": "downlink_simulation",
   "reports": ["reports/stage3/validation/downlink_simulation_results.csv"], "status": "archived"},
  {"id": "stage3_test_downlink", "split": "test", "kind": "downlink_simulation", ...},
  {"id": "stage2_test_segmentation", "split": "test", "kind": "segmentation_metrics", ...},
  {"id": "stage3_bootstraps", "kind": "statistical", ...}
]}
```

### 3.6 `GET /api/experiments/{experiment_id}`
- Returns the parsed report payload for the requested experiment (same shape as the corresponding `/api/results/*` endpoint; see 3.8–3.10). `404` unknown ID.

### 3.7 `POST /api/simulations`
- **Request:**
```json
{
  "split": "validation",
  "strategies": ["fifo", "random", "brightness", "s2cloudless", "unet_fp32", "all_clear", "oracle_greedy"],
  "budgets": [0.10, 0.25, 0.50, 0.75],
  "random_seeds": 30,
  "include_selection": false
}
```
- **Validation rules:** `split` required; `strategies` subset of allowed IDs (default = all seven); `budgets` must be subset of `{0.10,0.25,0.50,0.75}`; `random_seeds` int 1–30 (default 30); `include_selection` bool.
- **Response 200 (synchronous, ~<1 s):**
```json
{
  "source": "live",
  "split": "validation",
  "inputs": {"observations": 612, "total_payload_bytes": 2520116887,
             "total_gt_clear_pixels": 262133336, "note": "ground_truth used for scoring only"},
  "results": [
    {"strategy": "U-Net FP32", "budget_fraction": 0.50,
     "selected_observations": 228, "bytes_used": 1259213713,
     "bytes_utilisation": 0.999330, "gt_clear_pixels_delivered": 196978550,
     "percent_of_all_gt_clear": 75.1444, "clear_pixels_per_mb": 156429.8,
     "gap_to_upper_bound_percent": 2.8855}
  ],
  "random_summary": [{"strategy": "Random", "budget_fraction": 0.10,
     "mean_percent_of_all_gt_clear": 10.11, "std": 1.35, "seeds": 30}],
  "upper_bound": [{"budget_fraction": 0.10, "fractional_upper_bound_clear_pixels": 49420000,
     "oracle_greedy_percent_of_all_gt_clear": 18.88}]
}
```
- **Errors:** `400` invalid strategy/budget, `422` schema, `503` catalog unavailable.
- **GT note:** response includes `gt_clear_pixels_delivered` by design (it *is* the evaluation); UI must label it evaluation-only.

### 3.8 `GET /api/results/validation`
- **Response 200:** aggregated archived validation results:
```json
{"source": "archived", "split": "validation",
 "segmentation": {"unet_fp32": {...from unet_fp32_validation_summary.json},
                  "s2cloudless": {...}, "brightness": {...}},
 "downlink": {"strategies": [...rows from downlink_simulation_results.csv...],
              "random_30seed": {...summary...}},
 "bootstrap": {"paired_observation": {...}, "roi_cluster": {...}},
 "reports": ["<paths read>"]}
```

### 3.9 `GET /api/results/test`
- Same shape for held-out test: `test_downlink_simulation_results.csv`, `test_downlink_random_summary.csv`, `test_fractional_upper_bound.csv`, `test_roi_cluster_bootstrap_summary.csv`, `FINAL_TEST_EVALUATION_SUMMARY.json`, `frozen_test_evaluation_config.json`.
- Includes explicit `"split_label": "held_out_test"` to prevent validation/test confusion in UI.

### 3.10 `GET /api/results/comparison`
- **Query:** `metric=percent_of_all_gt_clear` (only supported metric initially).
- **Response 200:** pivoted table `{budgets: [0.10,...], strategies: [{id,label,values:[...],ci_low?,ci_high?}]}` merging validation + test blocks side-by-side but **never merged into one number** (convention: FP32/INT8 never merged; val/test never merged either).

### 3.11 `GET /api/models/status`
- **Response 200:**
```json
{"items": [{
  "id": "unet_fp32_onnx", "label": "U-Net + MobileNetV3-Large (FP32 ONNX)",
  "path": "artifacts/onnx/orbitra_fp32.onnx", "size_mb": 22.98,
  "sha256": "ffc57398...", "opset": 17, "input": "1x4x512x512",
  "parameters": 6023108, "checkpoint_epoch": 15,
  "available": true, "loaded": false,
  "inference_ms_per_tile_reported": 133.21,
  "note": "Latency measured on Kaggle CPU; inference only, excludes preprocessing."
}, {"id": "int8", "available": false,
    "note": "Static INT8 investigated and rejected (accuracy degradation); no deployable INT8 model exists."},
  {"id": "brightness"}, {"id": "s2cloudless", "version": "1.7.3", ...}]}
```

### 3.12 `POST /api/inference/scene` *(optional, flag-gated)*
- **Request:** `{"split": "validation", "sample_id": "..."}`.
- **Response 200:** per-tile predicted class counts + total predicted Clear pixels, `inference_seconds`, model id. Runs real ONNX inference via `predict_scene_onnx`; fetches the scene via range reads.
- **Errors:** `404` unknown obs, `503` inference disabled/model missing, `504`-style timeout handled as `503` with detail.
- Documented as **slow** (seconds–tens of seconds); UI must show progress state.

### 3.13 TypeScript alignment
- Backend is the contract source: after implementation, generate `frontend/src/api/schema.d.ts` via `openapi-typescript` (or hand-maintain `frontend/src/types/api.ts` mirroring Pydantic models — decide at M1; generation preferred to prevent drift).
- Pydantic `Field(description=...)` strings double as API documentation.

---

## 4. Frontend architecture

### 4.1 Stack & structure

```
frontend/
├── package.json, vite.config.ts, tsconfig.json, index.html
├── src/
│   ├── main.tsx, App.tsx, router.tsx
│   ├── api/client.ts          # fetch wrapper, error envelope handling
│   ├── api/schema.d.ts        # generated from OpenAPI (or types/api.ts)
│   ├── theme/tokens.ts        # design tokens (§6)
│   ├── components/
│   │   ├── layout/ (AppShell, Sidebar, TopBar)
│   │   ├── charts/ (BudgetBarChart, StrategyTable, MetricCard, CIChart)
│   │   ├── data/ (ObservationTable, Pagination, FilterBar, StatTile)
│   │   └── feedback/ (LoadingState, EmptyState, ErrorState, Badge)
│   └── pages/
│       ├── Overview.tsx
│       ├── Observations.tsx (+ ObservationDetail.tsx)
│       ├── Simulator.tsx
│       ├── Comparison.tsx
│       ├── Research.tsx
│       └── About.tsx
└── tests/ (vitest + testing-library)
```

### 4.2 Page specifications

**P1 — Overview Dashboard**
- *Data:* `/api/health`, `/api/results/test` + `/api/results/validation` headline numbers, `/api/models/status`.
- *Components:* hero key-result card (76.19% vs 72.61% vs 47.66% @50% test), budget comparison bar chart (Recharts), split statistics tiles (10,847 obs; 9,175/612/1,060), model card (22.98 MB, 133 ms/tile, mIoU 69.02% test), INT8-rejected notice, research highlights list.
- *States:* skeleton on load; error banner with retry; "archived results" badge everywhere numbers appear.

**P2 — Observation Explorer**
- *Data:* `GET /api/observations?split=…` + filters + pagination; detail via `/{id}?split=…`.
- *Components:* split toggle (validation/test — never mixed), filter bar (ROI, datetime, bytes, method), sortable table (sample_id, datetime, ROI, WxH, bytes, per-method predicted clear fraction), detail drawer showing all prediction columns + GT block labelled "Evaluation only — never used for ranking".
- *Interactions:* search-as-you-type (debounced), page size 25/50/100.
- *States:* empty state ("no observations match"), 404 detail, loading skeleton rows.
- *Note:* no image thumbnails in v1 — scenes are remote TACO payloads; a "fetch preview" can reuse `POST /api/inference/scene` later (uncertainty U2).

**P3 — Triage Simulator**
- *Data:* `/api/strategies`, `POST /api/simulations`.
- *Components:* strategy multi-select (predictive + references, Oracle visually distinct), budget selector (10/25/50/75%), Random-seed count display (30), run button, results table (per strategy×budget: selected count, bytes used/utilisation, % GT clear delivered, px/MB, gap-to-UB), optional expandable selection list.
- *Interactions:* run is synchronous; disable button during call; show elapsed time.
- *States:* idle prompt, running spinner, error toast, empty selection warning.
- *Integrity:* response labelled "Live simulation — deterministic replay of frozen manifests"; GT columns badged "evaluation".

**P4 — Strategy Comparison**
- *Data:* `/api/results/comparison` (archived) + optional live re-run overlay.
- *Components:* grouped bar chart (% GT clear delivered vs budget, one bar group per strategy), Oracle Greedy + Fractional UB reference lines/bars, Random shown as mean±std band, table with exact values, CI whiskers for bootstrap comparisons (U-Net vs s2cloudless), val/test toggle.
- *States:* toggle between archived (default) and "recompute live" modes clearly separated.

**P5 — Research & Model**
- *Data:* `/api/models/status`, `/api/results/validation` segmentation block, `/api/experiments`.
- *Components:* model architecture card (U-Net+MobileNetV3-Large, 6.02M params, 4ch stem note), class legend (0–3 + ignore 255), metrics tables (per-class IoU/P/R/F1, confusion matrix heatmap optional), INT8 investigation summary (rejected, with numbers), dataset card (bands, splits, licence CC0-1.0), links to methodology docs.
- *States:* standard loading/error; absent INT8 model shown as "rejected — not available" not hidden.

**P6 — About / Documentation**
- Static content: project overview, architecture diagram (Mermaid rendered or static SVG), methodology summary, explicit limitations (simulation only, no real spacecraft ops, GT-evaluation discipline, INT8 rejected, latency scope), references (dataset card, s2cloudless, DECISION_LOG highlights).
- *States:* none beyond static.

### 4.3 Cross-cutting UX
- Global header: project name, split-context badge when viewing val/test, link to About.
- Every numeric result card carries `source` badge: **Archived report** vs **Live simulation**.
- No fake telemetry, no decorative charts — every chart maps to a real report field.

---

## 5. Design system

Direction: **dark research/mission-intelligence console** — deep navy/near-black, electric-cyan accents, restrained borders, high data-legibility.

### 5.1 Tokens (`frontend/src/theme/tokens.ts`)

```ts
export const colors = {
  bg: { app: "#0B1220", surface: "#111A2E", raised: "#16233C", overlay: "#0E1628" },
  border: { subtle: "#22314F", strong: "#2E4266" },
  text: { primary: "#E6EDF7", secondary: "#9FB0CC", muted: "#5E7191" },
  accent: { primary: "#22D3EE", success: "#34D399", warn: "#FBBF24", danger: "#F87171" },
  chart: {
    unet: "#22D3EE", s2cloudless: "#818CF8", brightness: "#FBBF24",
    fifo: "#94A3B8", random: "#A78BFA", oracle: "#F472B6",
    allClear: "#34D399", upperBound: "#F87171",
  },
} as const;

export const space = { xs: 4, sm: 8, md: 16, lg: 24, xl: 32 } as const;
export const radius = { sm: 6, md: 10, lg: 14 } as const;
export const font = {
  family: "'Inter', system-ui, sans-serif",
  size: { xs: 12, sm: 13, md: 14, lg: 18, xl: 24, xxl: 32 },
  weight: { regular: 400, medium: 500, semibold: 600, bold: 700 },
} as const;
```

### 5.2 Component rules
- Cards: `surface` bg, `subtle` border, `md` radius, `lg` padding; title `sm semibold secondary`, value `xl bold primary`.
- Tables: sticky header, `surface` row hover `raised`, numeric columns right-aligned tabular-nums.
- Charts: Recharts with `chart.*` palette, 2px strokes, no gradients, axis `muted` ticks, grid `border.subtle` dashed.
- Badges: `evaluation_only` → warn-tinted outline; `archived` → neutral; `live` → accent outline; `reference/Oracle` → distinct label "upper-bound reference".
- Motion: none beyond 150 ms colour transitions.

---

## 6. Data integration strategy

| Need | Source | Access |
|---|---|---|
| Observation lists/details | `load_validation_table`, `load_test_table` (merged manifests + predictions + optional parquet ROI join) | In-memory at startup |
| Historical downlink results | `reports/stage3/{validation,test}/downlink_simulation_results.csv`, `*_random_summary.csv`, `test_fractional_upper_bound.csv` | Read per request + `functools.lru_cache` |
| Bootstraps/CIs | `*_bootstrap_*_summary.{csv,json}` | Same |
| Segmentation metrics | `unet_fp32_validation_summary.json`, `s2cloudless_validation_summary.json`, `unet_brightness_pixel_metrics.json`, `final_test_evaluation.json`, `FINAL_TEST_EVALUATION_SUMMARY.json` | Same |
| Model metadata | `artifacts/onnx/orbitra_fp32_metadata.json`, `orbitra_int8_metadata.json` (for "rejected" display) | Same |
| Figures | `reports/figures/*.png` | Static file mount `/static/reports` |
| Live inference (optional) | `artifacts/onnx/orbitra_fp32.onnx` + TACO range reads | Lazy session |

**Integrity rules enforced in code review:**
1. `services/simulation.py` is the only caller of `run_downlink_simulation`; it passes the canonical `predicted_clear_cols` mapping verbatim.
2. No endpoint mutates `reports/` or `artifacts/` (read-only mounts; tests assert file hashes unchanged after API calls — cheap SHA spot-check).
3. `gt_clear_pixels` never appears in `predicted_clear_cols` inputs; `oracle_greedy_scores`/`fractional_knapsack_upper_bound` are invoked only inside `run_downlink_simulation` (which owns GT scoring by design).
4. Split labels are preserved end-to-end; comparison endpoint never averages val+test.

---

## 7. Folder structure (complete)

```
ORBITRA/
├── src/                        # research pipeline — UNCHANGED
│   ├── data/  models/  training/  evaluation/  baselines/
│   ├── optimization/  triage/
│   └── api/                    # NEW — FastAPI layer only
│       ├── main.py  deps.py
│       ├── schemas/  services/  routers/
├── frontend/                   # NEW — React app (structure in §4.1)
├── configs/  scripts/  tests/  docs/  reports/  artifacts/  notebooks/
├── pyproject.toml              # add api extras ONLY at implementation time:
│                               #   api = ["fastapi", "uvicorn[standard]", "pandas"]
└── Dockerfile (root or docker/)# multi-stage: python api + node build → nginx/static serve
```

No reorganisation of existing `src/` modules. `src/api/` is purely additive.

---

## 8. Testing strategy

### Backend (`tests/test_api_*.py`, pytest + fastapi TestClient)
- **Unit:** schema validation (bad split, bad budget, oversized page), catalog filters/pagination determinism, results-service parsing vs. known CSV row counts.
- **Contract:** every endpoint returns documented shape; error envelope consistent; GT field presence rules (absent in list, `evaluation_only` in detail/simulation).
- **Regression:** `POST /api/simulations` output equals archived `downlink_simulation_results.csv` values for deterministic strategies (the strongest possible equivalence check — live engine must reproduce history bit-for-bit); Random 30-seed mean±std within tolerance of `downlink_random_summary.csv`.
- **Integrity:** reports/artifacts file hashes unchanged after a full API smoke run.
- **Inference (optional):** session loads once; two calls reuse session; disabled-flag path returns honest 503.

### Frontend (vitest + @testing-library/react)
- Component tests: StatTile, BudgetBarChart (given fixture data), ObservationTable sorting/pagination, badges.
- API-client tests: mocked fetch — success, 4xx/5xx envelope, network failure.
- Page tests: each page renders loading→data and error states with MSW/fixture handlers.
- **E2E (Playwright, milestone M7):** open app → Overview shows key result → Explorer filters test split → Simulator runs U-Net@50% → Comparison shows archived chart → assert no console errors.

### Preservation
- Existing `tests/` (61+ tests incl. Milestone-1 equivalence) must keep passing untouched; new tests are additive files only.

---

## 9. Security & reliability

- **Read-only evidence:** API never writes to `reports/`, `artifacts/`, `configs/`; simulations are pure functions of frozen manifests.
- **No secrets:** no API keys needed; TACO range reads are anonymous HF CDN GETs.
- **Input validation:** Pydantic strict models; budget/strategy whitelists; `page_size` cap; `sample_id` treated as opaque string (path-traversal safe — never used in file paths).
- **Resource bounds:** catalog in memory ~tens of MB max; ONNX session ~23 MB + ORT overhead; range-read fetch capped by timeout; no unbounded caches (results cache keyed by fixed report set).
- **Failure modes:** missing reports dir → 503 with path; corrupt CSV → 503 naming file; ONNX missing → models/status `available:false`, inference 503; catalog parquet missing → health `catalog.loaded:false`.
- **CORS:** explicit origin list via env; default `http://localhost:5173` (Vite) only.
- **Honesty:** every response distinguishes `archived` vs `live`; INT8 shown as rejected; latency figure carries its measurement scope note.

---

## 10. Implementation milestones

Dependency order: backend data plane first (frontend needs real contracts), then UI shell, then pages, then polish/E2E.

### M1 — Backend scaffold + observation catalog *(unblocks everything)*
- **Create:** `src/api/{main,deps}.py`, `schemas/{common,observations}.py`, `services/catalog.py`, `routers/{health,observations}.py`, `tests/test_api_observations.py`.
- **Modify:** `pyproject.toml` (add `api` extra only).
- **Tasks:** app factory + lifespan; catalog load via manifest loaders; list/detail endpoints with filters+pagination; health.
- **Acceptance:** `/api/observations?split=test` returns 1,060 rows; detail returns GT flagged evaluation-only; tests pass; `uvicorn src.api.main:app` serves `/docs`.
- **Deliverable:** running API serving real observation data.

### M2 — Results service + experiments endpoints
- **Create:** `services/results.py`, `schemas/results.py`, `routers/results.py`, `routers/experiments` (or fold into results), `tests/test_api_results.py`.
- **Tasks:** parse all archived CSV/JSON listed in §6; `/api/results/{validation,test,comparison}`, `/api/experiments*`.
- **Acceptance:** numbers in responses match report files exactly (spot-check vs. README table); comparison never merges splits.
- **Deliverable:** complete historical-results API.

### M3 — Simulation service
- **Create:** `services/simulation.py`, `schemas/simulations.py`, `routers/simulations.py`, `routers/strategies.py`, `routers/models.py` (status), `tests/test_api_simulation.py`.
- **Tasks:** live `run_downlink_simulation` wrapper; equivalence test vs archived CSV; strategies/models-status endpoints.
- **Acceptance:** deterministic strategies reproduce archived values exactly; invalid requests 400; selection opt-in works.
- **Deliverable:** interactive simulator backend.

### M4 — Frontend scaffold + design system + app shell
- **Create:** `frontend/` Vite+React+TS project, `theme/tokens.ts`, `api/client.ts` + generated types, `AppShell/Sidebar/TopBar`, router with six routes (pages as placeholders), badge/loading/error components.
- **Tasks:** `npm create vite` equivalent; Recharts install; proxy `/api` → `localhost:8000` in dev.
- **Acceptance:** `npm run dev` renders shell + placeholder pages; theme tokens applied; build passes.
- **Deliverable:** styled empty console.

### M5 — Data pages (Overview, Explorer, Research, About)
- **Create:** the four pages + charts/tables components; wire to M1/M2 endpoints.
- **Acceptance:** real numbers render from API; loading/error/empty states verified; val/test clearly separated.
- **Deliverable:** read-only console fully functional.

### M6 — Simulator + Comparison pages
- **Create:** `Simulator.tsx`, `Comparison.tsx` + interactions.
- **Acceptance:** live sim runs and matches archived numbers; comparison charts show budgets/strategies/CI; Oracle labelled upper-bound.
- **Deliverable:** complete six-page console.

### M7 — Inference endpoint (optional) + E2E + Docker + docs
- **Create:** `services/inference.py`, `routers/inference.py`, Playwright e2e, `Dockerfile`, final doc updates.
- **Acceptance:** e2e workflow green; docker build produces runnable image (api + static frontend); README/docs updated; all tests pass.
- **Deliverable:** containerised Mission Console.

**Parallelisation:** M4 can start once M1 contracts are sketched (schemas are the contract); M5/M6 strictly after M2/M3.

---

## 11. Acceptance criteria (Stage 4 gate)

1. All six pages render real data from the API — zero hard-coded result numbers in components.
2. Live simulation reproduces archived deterministic results exactly (regression test).
3. GT never influences predictive ranking (structural + test-verified).
4. Validation and test results are visually and structurally separated everywhere.
5. Oracle Greedy and Fractional Upper Bound labelled as non-deployable references.
6. INT8 shown as investigated-and-rejected; only FP32 ONNX presented as deployable.
7. Existing test suite passes unchanged; new API/frontend tests pass; Playwright e2e green.
8. Docker image builds and serves the console.
9. No modifications to `src/` research modules, `reports/`, `artifacts/`, notebook, or configs.

---

## 12. Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Manifest loaders expect Kaggle-era paths | Medium | They already take `Path` args; M1 wires repo-relative defaults; tests prove loading locally |
| s2cloudless optional dep missing on API host | Medium | Baseline *predictions* are precomputed — API never imports s2cloudless; live inference endpoint only needs ONNX |
| Live inference too slow for demo | High (by design) | Flag-gated; UI defaults to precomputed predictions; endpoint documented as on-demand |
| Report schema drift | Low | Results service validates expected columns and 503s with file name rather than guessing |
| GT leakage via API | Low | Structural separation + review rule + test asserting field absence in list responses |
| Frontend/backend type drift | Medium | OpenAPI-generated TS types (preferred) or mirrored `types/api.ts` with contract tests |
| Recharts vs documented Plotly.js | Low | This plan supersedes; record in DECISION_LOG at implementation (O1) |
| Large selection payloads (`include_selection`) | Low | Opt-in flag; default responses are summary-only |

---

## 13. Out of scope (explicit)

- Real satellite commanding, RF/downlink physics, orbital mechanics — simulation only.
- Live TACO browsing/image tiles in v1 (no stored imagery; range-read preview deferred — U2).
- Leaflet/maps — no footprint geometry available (D8).
- INT8 model serving — rejected in Stage 2; displayed as such only.
- Mission-priority experiment (EXP-G1 deferred in Stage 3) — not surfaced.
- Re-training, re-quantisation, or any change to models/checkpoints.
- Authentication/multi-user — single-user research console.
- Random strategy re-seeding UI beyond the canonical 30 seeds.
- Streamlit — permanently rejected (DECISION_LOG 18).

---

## 14. Unresolved design decisions (to close during implementation)

| # | Question | Proposed default |
|---|---|---|
| U1 | OpenAPI-generated TS types vs hand-written `types/api.ts` | Generate via `openapi-typescript` at M4 |
| U2 | Observation image preview (range-read fetch ~1.4 MB/scene, seconds) | Defer to post-M7; detail page shows metadata only |
| U3 | GT visibility in Observation Explorer detail | Show under clearly-badged "Evaluation only" block (needed for research transparency); revisit if owner prefers hiding |
| U4 | Recharts vs Plotly.js (older docs say Plotly) | Recharts per current stack confirmation; record as DECISION_LOG entry |
| U5 | Docker topology: single container (api+static) vs compose | Single multi-stage image serving `frontend/dist` via FastAPI StaticFiles or nginx — decide at M7 |
| U6 | Port convention: API 8000, Vite 5173 | Standard; CORS restricted to it |
