# ORBITRA — Dataset Documentation

Verified documentation for the approved ORBITRA dataset: **CloudSEN12+ expert-labelled subset (L1C), TACO distribution**.

> **Verification status:** facts below were checked against the official Hugging Face dataset cards and project publications on 2026-12-23. Items that could not be fully verified are explicitly marked **[UNVERIFIED]**. ORBITRA usage plans are marked **[PLANNED]**.

---

## 1. Dataset overview

CloudSEN12+ is the largest expert-labelled pixel dataset for cloud and cloud-shadow detection in Sentinel-2, published by the Image & Signal Processing group (ISP), Universitat de València, with ESA Copernicus / Sentinel-2 data. Version 1.1.x extends the original CloudSEN12 (Scientific Data, 2022) by doubling the expert-reviewed labels and adding 2048×2048 patches alongside 512×512 ones. The TACO repackaging distributes the **L1C expert-labelled (`label_type == high`) subset only**.

## 2. Official source and access

| Item | Value |
|---|---|
| Project website | <https://cloudsen12.github.io/> |
| Original release | CloudSEN12+ v1.1.x (GeoTIFFs also on ScienceDataBank) |
| TACO repackaging (used by ORBITRA) | <https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco> |
| Broader TACO distribution | <https://huggingface.co/datasets/tacofoundation/cloudsen12> (v1.1.2) |
| Format | TACO v3 — read via `taco` / `tacoreader` |

The TACO card explicitly states it is a **repackaging, not a new dataset**: pixel values and labels are kept as released except documented corrections (see §10).

## 3. Dataset identifier

- HF dataset ID: `isp-uv-es/cloudsen12plus-l1c-high-taco`
- TACO container name (per card): `cloudsen12plus-l1c-high`
- Sensor: Sentinel-2 MSI (`sentinel2msi`); task: semantic segmentation.

## 4. Size and splits — verified

| Property | Verified value |
|---|---|
| Total samples | **10,847** (`label_type == high` samples of the 50,247-sample release) |
| Patch sizes | 10,000 samples at **512×512** + 847 samples at **2048×2048** |
| Splits | `train` 9,175 · `validation` 612 · `test` 1,060 (= 10,847) |
| Sample unit | **Patches**, not scenes. Each patch derives from a geographic ROI (`roi_id`); 2,847 distinct ROI ids exist and **none crosses a split boundary** |

Excluded subsets (documented on the card): 10,000 `scribble` samples (different 7-class legend + 99 sentinel) and 29,400 `nolabel` samples ({0, 99} only — 0 is *not* Clear there). ORBITRA uses only the high-quality subset, so labels are clean four-class maps.

**[PLANNED]** ORBITRA will treat each patch as a candidate observation unit; whether 2048×2048 samples are used whole, tiled, or excluded is an open preprocessing decision (see DECISION_LOG O5/O8).

## 5. TACO format and sample structure — verified from `.tacocat`

- Container: HF repo = `.tacocat/` catalog (`COLLECTION.json` + `sample.parquet` + `children.parquet`, ~1.1 MB total) + two payload parts (`cloudsen12plus-l1c-high.0000.zip` ≈ 21.5 GB / 10,267 samples, `.0001.zip` ≈ 13.0 GB / 580 samples).
- **Structure leaves (verified):** `s2.tif` (input) and `label.tif` (target) — *not* `s2`/`cloud` as initially assumed.
- **Children-level metadata per asset:** `ml:crs` (e.g. EPSG:32719), `ml:tensor_shape` ([bands, height, width]), `ml:resolution_m` (10.0 for all), `ml:role` (input/target).
- **Sample-level metadata (verified fields):** `ml:split`, `ml:release_split`, `ml:sample_id`, `ml:roi_id`, `ml:s2_id`, `ml:mgrs_tile`, `ml:datetime` (ISO 8601), `ml:label_type` (constant `high`), `ml:thick_percentage`, `ml:thin_percentage`, `ml:cloud_shadow_percentage`, `ml:clear_percentage`, `ml:cloud_frac`, `ml:labelled_frac`, `ml:radio_add_offset`, `ml:solar_zenith_deg`, `ml:solar_azimuth_deg`, `ml:source_part`.
- **ML contract (verified):** input `s2` — multispectral raster, 13 bands, calibration `scaled`, scale_factor 0.0001, offset 0.0, processing_level `toa`, nodata 65535; target `cloud` — `label_raster`, classes [Clear, Thick Cloud, Thin Cloud, Cloud Shadow], `ml:binary` scheme with class_map [0,1,1,1], **`ignore_index: 255`**.
- Radiometry: **DN = 10000 × TOA reflectance**. PB 04.00 offset already corrected by the repackaging (`radio_add_offset` = −1000 for 35 samples, 0 for the rest — verified counts).

## 6. Sentinel-2 band information — verified

All 13 L1C bands are stored on a common **10 m grid**. Native resolutions below are the sensor's; stored resolution is 10 m for every band.

| Band | Name | Native res | Center λ (nm) |
|---|---|---|---|
| B01 | Coastal aerosol | 60 m | 443.5 |
| B02 | Blue | 10 m | 496.5 |
| B03 | Green | 10 m | 560.0 |
| B04 | Red | 10 m | 664.5 |
| B05 | Red edge 1 | 20 m | 704.5 |
| B06 | Red edge 2 | 20 m | 740.5 |
| B07 | Red edge 3 | 20 m | 783.0 |
| B08 | NIR | 10 m | 840.0 |
| B8A | Red edge 4 | 20 m | 864.5 |
| B09 | Water vapor | 60 m | 945.0 |
| B10 | Cirrus | 60 m | 1375.5 |
| B11 | SWIR 1 | 20 m | 1613.5 |
| B12 | SWIR 2 | 20 m | 2199.5 |

B10 (cirrus, index 10, 60 m native) **is present** in the stored 13-band raster — verified in the ML contract band list and in a decoded sample (nonzero values). s2cloudless compatibility therefore looks feasible; final confirmation happens when baselines run (Task 1.6/Stage 2).

**Resampling:** coarser native bands are resampled to the common 10 m grid. The TACO/CloudSEN12+ documentation describes nearest-neighbour resampling; the exact per-band resampling kernel should be reconfirmed against the release notes during Task 1.4 — **[PARTIALLY VERIFIED]**.

## 7. Spatial resolution

- Stored: every band at **10 m** pixel size on the common grid.
- Patch footprints: 512×512 px ≈ 5.12 km; 2048×2048 px ≈ 20.5 km per side.
- Original pre-padding sizes were 509×509 and 2000×2000, padded with zeros on left/bottom to multiples of 32 — padded border pixels should be masked during preprocessing **[PLANNED handling]**.

## 8. Label mapping — verified

| ID | Class | Description (per dataset card) |
|---|---|---|
| 0 | Clear | Pixels without cloud/cloud-shadow contamination |
| 1 | Thick Cloud | Opaque clouds blocking surface reflectance |
| 2 | Thin Cloud | Semitransparent clouds; hardest class to identify |
| 3 | Cloud Shadow | Shadows projected by thick/thin clouds |

- Nodata/ignored value: the ML contract declares **`ignore_index = 255`** for the label raster. Verified across all 10,847 samples: `ml:labelled_frac` = 1.0 everywhere, i.e. **no 255 pixels observed in the `high` subset** — but the loader must still treat 255 as ignore defensively. The value 99 appears only in the excluded scribble/nolabel subsets.
- **Pixel-level verification (Task 1.4, 4 samples fetched via range reads):** labels decode as `uint8`, shapes (512,512) and (2048,2048) matching `tensor_shape` metadata; observed values only {0,1,2,3} — e.g. one test sample {0: 179,992 · 2: 82,152}, one train sample {0: 8,139 · 1: 222,092 · 3: 31,913}, two fully-clear samples. Small sample — **not** a dataset-wide distribution claim.
- s2 rasters decode as `uint16`, shape (13, 512, 512), DN range observed 0–3,868 (consistent with TOA reflectance × 10⁴), no 65535 nodata pixels in the inspected sample; all 13 bands populated.
- Label noise exists: the authors published a "Lessons Learned" analysis (Aybar et al., IGARSS 2023) documenting incorrect annotations in cloud segmentation datasets including CloudSEN12 — relevant to the class-imbalance/label-quality limitations.

## 9. Licensing and attribution — verified

- **CloudSEN12+ release:** CC0-1.0 (public domain; no attribution legally required, citation requested by authors).
- **TACO repackaging (`isp-uv-es/...-taco`):** CC0-1.0 per its dataset card.
- **Underlying imagery:** Sentinel-2 data © ESA/Copernicus — Copernicus data policy applies to the source imagery.
- ORBITRA must cite: Aybar et al. 2024 (Data in Brief, DOI 10.1016/j.dib.2024.110852) and preferably Aybar et al. 2022 (Scientific Data, DOI 10.1038/s41597-022-01878-2). No redistribution restrictions beyond the licences above.

## 10. Split discipline — verified from `sample.parquet`

- `ml:split` values are **`train` (9,175), `validation` (612), `test` (1,060)** — note: the data uses `validation`, while the COLLECTION.json description text mentions `val`; `ml:release_split` mirrors the same strings. ORBITRA must map `validation` → its validation split.
- Splits are defined over **geographic ROIs**: 0 of 2,847 `roi_id` values cross a split (verified: 2,847 unique ROIs).
- **[PLANNED]** ORBITRA preserves train/validation/test exactly as released; validation is used for model selection, test only for final reporting. Temporal separation is **not guaranteed** — acquisition datetimes span 2017-05-04 → 2022-09-15 across the dataset, but no per-split temporal guarantee is documented.

## 11. ORBITRA-specific band selection — verified Task 1.6

| Component | Bands (contract indices) | Status |
|---|---|---|
| U-Net + MobileNetV3 | B02(1), B03(2), B04(3), B08(7) — channel order B02→B03→B04→B08 | **Compatible — verified on 7 real samples** (§13.4) |
| Brightness baseline | B02(1), B03(2), B04(3) | **Compatible — verified** (§13.4) |
| s2cloudless | Official model bands B01(0), B02(1), B04(3), B05(4), B08(7), B8A(8), B09(9), B10(10), B11(11), B12(12); all present | **Compatible — verified** (§13.4) |

s2cloudless also accepts the full 13-band tensor (`all_bands=True`) and selects `MODEL_BAND_IDS = [0,1,3,4,7,8,9,10,11,12]` internally — the stored band order B01,B02,…,B12 matches its `S2_BANDS` constant exactly, so **no band reordering is needed** for either input mode. Its required reflectance scaling is `DN/10000` = ×10⁻⁴ — identical to the contract `scale_factor` 0.0001. Input layout is channels-last `(N,H,W,C)`; our storage is channels-first `(13,H,W)` — a transpose is required at the adapter boundary (Task 1.7+).

## 12. Dataset limitations — verified vs. concerns

**Verified limitations:**
- Patch-based sampling: spatial context is limited to patch footprints; adjacent patches from the same ROI share geography.
- Two patch sizes (512², 2048²) mixed in one release — preprocessing must handle both.
- Label noise acknowledged by the authors (IGARSS 2023 paper); thin cloud is the hardest class.
- Resampling of 20 m/60 m bands to 10 m introduces interpolation artefacts relative to native acquisition.
- Radiometric offset correction (PB 04.00) already applied by the repackaging; `ml:radio_add_offset` (−1000 on 35 observations: 29 train / 3 validation / 3 test) preserves the original product offset for traceability only — the loader applies **no** additional correction (audited 2026-12-27; see `RESEARCH_METHODOLOGY.md` → Radiometric offset handling).

**Research concerns (not dataset defects):**
- Geographic/temporal coverage skews toward the ROIs selected by the authors; global generalisation is not guaranteed.
- Class imbalance (thin cloud, shadow) — now partially quantified: per-sample class percentages are distributed as metadata (`ml:clear_percentage` mean ≈ 55%, `ml:thick_percentage` ≈ 26%, `ml:thin_percentage` ≈ 9.6%, `ml:cloud_shadow_percentage` ≈ 8.8%; `clear_percentage` = −1 sentinel on 21 samples). Dataset-wide pixel distribution still requires decoding all masks (Stage 2/3 on cloud compute).
- Clear-sky "usefulness" is an ORBITRA assumption, not a dataset property.

## 13. Future access and handling plan — planned

- Access via `huggingface_hub.snapshot_download` + TACO reader on **cloud compute** (Colab/Kaggle); the dataset (~34.5 GB for the TACO repo) will not be downloaded to the local laptop.
- `data/raw/` and `data/processed/` are git-ignored; only small `data/samples/` examples may be committed.
- Loader must: select `label_type == high` samples, assert label values ∈ {0,1,2,3}, respect official splits, mask zero-padded borders, and convert DN→reflectance via ×10⁻⁴ **without** re-applying `radio_add_offset` (stored TIFF values are already corrected; see audit note above).

### 13.1 Reader implementation status (Task 1.3)

- **Reader:** `taco-eo` 0.17.0 from PyPI — prebuilt wheels include the native reader, so **no C++23/CMake/Ninja/libcurl/OpenSSL build is required** on Windows or Linux. (The source-build route `pip install -e "taco/python[ml]"` from the TACO repo requires those system tools and is only needed for unreleased features.)
- **Wrapper:** `src/data/taco_dataset.py` — `TacoCloudDataset` exposes `sources`, `structure`, `metadata()`, `split_column()`, `splits()` and `sample_locations()` over `taco.open_dataset`, with `DatasetAccessError` handling for missing/invalid sources.
- **Config:** `configs/dataset.yaml` records the HF identifier, expected structural leaves (`s2`, `cloud`) and split/class definitions; `source` is `null` until a local/cloud snapshot exists.
- **Verification:** `tests/test_taco_dataset.py` builds a synthetic TACO fixture with `taco.open_writer` and verifies open/metadata/split/error paths — **4 tests pass**. Real CloudSEN12+ validation is deferred to Task 1.4+ on cloud compute.
- **Note:** `taco.ml.Dataset`/`plot_sample` from the HF card exist only on the TACO repo's main branch (`[ml]` extra), not in the released `taco-eo` wheel; ORBITRA uses the stable `taco.open_dataset`/`taco.read` API instead.

### 13.2 Actual inspection performed (Task 1.4 — completed locally)

Full dataset download was **not** required: the `.tacocat` catalog (~1.1 MB) plus TACO `/vsisubfile/{offset}_{size},/vsicurl/{url}` HTTP range reads allow fetching individual GeoTIFF entries (label ≈ 1–30 KB, s2 ≈ 1.4 MB) directly from Hugging Face.

- **Script:** `scripts/inspect_cloudsen12.py` (`--pixels` fetches one label per split + one 2048² label). GeoTIFFs are zstd-compressed; decode needs `tifffile` + `imagecodecs` (dev extras).
- **Catalog cache:** `data/raw/cloudsen12plus-l1c-high/.tacocat/` (git-ignored; ~1.1 MB).
- **Known reader issue:** `taco-eo` 0.17.0 `open_dataset()` fails on this dataset — `Collection.from_dict` rejects the `dataset_version` field in COLLECTION.json (newer TACO version than the wheel supports). Workaround used: read `.tacocat` parquet directly for metadata; `taco.read_bytes` works fine for payload range reads. Affects `TacoCloudDataset.metadata()` on the real dataset — **tracked as an open implementation issue**, not a research-decision change.
- **Samples actually decoded:** 4 labels (one per split + one 2048²) and 1 s2 raster (part 0000, sample 0). See §8 for observed values.

### 13.3 Image–mask visual inspection (Task 1.5 — completed locally)

**Script:** `scripts/visualize_samples.py` — reuses the Task 1.4 `.tacocat` cache and `/vsisubfile/…,/vsicurl/…` range reads; no bulk download. **Figures:** `data/processed/viz/*.png` (git-ignored), one 2×2 figure per sample (RGB, false-colour, mask, overlay) with class legend and sample IDs.

**Samples rendered (7 total, all fetched live via range reads):**

| Figure | Split | Patch | Mask classes observed |
|---|---|---|---|
| `train-cloudy.png` | train | 512² | {0,1,2,3} |
| `train-clear.png` | train | 512² | {0} (100% clear) |
| `validation-cloudy.png` | validation | 512² | {0,1,2,3} |
| `validation-clear.png` | validation | 512² | {0} |
| `test-cloudy.png` | test | 512² | {0,1,2,3} |
| `test-clear.png` | test | 512² | {0} |
| `mixed-2048.png` | train | 2048² | {0,1,2,3} |

Cloudy picks were chosen to maximise cloud-class coverage (all three of thick/thin/shadow > 0% in metadata) among the cloudiest quartile; clear picks are the highest `clear_percentage` samples. The 2048² pick is the sample with `clear_percentage` closest to 50%.

**Bands and scaling (verified):**
- Band indices confirmed against `COLLECTION.json` `ml:contract`: index 1 = B02 blue, 2 = B03 green, 3 = B04 red, 7 = B08 NIR (13-band tensor, contract order coastal…swir22).
- True-colour RGB = **B04, B03, B02**; false-colour = **B08, B04, B03** (NIR–red–green).
- Display scaling: DN × 10⁻⁴ → TOA reflectance, then a per-image **2nd–98th percentile stretch** to [0,1]. This is display-only; no model preprocessing was performed.
- Contract nodata = 65535: counted per sample and rendered black if present — **0 nodata pixels observed in all 7 samples** (DN range 0–15,300).

**Mask verification:**
- `label.tif` decodes as `uint8`, spatial dims exactly match the s2 H×W (512² and 2048² verified).
- Values observed: only **{0,1,2,3}** — no 255 (`ignore_index`) and no unexpected values in any of the 7 masks.
- Per-class mean-DN ordering is physically consistent with the labels (alignment sanity check, not an accuracy claim): thick cloud brightest (e.g. train-cloudy B04 ≈ 3,268 DN), thin cloud intermediate, cloud shadow darkest; fully-clear scenes show uniformly moderate reflectance. The figures in `data/processed/viz/` are provided for human visual confirmation of spatial alignment.

**Anomalies / unexpected values (verified, not discarded):**
- **Zero-padded border labelled Clear.** The 512² patches are zero-padded from 509×509 (and 2048² from 2000×2000) per §7. In every cloudy 512² sample, class 0 covers exactly **3,063 px = 512² − 509²** with mean DN ≈ 0–1 — i.e. the padding border is labelled `Clear`, not ignored. `clear_percentage = 0` samples therefore still contain ~1.2% "Clear" pixels that are pure padding. Preprocessing must mask the border (already planned); it also means small `clear_percentage` values are slightly overstated.
- The 2048² sample's class-0 pixels include genuine clear land (mean B04 ≈ 264 DN — notably dark, likely water/shadowed terrain); its padding border is correspondingly larger (2048² − 2000² = 194,304 px).
- `ml:clear_percentage = −1` sentinel exists on 21 samples (already documented); excluded from visual-selection statistics.

**Limitations:** 7 samples is a spot check, not a distribution claim; the `taco-eo` 0.17.0 `open_dataset` incompatibility (§13.2) remains an **open issue** — unchanged.

**Human visual review (recorded Task 1.7, project owner):** the seven figures were visually inspected. Observations: cloudy samples show generally plausible correspondence between visible cloud structures and mask classes; clear samples show uniformly Clear masks; thick/thin cloud and cloud-shadow regions appear broadly plausible in the overlays; the 512² padding issue remains important; the 2048² sample shows visible dark right/bottom edges consistent with the documented 2000²→2048² padding (verified programmatically: zero border on rows/cols 2000–2047). This is qualitative review only — **no pixel-level alignment or segmentation-accuracy claim is made**.

### 13.4 Band compatibility check (Task 1.6 — completed locally)

**Script:** `scripts/check_band_compatibility.py` — re-fetches the same 7 samples as Task 1.5 via range reads and dumps per-band statistics. No bulk download.

**Verified on all 7 samples (6× 512² + 1× 2048², across train/validation/test):**

- `s2.tif` decodes as **uint16, shape (13, H, W)** — channels-first, contract band order B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B10,B11,B12 (indices 0–12).
- **All 13 bands populated** in every sample, including B10 cirrus (index 10) and the 60 m-native bands resampled to the 10 m grid.
- **Zero nodata pixels** (no 65535) in any band of any sample; DN max observed 5,660 (512²) / 3,148 (2048²) → max TOA reflectance ≈ 0.57, consistent with `DN = 10000 × reflectance`.
- **Padding signature confirmed in image data:** exactly 1.2% zero pixels in every band of 512² samples (= 3,063 px border) and 4.6% in the 2048² sample (= 194,304 px border) — identical across all bands, matching the §7/§13.3 padding finding.
- **U-Net bands** indices {1,2,3,7} extract as a consistent (4,H,W) uint16 tensor; **brightness RGB** {1,2,3} as (3,H,W); **s2cloudless** model bands {0,1,3,4,7,8,9,10,11,12} as (10,H,W), or all 13 as (13,H,W).

**s2cloudless official requirements** (verified against `sentinel-hub/sentinel2-cloud-detector`, `s2cloudless/cloud_detector.py` + `utils.py`):

- Model input: `(N,H,W,13)` all bands (`all_bands=True`, internally subsets `MODEL_BAND_IDS`) **or** `(N,H,W,10)` bands in order **B01,B02,B04,B05,B08,B8A,B09,B10,B11,B12** — channels-last.
- Reflectance = `DN/10000` — identical to our ×10⁻⁴ scaling; PB 04.00 harmonization already applied by the repackaging (`radio_add_offset`).
- The package does **not** handle nodata internally — it expects a separate data mask; our padding border must be masked before inference (consistent with §13.3).
- No minimum-resolution requirement is documented; Sentinel Hub feeds it whatever grid is requested, so the common 10 m stored grid is usable **without additional resampling**. (Model was trained on Sentinel Hub L1C inputs; exact training resolution is not stated in the package docs — treat 10 m input as compatible-but-unverified until baseline runs in Stage 2.)

**Cross-method summary:** all three methods read from the same 13-band uint16 tensor; only index selection and layout (channels-first vs s2cloudless channels-last) differ. Shared bands: B02,B03,B04,B08 ⊂ s2cloudless set except B03 (s2cloudless model excludes B03, B06, B07). No method requires bands absent from the dataset; no resampling needed for any method at the stored 10 m grid.

**Open items (not decided here):** MobileNetV3 first-layer adaptation for 4-channel input (technical options to be reported at model implementation); exact brightness threshold (Stage 2 baseline); s2cloudless model-training resolution assumption (verify empirically in Stage 2).

### 13.5 Preprocessing prototype (Task 1.7 — completed locally)

**Module:** `src/data/preprocessing.py` — pure NumPy, no new dependencies. Tests: `tests/test_preprocessing.py` (17 tests, synthetic + 2 real range-read samples).

**Functions:**

| Function | Behaviour |
|---|---|
| `dn_to_reflectance` | uint16 DN → float32 ×10⁻⁴; nodata 65535 → 0.0 (validity carried by mask, not value) |
| `extract_bands` | `(13,H,W)` uint16 → `(C,H,W)` float32 reflectance, order preserved |
| `detect_padding` / `padding_mask` | structural detection: edge-contiguous rows/cols that are zero in **all 13 bands** → `(top,bottom,left,right)` widths and boolean mask |
| `valid_pixel_mask` | `~(padding ∪ nodata-any-band)` → `(H,W)` bool |
| `training_labels` | returns a **copy** of the label with invalid pixels → 255 (`ignore_index`); original labels untouched |
| `prepare_unet` / `prepare_brightness` / `prepare_s2cloudless` | (4,H,W) / (3,H,W) channels-first float32; s2cloudless (H,W,10) channels-last in official band order |
| `validate_spatial_shape` | asserts shared H,W divisible by 32; no resizing/cropping performed |

**Padding geometry — verified on real samples (extends §13.3):** padding occupies the **bottom and right edges** (not left): 512² → zero border rows/cols 509–511 (3,063 px); 2048² → rows/cols 2000–2047 (48 px, 194,304 px). Valid content is the top-left 509² / 2000². Detection is structural (full edge rows/columns zero across all bands), so interior zero pixels — e.g. genuine dark/water pixels — are **not** misclassified as padding. Verified counts match Task 1.5 findings exactly, including via an automated pytest against live range reads.

**Nodata:** any band == 65535 invalidates the pixel; none observed in inspected samples, handled defensively. Label 255 preserved as ignore.

**Still unresolved (not decided in this task):** per-method normalisation constants (dataset-wide vs per-image statistics), augmentation strategy, brightness threshold, MobileNetV3 first-layer adaptation — recorded as open decisions (DECISION_LOG O3/O5/O6).

### 13.6 End-to-end feasibility on a real sample (Task 1.9 — completed locally)

**Script:** `scripts/end_to_end_feasibility.py`; **test:** `tests/test_end_to_end.py` (skips without the `.tacocat` cache).

One real sample (`train-cloudy`, 512², all four classes) was fetched via range reads and pushed through the full chain: `prepare_unet` → TinyUNet (PyTorch) → ONNX export (opset 17, dynamic H/W axes) → ONNX Runtime CPU. Verified: input `(4,512,512)` float32 finite; valid=259,081 px, invalid=3,063 px; labels carry exactly 3,063 ignore-index-255 pixels; forward logits `(1,4,512,512)` finite; ORT-vs-PyTorch max|diff|=1.9e-5.

**Mask-aware loss verified empirically:** with `ignore_index=255`, labelling the 3,063 invalid pixels with real classes changed the summed CE loss (399,343 → 407,555), while permuting 1,000 *valid* labels also changed it (399,201) — proving invalid pixels are excluded and genuine classes (incl. Clear) still contribute. Mean loss equals sum/n_valid exactly (1.5414).

**Prototype measurements** (tiny model, not final performance): ORT CPU latency ≈5.7 ms @64², ≈53 ms @256² (20 runs, batch 1); process peak working set ≈966 MB (includes torch+ORT).

### 13.7 Training loader and normalisation (Task 2.2 — implemented)

**Loader:** `src/data/cloudsen12_dataset.py` — a torch `Dataset` over the `.tacocat` catalog (direct parquet join; does not use `taco.open_dataset`). Two payload sources: `source="hf"` HTTP range reads (default, no bulk download) and `source="local"` against a TACO snapshot directory. Official splits preserved (train 9,175 / validation 612 / test 1,060); the test split is never loaded for training or selection.

**Crops (decision 27):** 512² samples returned whole; 2048² samples yield random 512² crops inside the valid (unpadded) region for training and a deterministic centre crop for validation/test. Image and mask share crop coordinates.

**Normalisation (decision 26):** `scripts/compute_normalization.py` accumulates per-channel sum/sumsq over valid pixels only (padding + nodata excluded) from the train split, channels B02/B03/B04/B08; output `configs/normalization.json` records mean, std, channel names, dataset id, split, sample counts and method. Approved fallback: first 1,000 deterministic catalog-ordered entries if the full split is impractical.

**Augmentation:** `src/data/augment.py` — NumPy horizontal/vertical flips and k·90° rotations applied identically to image and mask; class ids and ignore-index 255 preserved (no interpolation).

## 14. Authoritative references

- Aybar, C., et al. *CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow detection in Sentinel-2.* Data in Brief 56:110852, 2024. DOI: 10.1016/j.dib.2024.110852
- Aybar, C., et al. *CloudSEN12, a global dataset for semantic understanding of cloud and cloud shadow in Sentinel-2.* Scientific Data 9:782, 2022. DOI: 10.1038/s41597-022-01878-2
- Aybar, C., et al. *Lessons Learned From CloudSEN12 Dataset: Identifying Incorrect Annotations in Cloud Semantic Segmentation Datasets.* IGARSS 2023. DOI: 10.1109/IGARSS52108.2023.10282381
- Dataset card: <https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>
- TACO distribution card: <https://huggingface.co/datasets/tacofoundation/cloudsen12>
- TACO specification: <https://asterisk.coop/taco/spec/>
- s2cloudless: <https://github.com/sentinel-hub/sentinel2-cloud-detector>
