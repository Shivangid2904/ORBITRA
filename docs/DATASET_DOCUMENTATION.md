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

## 5. TACO format and sample structure

- One Arrow table via `.tacocat`; arrays decoded through `tacoreader`.
- Each sample: input slot `s2` (raster, multispectral, 13 bands, unit 1, scaled) + target slot `cloud` (mask, `label_raster`, 4 classes).
- Radiometry: **DN = 10000 × TOA reflectance**. Processing-baseline-04.00 products carry a +1000 DN offset; the repackaging subtracts `radio_add_offset` per record (stored values = released values − offset). 9,353 of ~1.72×10⁹ valid pixels were ≤1000 DN and clipped at 1.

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

Scale factor 0.0001 applies to all bands except B10, whose scale factor is listed as **N/A** in the TACO metadata — **[UNVERIFIED]** whether B10 carries usable reflectance values; this matters because s2cloudless requires B10 (see §11 and feasibility task 1.4/1.6).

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

- Nodata/ignored value: **99**, present only in `scribble`/`nolabel` subsets — **not present in the `high` subset ORBITRA uses**. No ignore-index handling is required for the approved subset, but the loader should still assert labels ∈ {0,1,2,3}.
- Label noise exists: the authors published a "Lessons Learned" analysis (Aybar et al., IGARSS 2023) documenting incorrect annotations in cloud segmentation datasets including CloudSEN12 — relevant to the class-imbalance/label-quality limitations.

## 9. Licensing and attribution — verified

- **CloudSEN12+ release:** CC0-1.0 (public domain; no attribution legally required, citation requested by authors).
- **TACO repackaging (`isp-uv-es/...-taco`):** CC0-1.0 per its dataset card.
- **Underlying imagery:** Sentinel-2 data © ESA/Copernicus — Copernicus data policy applies to the source imagery.
- ORBITRA must cite: Aybar et al. 2024 (Data in Brief, DOI 10.1016/j.dib.2024.110852) and preferably Aybar et al. 2022 (Scientific Data, DOI 10.1038/s41597-022-01878-2). No redistribution restrictions beyond the licences above.

## 10. Split discipline — verified

- Splits are defined over **geographic ROIs**: the card states 0 of 2,847 ROI ids cross a split, i.e. separation is spatial, not random-patch.
- The broader TACO card describes the strategy as "stratified".
- **[PLANNED]** ORBITRA preserves train/validation/test exactly as released; validation is used for model selection, test only for final reporting. Temporal separation is **not guaranteed** by the release documentation — do not claim it.

## 11. ORBITRA-specific band selection — planned

| Component | Bands | Status |
|---|---|---|
| U-Net + MobileNetV3 | B02, B03, B04, B08 | All present at native 10 m — compatible |
| Brightness baseline | B02, B03, B04 | Compatible |
| s2cloudless | Official required set: B01, B02, B04, B05, B08, B8A, B09, B10, B11, B12 (or all 13) | **B10 scale-factor caveat — verify values in Task 1.4 before relying on it** |

## 12. Dataset limitations — verified vs. concerns

**Verified limitations:**
- Patch-based sampling: spatial context is limited to patch footprints; adjacent patches from the same ROI share geography.
- Two patch sizes (512², 2048²) mixed in one release — preprocessing must handle both.
- Label noise acknowledged by the authors (IGARSS 2023 paper); thin cloud is the hardest class.
- Resampling of 20 m/60 m bands to 10 m introduces interpolation artefacts relative to native acquisition.
- Radiometric offset correction (PB 04.00) already applied by the repackaging; verify `radio_add_offset` handling in the loader.

**Research concerns (not dataset defects):**
- Geographic/temporal coverage skews toward the ROIs selected by the authors; global generalisation is not guaranteed.
- Class imbalance (thin cloud, shadow) expected but exact distribution **[UNVERIFIED]** until Task 1.4 inspection.
- Clear-sky "usefulness" is an ORBITRA assumption, not a dataset property.

## 13. Future access and handling plan — planned

- Access via `huggingface_hub.snapshot_download` + TACO reader on **cloud compute** (Colab/Kaggle); the dataset (~34.5 GB for the TACO repo) will not be downloaded to the local laptop.
- `data/raw/` and `data/processed/` are git-ignored; only small `data/samples/` examples may be committed.
- Loader must: select `label_type == high` samples, assert label values ∈ {0,1,2,3}, apply per-record `radio_add_offset`, respect official splits, and mask zero-padded borders.

### 13.1 Reader implementation status (Task 1.3)

- **Reader:** `taco-eo` 0.17.0 from PyPI — prebuilt wheels include the native reader, so **no C++23/CMake/Ninja/libcurl/OpenSSL build is required** on Windows or Linux. (The source-build route `pip install -e "taco/python[ml]"` from the TACO repo requires those system tools and is only needed for unreleased features.)
- **Wrapper:** `src/data/taco_dataset.py` — `TacoCloudDataset` exposes `sources`, `structure`, `metadata()`, `split_column()`, `splits()` and `sample_locations()` over `taco.open_dataset`, with `DatasetAccessError` handling for missing/invalid sources.
- **Config:** `configs/dataset.yaml` records the HF identifier, expected structural leaves (`s2`, `cloud`) and split/class definitions; `source` is `null` until a local/cloud snapshot exists.
- **Verification:** `tests/test_taco_dataset.py` builds a synthetic TACO fixture with `taco.open_writer` and verifies open/metadata/split/error paths — **4 tests pass**. Real CloudSEN12+ validation is deferred to Task 1.4+ on cloud compute.
- **Note:** `taco.ml.Dataset`/`plot_sample` from the HF card exist only on the TACO repo's main branch (`[ml]` extra), not in the released `taco-eo` wheel; ORBITRA uses the stable `taco.open_dataset`/`taco.read` API instead.

## 14. Authoritative references

- Aybar, C., et al. *CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow detection in Sentinel-2.* Data in Brief 56:110852, 2024. DOI: 10.1016/j.dib.2024.110852
- Aybar, C., et al. *CloudSEN12, a global dataset for semantic understanding of cloud and cloud shadow in Sentinel-2.* Scientific Data 9:782, 2022. DOI: 10.1038/s41597-022-01878-2
- Aybar, C., et al. *Lessons Learned From CloudSEN12 Dataset: Identifying Incorrect Annotations in Cloud Semantic Segmentation Datasets.* IGARSS 2023. DOI: 10.1109/IGARSS52108.2023.10282381
- Dataset card: <https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco>
- TACO distribution card: <https://huggingface.co/datasets/tacofoundation/cloudsen12>
- TACO specification: <https://asterisk.coop/taco/spec/>
- s2cloudless: <https://github.com/sentinel-hub/sentinel2-cloud-detector>
