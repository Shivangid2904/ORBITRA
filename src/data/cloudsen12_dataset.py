"""PyTorch Dataset for CloudSEN12+ via the TACO catalog (Task 2.2).

Reads the ``.tacocat`` parquet catalog directly — NOT ``taco.open_dataset``
(known ``dataset_version`` incompatibility, see DATASET_DOCUMENTATION §13).

Two payload sources are supported:

- ``source="hf"`` (default): HTTP range reads through GDAL
  ``/vsisubfile/offset_size,/vsicurl/<part-url>`` — no bulk download.
- ``source="local"``: a local TACO snapshot (e.g. Hugging Face
  ``snapshot_download``) containing the two ``cloudsen12plus-l1c-high.*.zip``
  part files; ``snapshot_root`` must point at that directory. Entries are
  read with ``/vsisubfile/offset_size,<local path>``.

Splits are preserved exactly: train 9,175 / validation 612 / test 1,060.
The test split is never used for training or model selection.

Crops (approved O5-adjacent decision, DECISION_LOG):
- 512x512 samples are returned whole (bottom/right padding is masked by
  ``valid_pixel_mask`` downstream and excluded via label 255).
- 2048x2048 samples yield random 512x512 crops during training, drawn
  uniformly inside the valid (unpadded) region so every crop contains
  valid pixels. Evaluation uses a deterministic centre crop of the valid
  region. Image and mask always share crop coordinates.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .preprocessing import (
    prepare_unet,
    training_labels,
    valid_pixel_mask,
)

HF_BASE = (
    "https://huggingface.co/datasets/"
    "isp-uv-es/cloudsen12plus-l1c-high-taco/resolve/main"
)
PART_URLS = {
    "cloudsen12plus-l1c-high.0000.zip": f"{HF_BASE}/cloudsen12plus-l1c-high.0000.zip",
    "cloudsen12plus-l1c-high.0001.zip": f"{HF_BASE}/cloudsen12plus-l1c-high.0001.zip",
}
DEFAULT_CACHE = Path("data/raw/cloudsen12plus-l1c-high/.tacocat")
SPLITS = ("train", "validation", "test")
EXPECTED_SPLIT_SIZES = {"train": 9175, "validation": 612, "test": 1060}


def download_catalog(cache: Path = DEFAULT_CACHE) -> None:
    """Fetch the three small .tacocat files if absent (metadata only)."""
    import urllib.request

    cache.mkdir(parents=True, exist_ok=True)
    for name in ("COLLECTION.json", "children.parquet", "sample.parquet"):
        target = cache / name
        if target.exists() and target.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(f"{HF_BASE}/.tacocat/{name}", target)


def _tensor_hw(shape_str: str) -> tuple[int, int]:
    """Parse ``ml:tensor_shape`` like ``'[  1 512 512]'`` -> (512, 512)."""
    parts = [int(x) for x in str(shape_str).strip("[]").split()]
    if len(parts) != 3:
        raise ValueError(f"unexpected tensor_shape {shape_str!r}")
    return parts[1], parts[2]


def load_catalog_entries(cache: Path) -> list[dict]:
    """Join children.parquet to sample.parquet; one entry per sample.

    Returns a deterministically ordered list (sorted by part file then
    parent ordinal) of dicts::

        {split, sample_id, input: {source_file, offset, size},
         target: {...}, shape_hw: (H, W)}
    """
    samples = pq.read_table(cache / "sample.parquet").to_pandas()
    children = pq.read_table(cache / "children.parquet").to_pandas()

    sp = samples.reset_index().rename(columns={"index": "row"})
    sp["ord"] = sp.groupby("internal:source_file").cumcount()
    meta_cols = ["internal:source_file", "ord", "ml:split", "ml:sample_id"]

    child_meta = children.merge(
        sp[meta_cols],
        left_on=["internal:source_file", "internal:parent_id"],
        right_on=["internal:source_file", "ord"],
    )

    entries: dict[tuple, dict] = {}
    # Column names contain ':' so itertuples is awkward — iterate records.
    for rec in child_meta.to_dict("records"):
        key = (rec["internal:source_file"], int(rec["internal:parent_id"]))
        e = entries.setdefault(key, {
            "split": rec["ml:split"],
            "sample_id": rec["ml:sample_id"],
            "input": None, "target": None,
        })
        role = rec["ml:role"]
        payload = {
            "source_file": rec["internal:source_file"],
            "offset": int(rec["internal:offset"]),
            "size": int(rec["internal:size"]),
        }
        if role == "input":
            e["input"] = payload
            e["shape_hw"] = _tensor_hw(rec["ml:tensor_shape"])
        elif role == "target":
            e["target"] = payload

    out = [e for e in entries.values() if e["input"] and e["target"]]
    out.sort(key=lambda e: (e["input"]["source_file"], e["sample_id"]))
    return out


def _read_tif(location: str) -> np.ndarray:
    """Fetch/decode a TACO GeoTIFF payload via GDAL VSI + tifffile."""
    import taco
    import tifffile

    data = taco.read_bytes(location)
    return tifffile.imread(io.BytesIO(data))


class CloudSEN12Dataset(Dataset):
    """CloudSEN12+ dataset for one official split.

    Parameters
    ----------
    split:
        ``"train"``, ``"validation"`` or ``"test"``.
    cache_dir:
        Directory containing the ``.tacocat`` parquet catalog.
    source:
        ``"hf"`` for HTTP range reads, ``"local"`` for a snapshot dir.
    snapshot_root:
        Required when ``source="local"`` — directory holding the two
        ``cloudsen12plus-l1c-high.*.zip`` part files.
    mean, std:
        Optional per-channel normalisation ``(4,)`` arrays applied after
        reflectance conversion (channel order B02,B03,B04,B08).
    crop_size:
        Spatial crop for 2048x2048 samples (512 by default). Samples
        already <= crop_size are returned whole.
    train_crops:
        True -> random crops inside the valid region (training).
        False -> deterministic centre crop of the valid region
        (validation/test; reproducible evaluation).
    augment:
        Optional callable ``(image, mask, rng) -> (image, mask)`` applied
        after cropping and normalisation. Use ``augment.random_geometric_aug``
        for the approved policy; ``None`` disables.
    seed:
        Base seed; per-sample RNG is ``default_rng(seed + index)`` so
        results are order-independent and reproducible.
    entries:
        Optional pre-built entry list (tests / custom subsets).
    fetch:
        Optional callable ``location_str -> ndarray`` overriding the
        default TACO range-read decoder (tests inject synthetic data).
    """

    def __init__(
        self,
        split: str,
        cache_dir: Path | str = DEFAULT_CACHE,
        *,
        source: str = "hf",
        snapshot_root: Path | str | None = None,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        crop_size: int = 512,
        train_crops: bool = True,
        augment=None,
        seed: int = 42,
        entries: list[dict] | None = None,
        fetch=None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if source not in ("hf", "local"):
            raise ValueError("source must be 'hf' or 'local'")
        if source == "local" and snapshot_root is None:
            raise ValueError("snapshot_root is required when source='local'")
        if (mean is None) != (std is None):
            raise ValueError("mean and std must be provided together")

        self.split = split
        self.source = source
        self.snapshot_root = Path(snapshot_root) if snapshot_root else None
        self.crop_size = crop_size
        self.train_crops = train_crops
        self.augment = augment
        self.seed = int(seed)
        self._fetch = fetch or _read_tif

        self.mean = np.asarray(mean, dtype=np.float32).reshape(4) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32).reshape(4) if std is not None else None
        if self.std is not None and np.any(self.std == 0):
            raise ValueError("std contains zeros")

        if entries is None:
            download_catalog(Path(cache_dir))
            all_entries = load_catalog_entries(Path(cache_dir))
        else:
            all_entries = entries
        self.entries = [e for e in all_entries if e["split"] == split]
        self.entries.sort(key=lambda e: (e["input"]["source_file"], e["sample_id"]))

    def __len__(self) -> int:
        return len(self.entries)

    # -- payload access -------------------------------------------------

    def _location(self, part: str, offset: int, size: int) -> str:
        if self.source == "local":
            return f"/vsisubfile/{offset}_{size},{self.snapshot_root / part}"
        return f"/vsisubfile/{offset}_{size},/vsicurl/{PART_URLS.get(part, part)}"

    # -- cropping --------------------------------------------------------

    @staticmethod
    def _valid_extent(image: np.ndarray) -> tuple[int, int]:
        """(valid_h, valid_w) = image size minus detected padding."""
        from .preprocessing import detect_padding

        top, bottom, left, right = detect_padding(image)
        return image.shape[-2] - top - bottom, image.shape[-1] - left - right

    def _crop_window(self, h: int, w: int, valid_hw: tuple[int, int],
                     idx: int) -> tuple[slice, slice]:
        vh, vw = valid_hw
        cs = self.crop_size
        if h <= cs and w <= cs:
            return slice(0, h), slice(0, w)
        if self.train_crops:
            rng = np.random.default_rng(self.seed * 1_000_003 + idx)
            max_y = max(vh - cs, 0)
            max_x = max(vw - cs, 0)
            y0 = int(rng.integers(0, max_y + 1)) if max_y else 0
            x0 = int(rng.integers(0, max_x + 1)) if max_x else 0
        else:
            # deterministic centre crop of the valid region
            y0 = max((vh - cs) // 2, 0)
            x0 = max((vw - cs) // 2, 0)
        return slice(y0, min(y0 + cs, h)), slice(x0, min(x0 + cs, w))

    # -- dataset protocol -----------------------------------------------

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        inp, tgt = e["input"], e["target"]

        s2 = self._fetch(self._location(inp["source_file"], inp["offset"], inp["size"]))
        lbl = self._fetch(self._location(tgt["source_file"], tgt["offset"], tgt["size"]))
        s2 = np.asarray(s2)
        lbl = np.asarray(lbl)

        image = prepare_unet(s2)                    # (4,H,W) float32 reflectance
        mask = lbl[0] if lbl.ndim == 3 else lbl     # (H,W) uint8
        h, w = image.shape[-2:]

        # crop image+mask identically; crops lie inside the valid region
        valid_hw = self._valid_extent(image)
        ys, xs = self._crop_window(h, w, valid_hw, idx)
        image = image[:, ys, xs]
        mask = mask[ys, xs]

        # normalise per channel (B02,B03,B04,B08 order)
        if self.mean is not None:
            image = (image - self.mean[:, None, None]) / self.std[:, None, None]

        # ignore-index label map (padding/nodata -> 255)
        valid = valid_pixel_mask(s2)
        valid = valid[ys, xs]
        labels = training_labels(mask, valid).astype(np.int64)

        if self.augment is not None:
            rng = np.random.default_rng(self.seed * 7_919 + idx)
            image, labels = self.augment(image, labels, rng)

        return torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(labels)
