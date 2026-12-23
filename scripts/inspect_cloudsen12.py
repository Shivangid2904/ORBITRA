"""ORBITRA Task 1.4 — CloudSEN12+ dataset inspection script.

Inspects the TACO distribution ``isp-uv-es/cloudsen12plus-l1c-high-taco``
WITHOUT downloading the full ~34.5 GB dataset:

1. Downloads only the small ``.tacocat`` metadata catalog (~1.1 MB).
2. Uses TACO ``/vsisubfile/offset_size,/vsicurl/url`` range reads to fetch
   individual GeoTIFF entries (a few KB) straight from Hugging Face.
3. Decodes them with ``tifffile`` (GeoTIFFs are zstd-compressed; requires
   ``imagecodecs`` or ``compression.zstd``).

Usage (from repo root, inside .venv):

    python scripts/inspect_cloudsen12.py            # metadata summary
    python scripts/inspect_cloudsen12.py --pixels   # also fetch sample rasters

Known limitation: ``taco-eo`` 0.17.0 ``open_dataset`` rejects this
dataset's COLLECTION.json (``dataset_version`` field). This script reads
the ``.tacocat`` parquet files directly for metadata and uses
``taco.read_bytes`` only for payload range reads.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

HF_BASE = (
    "https://huggingface.co/datasets/"
    "isp-uv-es/cloudsen12plus-l1c-high-taco/resolve/main"
)
PART_URLS = {
    "cloudsen12plus-l1c-high.0000.zip": f"{HF_BASE}/cloudsen12plus-l1c-high.0000.zip",
    "cloudsen12plus-l1c-high.0001.zip": f"{HF_BASE}/cloudsen12plus-l1c-high.0001.zip",
}
DEFAULT_CACHE = Path("data/raw/cloudsen12plus-l1c-high/.tacocat")


def download_catalog(cache: Path) -> None:
    """Fetch the three small .tacocat files if not already present."""
    import urllib.request

    cache.mkdir(parents=True, exist_ok=True)
    for name in ("COLLECTION.json", "children.parquet", "sample.parquet"):
        target = cache / name
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"{HF_BASE}/.tacocat/{name}"
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(url, target)


def inspect_metadata(cache: Path) -> None:
    samples = pq.read_table(cache / "sample.parquet").to_pandas()
    children = pq.read_table(cache / "children.parquet").to_pandas()

    print(f"\n=== METADATA ===")
    print(f"samples: {len(samples)}  children rows: {len(children)}")
    print(f"splits (ml:split): {samples['ml:split'].value_counts().to_dict()}")
    print(f"release_split uniq: {sorted(samples['ml:release_split'].unique())}")
    print(f"label_type uniq: {samples['ml:label_type'].unique().tolist()}")
    print(f"radio_add_offset: {samples['ml:radio_add_offset'].value_counts().to_dict()}")
    print(f"unique ROIs: {samples['ml:roi_id'].nunique()}")
    print(f"datetime range: {samples['ml:datetime'].min()} -> {samples['ml:datetime'].max()}")

    targets = children[children["ml:role"] == "target"]
    inputs = children[children["ml:role"] == "input"]
    print(f"\ninput tensor_shape counts: {inputs['ml:tensor_shape'].astype(str).value_counts().to_dict()}")
    print(f"target tensor_shape counts: {targets['ml:tensor_shape'].astype(str).value_counts().to_dict()}")
    print(f"resolution_m values: {sorted(children['ml:resolution_m'].dropna().unique().tolist())}")

    # Map children -> sample split via (source_file, parent ordinal)
    sp = samples.reset_index().rename(columns={"index": "row"})
    sp["ord"] = sp.groupby("internal:source_file").cumcount()
    joined = targets.merge(
        sp[["internal:source_file", "ord", "ml:split"]],
        left_on=["internal:source_file", "internal:parent_id"],
        right_on=["internal:source_file", "ord"],
    )
    print(f"\nsplit counts via children join: {joined['ml:split'].value_counts().to_dict()}")


def fetch_pixels(cache: Path) -> None:
    """Fetch one label.tif per split + one 2048 label via HTTP range reads."""
    import taco
    import tifffile
    import numpy as np

    samples = pq.read_table(cache / "sample.parquet").to_pandas()
    children = pq.read_table(cache / "children.parquet").to_pandas()
    sp = samples.reset_index().rename(columns={"index": "row"})
    sp["ord"] = sp.groupby("internal:source_file").cumcount()
    targets = children[children["ml:role"] == "target"].merge(
        sp[["internal:source_file", "ord", "ml:split", "ml:sample_id"]],
        left_on=["internal:source_file", "internal:parent_id"],
        right_on=["internal:source_file", "ord"],
    )

    picks = []
    for split in ("train", "validation", "test"):
        row = targets[(targets["ml:split"] == split) & (targets["ml:tensor_shape"].astype(str) == "[  1 512 512]")].iloc[0]
        picks.append((f"{split}-512", row))
    row = targets[targets["internal:source_file"].str.endswith("0001.zip")].iloc[0]
    picks.append(("part1-2048", row))

    for name, row in picks:
        part = row["internal:source_file"]
        loc = f"/vsisubfile/{row['internal:offset']}_{row['internal:size']},/vsicurl/{PART_URLS[part]}"
        data = taco.read_bytes(loc)
        arr = tifffile.imread(__import__("io").BytesIO(data))
        uniq, counts = np.unique(arr, return_counts=True)
        print(
            f"{name}: sample={row['ml:sample_id']} shape={arr.shape} dtype={arr.dtype} "
            f"classes={dict(zip(uniq.tolist(), counts.tolist()))} bytes={len(data)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", action="store_true", help="also fetch and decode sample rasters")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()

    download_catalog(args.cache)
    inspect_metadata(args.cache)
    if args.pixels:
        fetch_pixels(args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
