"""ORBITRA Task 2.2 — training-split normalisation statistics (O5).

Computes global per-channel mean/std for channels B02,B03,B04,B08 using
ONLY valid pixels (padding + nodata excluded) from the TRAIN split.

Approved policy (DECISION_LOG):
- Full train split if feasible; otherwise a fixed documented subset of
  1,000 samples taken as the FIRST 1,000 entries in deterministic
  catalog order (sorted by part file, then sample_id).
- Accumulation in float64 sum / sum-of-squares (numerically stable for
  ~1e9 pixels).
- Output: configs/normalization.json with mean, std, channel names,
  dataset identity, split, sample count and method.

Usage:
    python scripts/compute_normalization.py                 # full train split
    python scripts/compute_normalization.py --max-samples 1000
    python scripts/compute_normalization.py --source local --snapshot-root /path/to/snapshot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.data.cloudsen12_dataset import (
    DEFAULT_CACHE,
    CloudSEN12Dataset,
    download_catalog,
    load_catalog_entries,
)
from src.data.preprocessing import detect_padding, extract_bands, valid_pixel_mask

CHANNEL_NAMES = ["B02", "B03", "B04", "B08"]
BAND_INDICES = [1, 2, 3, 7]
DATASET_ID = "isp-uv-es/cloudsen12plus-l1c-high-taco"


def _fetch_with_retry(fetch, location: str, attempts: int = 3,
                      backoff_s: float = 5.0):
    """Retry transient network failures on TACO range reads."""
    import time as _t
    last = None
    for a in range(attempts):
        try:
            return fetch(location)
        except Exception as exc:
            last = exc
            if a < attempts - 1:
                _t.sleep(backoff_s * (a + 1))
    raise last


def _stats_dict(total, total_sq, count, n_samples, n_skipped,
                max_samples, skip, partial: bool) -> dict:
    count_safe = np.where(count > 0, count, np.nan)
    mean = total / count_safe
    var = total_sq / count_safe - mean ** 2
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    subset_method = (
        "full train split" if max_samples is None else "first-N deterministic subset"
    )
    return {
        "dataset": DATASET_ID,
        "split": "train",
        "channels": CHANNEL_NAMES,
        "band_indices": BAND_INDICES,
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "sum": [float(x) for x in total],
        "sumsq": [float(x) for x in total_sq],
        "pixel_count": [int(x) for x in count],
        "samples_used": int(n_samples - n_skipped),
        "samples_skipped": int(n_skipped),
        "skip": int(skip),
        "max_samples_requested": max_samples,
        "status": "partial" if partial else "complete",
        "method": (
            "global per-channel mean/std over valid pixels only "
            "(padding + nodata excluded); float64 sum/sumsq accumulation; "
            f"{subset_method}"
        ),
    }


def compute_stats(cache_dir: Path, max_samples: int | None,
                  source: str = "hf", snapshot_root: Path | None = None,
                  skip: int = 0, checkpoint_path: Path | None = None) -> dict:
    """Accumulate per-channel sum/sumsq over valid train pixels.

    ``skip`` drops that many leading deterministic train entries (resume
    support). If ``checkpoint_path`` is given, partial accumulators are
    written there every 100 samples so progress survives interruption.
    """
    download_catalog(cache_dir)
    entries = load_catalog_entries(cache_dir)
    train_entries = [e for e in entries if e["split"] == "train"]
    train_entries.sort(key=lambda e: (e["input"]["source_file"], e["sample_id"]))
    train_entries = train_entries[skip:]
    if max_samples is not None:
        train_entries = train_entries[:max_samples]
    print(f"train entries selected: {len(train_entries)} (skip={skip})")

    ds = CloudSEN12Dataset(
        "train", cache_dir=cache_dir, source=source,
        snapshot_root=snapshot_root, entries=train_entries,
    )

    n = 4
    total = np.zeros(n, dtype=np.float64)
    total_sq = np.zeros(n, dtype=np.float64)
    count = np.zeros(n, dtype=np.float64)
    t0 = time.time()
    skipped = 0

    for i, e in enumerate(ds.entries):
        try:
            inp, tgt = e["input"], e["target"]
            s2 = _fetch_with_retry(
                ds._fetch, ds._location(inp["source_file"], inp["offset"], inp["size"]))
            s2 = np.asarray(s2)
            image = extract_bands(s2, BAND_INDICES)      # (4,H,W) reflectance
            valid = valid_pixel_mask(s2)
            # restrict to valid region only (padding already excluded, but
            # also guard against nodata inside the valid extent)
            top, bottom, left, right = detect_padding(s2)
            h, w = s2.shape[-2], s2.shape[-1]
            image = image[:, top:h - bottom, left:w - right]
            valid = valid[top:h - bottom, left:w - right]
            if not valid.any():
                skipped += 1
                continue
            for c in range(n):
                px = image[c][valid].astype(np.float64)
                total[c] += px.sum()
                total_sq[c] += np.square(px).sum()
                count[c] += px.size
        except Exception as exc:  # keep going; record failures
            skipped += 1
            print(f"  [{i}] {e['sample_id']}: {exc}", file=sys.stderr)
        done = i + 1
        if done % 100 == 0 or done == len(ds.entries):
            rate = done / max(time.time() - t0, 1e-9)
            print(f"  {done}/{len(ds.entries)} samples, {rate:.2f} samples/s, skipped={skipped}")
            if checkpoint_path is not None:
                partial = _stats_dict(total, total_sq, count, done, skipped,
                                      max_samples, skip, partial=True)
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_text(json.dumps(partial, indent=2) + "\n")

    return _stats_dict(total, total_sq, count, len(ds.entries), skipped,
                       max_samples, skip, partial=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--max-samples", type=int, default=None,
                   help="limit to first N deterministic train entries "
                        "(after --skip)")
    p.add_argument("--skip", type=int, default=0,
                   help="skip this many leading deterministic train entries "
                        "(resume support)")
    p.add_argument("--source", choices=["hf", "local"], default="hf")
    p.add_argument("--snapshot-root", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("configs/normalization.json"))
    args = p.parse_args()

    stats = compute_stats(args.cache, args.max_samples, args.source,
                          args.snapshot_root, skip=args.skip,
                          checkpoint_path=args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"\nwrote {args.output}")
    print("mean:", stats["mean"])
    print("std :", stats["std"])
    print("pixels per channel:", stats["pixel_count"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
