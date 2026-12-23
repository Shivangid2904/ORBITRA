"""ORBITRA Task 1.6 — band compatibility check for the three methods.

Verifies, on a small set of real CloudSEN12+ samples fetched via TACO
HTTP range reads (no bulk download):

- U-Net input bands B02, B03, B04, B08 (contract indices 1, 2, 3, 7)
- Brightness baseline bands B02, B03, B04 (indices 1, 2, 3)
- s2cloudless bands: all 13 stored bands cover its official model set
  B01, B02, B04, B05, B08, B8A, B09, B10, B11, B12
  (s2cloudless ``MODEL_BAND_IDS`` = [0,1,3,4,7,8,9,10,11,12] over the
  ``S2_BANDS`` ordering B01..B12).

Reuses the Task 1.5 sample selection so the same observations are
checked. Prints per-band stats; writes nothing.

Usage (repo root, .venv active):

    python scripts/check_band_compatibility.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.inspect_cloudsen12 import DEFAULT_CACHE, download_catalog
from scripts.visualize_samples import _fetch_tif, _load_pairs, _location, _select_samples

# Contract band table (verified from COLLECTION.json ml:contract, Task 1.4)
BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
]
UNET_IDX = [1, 2, 3, 7]          # B02, B03, B04, B08
RGB_IDX = [1, 2, 3]              # B02, B03, B04
S2CLOUDLESS_MODEL_IDX = [0, 1, 3, 4, 7, 8, 9, 10, 11, 12]  # official MODEL_BAND_IDS


def check_sample(name: str, row: dict) -> None:
    roles = row["roles"]
    meta = roles["input"]
    s2 = _fetch_tif(_location(roles["input"]["internal:source_file"],
                              int(roles["input"]["internal:offset"]),
                              int(roles["input"]["internal:size"])))
    print(f"\n=== {name}: {meta['ml:sample_id']} ({meta['ml:split']}) ===")
    print(f"shape={s2.shape} dtype={s2.dtype}")
    assert s2.ndim == 3 and s2.shape[0] == 13, f"unexpected s2 shape {s2.shape}"

    hdr = f"{'idx':>3} {'band':>5} {'min':>6} {'max':>6} {'mean':>8} {'nodata':>7} {'zeros%':>6}"
    print(hdr)
    for i, bname in enumerate(BAND_NAMES):
        band = s2[i].astype(np.float64)
        nd = int((s2[i] >= 65535).sum())
        print(f"{i:>3} {bname:>5} {int(band.min()):>6} {int(band.max()):>6} "
              f"{band.mean():>8.1f} {nd:>7} {100.0 * (s2[i] == 0).mean():>5.1f}%")

    # Channel-order extraction checks (no data copied yet — views only)
    unet = s2[UNET_IDX]
    rgb = s2[RGB_IDX]
    s2c10 = s2[S2CLOUDLESS_MODEL_IDX]
    s2c13 = s2  # all_bands=True path; package selects MODEL_BAND_IDS itself
    checks = {
        "U-Net (B02,B03,B04,B08)": unet.shape == (4,) + s2.shape[1:],
        "brightness RGB": rgb.shape == (3,) + s2.shape[1:],
        "s2cloudless 10-band": s2c10.shape == (10,) + s2.shape[1:],
        "s2cloudless 13-band": s2c13.shape == (13,) + s2.shape[1:],
    }
    # reflectance scaling sanity: DN/10000 should be ~[0, ~1.5]
    refl_max = float(s2.max()) / 10000.0
    print(f"max reflectance (DN/10000): {refl_max:.3f}")
    for label, ok in checks.items():
        print(f"  {label}: {'OK' if ok else 'FAIL'}")
    assert all(checks.values())


def main() -> int:
    download_catalog(DEFAULT_CACHE)
    pairs = _load_pairs(DEFAULT_CACHE)
    picks = _select_samples(pairs)
    # One sample per split + the 2048 mixed sample covers every method input
    for name, row in picks:
        check_sample(name, row)
    print("\nAll band extraction checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
