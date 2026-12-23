"""ORBITRA Task 1.5 — image-mask visual inspection figures.

Fetches a small, diverse set of CloudSEN12+ samples via TACO HTTP range
reads (no bulk download) and renders RGB / false-colour / mask / overlay
panels for manual alignment and quality inspection.

Outputs PNGs to ``data/processed/viz/`` (git-ignored).

Usage (repo root, .venv active):

    python scripts/visualize_samples.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# Allow `python scripts/visualize_samples.py` as well as `python -m scripts.visualize_samples`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import tifffile

from scripts.inspect_cloudsen12 import DEFAULT_CACHE, PART_URLS, download_catalog

OUT_DIR = Path("data/processed/viz")

# Band indices within the 13-band tensor (verified order in DATASET_DOCUMENTATION.md)
B02, B03, B04, B08 = 1, 2, 3, 7

# Four-class mask palette (BGR-like RGB tuples for display)
CLASS_COLORS = {
    0: (0.85, 0.85, 0.85),   # Clear — light grey
    1: (1.00, 1.00, 1.00),   # Thick Cloud — white
    2: (0.20, 0.60, 1.00),   # Thin Cloud — blue
    3: (0.45, 0.20, 0.55),   # Cloud Shadow — purple
}
CLASS_NAMES = {0: "Clear", 1: "Thick Cloud", 2: "Thin Cloud", 3: "Cloud Shadow"}


def _location(part: str, offset: int, size: int) -> str:
    return f"/vsisubfile/{offset}_{size},/vsicurl/{PART_URLS[part]}"


def _fetch_tif(location: str) -> np.ndarray:
    import taco

    data = taco.read_bytes(location)
    return tifffile.imread(io.BytesIO(data))


def _load_pairs(cache: Path):
    """Return {sample_key: {role: child_row}} joined with sample metadata."""
    samples = pq.read_table(cache / "sample.parquet").to_pandas()
    children = pq.read_table(cache / "children.parquet").to_pandas()
    sp = samples.reset_index().rename(columns={"index": "row"})
    sp["ord"] = sp.groupby("internal:source_file").cumcount()
    meta_cols = [
        "internal:source_file", "ord", "ml:split", "ml:sample_id", "ml:roi_id",
        "ml:clear_percentage", "ml:thick_percentage", "ml:thin_percentage",
        "ml:cloud_shadow_percentage", "ml:datetime",
    ]
    child_meta = children.merge(
        sp[meta_cols],
        left_on=["internal:source_file", "internal:parent_id"],
        right_on=["internal:source_file", "ord"],
    )
    pairs = {}
    for (_, _), grp in child_meta.groupby(["internal:source_file", "internal:parent_id"]):
        roles = dict(zip(grp["ml:role"], grp.to_dict("records")))
        if "input" in roles and "target" in roles:
            key = (roles["input"]["internal:source_file"], int(roles["input"]["internal:parent_id"]))
            pairs[key] = roles
    return pairs


def _select_samples(pairs) -> list[tuple[str, tuple]]:
    """Pick diverse samples: low/high clear per split + one mixed 2048."""
    import pandas as pd

    rows = []
    for (part, parent), roles in pairs.items():
        meta = roles["input"]
        shape = str(meta["ml:tensor_shape"])
        rows.append({
            "part": part, "parent": parent, "roles": roles,
            "split": meta["ml:split"], "sample_id": meta["ml:sample_id"],
            "clear": meta["ml:clear_percentage"], "thin": meta["ml:thin_percentage"],
            "thick": meta["ml:thick_percentage"], "shadow": meta["ml:cloud_shadow_percentage"],
            "shape": shape,
        })
    df = pd.DataFrame(rows)
    # ml:clear_percentage uses -1 as a sentinel on 21 samples — exclude it
    df["clear"] = df["clear"].where(df["clear"] >= 0)

    picks = []
    for split in ("train", "validation", "test"):
        sub = df[(df["split"] == split) & df["shape"].str.contains("512")].copy()
        # "cloudy" = low clear cover; among candidates prefer the sample
        # covering the most cloud classes (thick/thin/shadow all > 0)
        cloudy_pool = sub[sub["clear"] <= sub["clear"].quantile(0.25)]
        if cloudy_pool.empty:
            cloudy_pool = sub.nsmallest(25, "clear")
        cloudy_pool = cloudy_pool.copy()
        cloudy_pool["nclass"] = (cloudy_pool[["thick", "thin", "shadow"]] > 0).sum(axis=1)
        cloudy_pool["score"] = cloudy_pool["nclass"] * 1000 - cloudy_pool["clear"]
        cloudy = cloudy_pool.nlargest(1, "score").iloc[0]
        clear = sub.nlargest(1, "clear").iloc[0]
        picks += [(f"{split}-cloudy", cloudy), (f"{split}-clear", clear)]

    big = df[df["shape"].str.contains("2048")].copy()
    big["abs_dev"] = (big["clear"] - 50).abs()
    mixed = big.nsmallest(1, "abs_dev").iloc[0]
    picks.append(("mixed-2048", mixed))
    return picks


def _stretch(rgb: np.ndarray) -> np.ndarray:
    """DN -> reflectance -> percentile stretch to [0,1] for display.

    DN = 10000 x TOA reflectance. Pixels at the contract nodata value
    (65535) are set to NaN before stretching and rendered black; their
    count is reported separately by the caller — they are NOT silently
    dropped from the statistics printed per sample.
    """
    refl = np.where(rgb >= 65535, np.nan, rgb.astype(np.float32) * 0.0001)
    lo, hi = np.nanpercentile(refl, (2, 98))
    out = np.clip((refl - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.nan_to_num(out, nan=0.0)


def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape + (3,), dtype=np.float32)
    for cls, color in CLASS_COLORS.items():
        out[mask == cls] = color
    return out


def _overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = _mask_rgb(mask)
    # Only overlay labelled non-clear classes; 255 is the contract
    # ignore_index and must not be treated as a class.
    non_clear = (mask != 0) & (mask != 255)
    blended = rgb.copy()
    blended[non_clear] = (1 - alpha) * rgb[non_clear] + alpha * overlay[non_clear]
    return blended


def _report_class_stats(s2: np.ndarray, m: np.ndarray) -> None:
    """Per-class mean DN of the visualised bands — alignment sanity check.

    Expectation (not a performance claim): thick cloud bright in visible
    and NIR, cloud shadow dark, thin cloud bright-visible but weaker NIR.
    """
    bands = {"B02": s2[B02], "B03": s2[B03], "B04": s2[B04], "B08": s2[B08]}
    for cls in sorted(int(u) for u in np.unique(m)):
        sel = m == cls
        means = " ".join(f"{k}={float(v[sel].mean()):.0f}" for k, v in bands.items())
        print(f"    class {cls} ({CLASS_NAMES.get(cls, 'ignore')}): n={int(sel.sum()):,} {means}")


def _figure(sample_name: str, meta: dict, s2: np.ndarray, mask: np.ndarray, out: Path) -> None:
    rgb = np.transpose(_stretch(np.stack([s2[B04], s2[B03], s2[B02]])), (1, 2, 0))  # R,G,B = B04,B03,B02
    fc = np.transpose(_stretch(np.stack([s2[B08], s2[B04], s2[B03]])), (1, 2, 0))    # NIR-R-G false colour
    m = mask[0] if mask.ndim == 3 else mask

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    panels = [
        (rgb, "RGB (B04-B03-B02)"),
        (fc, "False colour (B08-B04-B03)"),
        (_mask_rgb(m), "Segmentation mask"),
        (_overlay(rgb, m), "Mask overlay on RGB"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    uniq, counts = np.unique(m, return_counts=True)
    hist = ", ".join(f"{CLASS_NAMES.get(int(u), u)} {c}" for u, c in zip(uniq, counts))
    fig.suptitle(
        f"{sample_name} — {meta['ml:sample_id']} | split={meta['ml:split']} | "
        f"{meta['ml:datetime']} | shape={m.shape} | px: {hist}",
        fontsize=9,
    )

    # Colour legend for the mask panel
    from matplotlib.patches import Patch

    legend = [Patch(facecolor=CLASS_COLORS[c], label=CLASS_NAMES[c]) for c in sorted(CLASS_COLORS)]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main() -> int:
    import taco  # noqa: F401  (ensures reader import works)

    download_catalog(DEFAULT_CACHE)
    pairs = _load_pairs(DEFAULT_CACHE)
    picks = _select_samples(pairs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Rendering {len(picks)} samples -> {OUT_DIR}")
    for name, row in picks:
        roles = row["roles"]
        meta = roles["input"]
        print(f"{name}: {meta['ml:sample_id']} ({meta['ml:split']}, clear={meta['ml:clear_percentage']}%)")
        s2 = _fetch_tif(_location(roles["input"]["internal:source_file"],
                                  int(roles["input"]["internal:offset"]),
                                  int(roles["input"]["internal:size"])))
        mask = _fetch_tif(_location(roles["target"]["internal:source_file"],
                                    int(roles["target"]["internal:offset"]),
                                    int(roles["target"]["internal:size"])))
        if s2.shape[1:] != mask.shape[-2:]:
            raise ValueError(f"shape mismatch s2={s2.shape} mask={mask.shape}")

        # Quality checks: report nodata and unexpected values, never silent
        nodata_px = int((s2 >= 65535).sum())
        valid_mask = {0, 1, 2, 3}
        mask_uniq = sorted(int(u) for u in np.unique(mask))
        unexpected = sorted(set(mask_uniq) - valid_mask - {255})
        print(
            f"  s2 shape={s2.shape} dtype={s2.dtype} nodata_px={nodata_px} "
            f"min={int(s2.min())} max={int(s2.max())} | "
            f"mask shape={mask.shape} dtype={mask.dtype} values={mask_uniq}"
            + (f" UNEXPECTED_MASK_VALUES={unexpected}" if unexpected else "")
            + (" HAS_IGNORE_255" if 255 in mask_uniq else "")
        )
        _report_class_stats(s2, mask[0] if mask.ndim == 3 else mask)
        _figure(name, meta, s2, mask, OUT_DIR / f"{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
