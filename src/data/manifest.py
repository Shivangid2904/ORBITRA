"""Observation manifest loading and validation helpers (ORBITRA Phase 5).

Extracted from ``notebooks/ORBITRA_Research_Experiments.ipynb`` Cells [150]–[151]
(validation manifest) and Cells [173]–[174] (held-out test manifest).

Provides explicit schema validation and clean loading of official split
manifests without hard-coded Kaggle paths or notebook globals.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_MANIFEST_COLUMNS = (
    "sample_id",
    "payload_size_bytes",
    "valid_pixels",
    "gt_clear_pixels",
)


def _first_present(df: pd.DataFrame, candidates: tuple[str, ...], desc: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"missing {desc}; available columns: {list(df.columns)}")


def validate_manifest(
    df: pd.DataFrame,
    *,
    required_cols: tuple[str, ...] = REQUIRED_MANIFEST_COLUMNS,
) -> pd.DataFrame:
    """Validate uniqueness, non-nullness, and numeric bounds on a manifest."""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing required columns: {missing}")
    if df["sample_id"].duplicated().any():
        raise ValueError("manifest contains duplicate sample_id values")
    if df[list(required_cols)].isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"manifest contains missing values in columns: {bad}")
    if (df["payload_size_bytes"] <= 0).any():
        raise ValueError("manifest contains non-positive payload_size_bytes")
    if (df["valid_pixels"] < 0).any() or (df["gt_clear_pixels"] < 0).any():
        raise ValueError("manifest contains negative pixel counts")
    if (df["gt_clear_pixels"] > df["valid_pixels"]).any():
        raise ValueError("manifest has gt_clear_pixels > valid_pixels")
    return df


def load_validation_table(
    canonical_csv: Path | str,
    brightness_csv: Path | str,
    unet_csv: Path | str,
    s2cloudless_csv: Path | str,
    *,
    sample_parquet: Path | str | None = None,
) -> pd.DataFrame:
    """Load and merge the canonical validation split with all three predictors."""
    canon = pd.read_csv(canonical_csv)
    br = pd.read_csv(brightness_csv)
    un = pd.read_csv(unet_csv)
    s2 = pd.read_csv(s2cloudless_csv)

    canon_id = _first_present(canon, ("sample_id", "ml:sample_id"), "sample_id")
    canon_bytes = _first_present(canon, ("payload_size_bytes", "payload_bytes"), "payload_size_bytes")
    base = canon[[canon_id, canon_bytes, "acquisition_datetime"]].rename(
        columns={canon_id: "sample_id", canon_bytes: "payload_size_bytes"}
    ).copy()
    base["sample_id"] = base["sample_id"].astype(str)
    base = base.sort_values(["acquisition_datetime", "sample_id"], kind="mergesort").reset_index(drop=True)
    base["fifo_rank"] = range(len(base))

    un_pred = _first_present(un, ("unet_predicted_clear_pixels", "predicted_clear_pixels"), "U-Net prediction")
    br_pred = _first_present(br, ("predicted_clear_pixels", "brightness_predicted_clear_pixels"), "Brightness prediction")
    s2_pred = _first_present(s2, ("predicted_clear_pixels", "s2cloudless_predicted_clear_pixels"), "s2cloudless prediction")

    df = base.merge(
        br[["sample_id", br_pred]].rename(columns={br_pred: "brightness_clear_pixels"}),
        on="sample_id", how="inner", validate="one_to_one",
    ).merge(
        un[["sample_id", "valid_pixels", "gt_clear_pixels", un_pred]].rename(
            columns={un_pred: "unet_clear_pixels"}
        ),
        on="sample_id", how="inner", validate="one_to_one",
    ).merge(
        s2[["sample_id", s2_pred]].rename(columns={s2_pred: "s2cloudless_clear_pixels"}),
        on="sample_id", how="inner", validate="one_to_one",
    )

    if sample_parquet is not None:
        cat = pd.read_parquet(sample_parquet)
        roi = cat.loc[cat["ml:split"] == "validation", ["ml:sample_id", "ml:roi_id"]].rename(
            columns={"ml:sample_id": "sample_id", "ml:roi_id": "roi_id"}
        )
        df = df.merge(roi, on="sample_id", how="left", validate="one_to_one")

    return validate_manifest(df)


def load_test_table(
    manifest_csv: Path | str,
    audit_csv: Path | str,
    brightness_csv: Path | str,
    unet_csv: Path | str,
    s2cloudless_csv: Path | str,
) -> pd.DataFrame:
    """Load and merge the held-out test split manifest, audit, and predictions."""
    manifest = pd.read_csv(manifest_csv)
    audit = pd.read_csv(audit_csv)
    br = pd.read_csv(brightness_csv)
    un = pd.read_csv(unet_csv)
    s2 = pd.read_csv(s2cloudless_csv)

    m_id = _first_present(manifest, ("sample_id", "ml:sample_id"), "manifest sample_id")
    a_id = _first_present(audit, ("sample_id", "ml:sample_id"), "audit sample_id")
    a_bytes = _first_present(audit, ("payload_bytes", "payload_size_bytes"), "audit payload_bytes")

    cols = [m_id, "acquisition_datetime"]
    if "roi_id" in manifest.columns:
        cols.append("roi_id")
    elif "ml:roi_id" in manifest.columns:
        cols.append("ml:roi_id")
    base = manifest[cols].rename(columns={m_id: "sample_id", "ml:roi_id": "roi_id"}).copy()
    base["sample_id"] = base["sample_id"].astype(str)

    base = base.merge(
        audit[[a_id, a_bytes, "valid_pixels", "gt_clear_pixels"]].rename(
            columns={a_id: "sample_id", a_bytes: "payload_size_bytes"}
        ),
        on="sample_id", how="inner", validate="one_to_one",
    )
    base = base.sort_values(["acquisition_datetime", "sample_id"], kind="mergesort").reset_index(drop=True)
    base["fifo_rank"] = range(len(base))

    for out_col, pdf in (
        ("brightness_clear_pixels", br),
        ("s2cloudless_clear_pixels", s2),
        ("unet_clear_pixels", un),
    ):
        pcol = _first_present(
            pdf,
            ("predicted_clear_pixels", "unet_predicted_clear_pixels", "U-Net_predicted_clear_pixels", "Brightness_predicted_clear_pixels", "s2cloudless_predicted_clear_pixels"),
            f"{out_col} column",
        )
        base = base.merge(
            pdf[["sample_id", pcol]].rename(columns={pcol: out_col}),
            on="sample_id", how="inner", validate="one_to_one",
        )

    return validate_manifest(base)
