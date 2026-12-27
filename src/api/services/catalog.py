"""Observation catalog service backed by ``src.data.manifest``.

Design notes:
- Reuses ``load_validation_table`` and ``load_test_table`` directly so manifest
  parsing and validation are never duplicated.
- Loads each split once at application startup and serves filtered, sorted,
  paginated views in memory.
- Additional optional metadata (``height``, ``width``, ``source_archive``,
  ``source_offset``, ``source_split``, ``radio_add_offset``, and per-method
  prediction extras) are attached via verified one-to-one joins from raw
  source CSVs only when present — missing values remain ``None``.
- Ground-truth fields (``gt_clear_pixels``, ``invalid_pixels``, evaluation
  ``tp``/``fp``/``fn``) are **kept intact in the underlying research tables**
  but strictly excluded from all API response models constructed here.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.api.schemas.common import AllowedSortField, SortOrder, SplitName
from src.api.schemas.observation import (
    ObservationDetail,
    ObservationListItem,
    ObservationPage,
    PredictionDetail,
    PredictionSummary,
)
from src.data.manifest import load_test_table, load_validation_table

# Explicit allow-list of ground-truth / evaluation fields never serialized in M1
FORBIDDEN_RESPONSE_FIELDS = frozenset({
    "gt_clear_pixels",
    "ground_truth_clear_pixels",
    "invalid_pixels",
    "tp",
    "fp",
    "fn",
    "tn",
    "observed_valid_classes",
})


def _clean_opt(val: Any):
    """Convert pandas/numpy NA or NaN values to Python ``None``."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(val, "item"):
        return val.item()
    return val


def _opt_int(val: Any) -> int | None:
    cleaned = _clean_opt(val)
    return int(cleaned) if cleaned is not None else None


def _opt_float(val: Any) -> float | None:
    cleaned = _clean_opt(val)
    return float(cleaned) if cleaned is not None else None


def _opt_str(val: Any) -> str | None:
    cleaned = _clean_opt(val)
    return str(cleaned) if cleaned is not None else None


def _left_join_optional(
    base: pd.DataFrame,
    csv_path: Path,
    column_map: dict[str, str],
) -> pd.DataFrame:
    """Attach optional metadata columns via a verified one-to-one left join."""
    if not csv_path.exists():
        return base
    raw = pd.read_csv(csv_path)
    if "sample_id" not in raw.columns:
        return base
    present = {src: dst for src, dst in column_map.items() if src in raw.columns and dst not in base.columns}
    if not present:
        return base
    subset = raw[["sample_id", *present.keys()]].rename(columns=present).copy()
    subset["sample_id"] = subset["sample_id"].astype(str)
    return base.merge(subset, on="sample_id", how="left", validate="one_to_one")


class ObservationCatalog:
    """In-memory read-only catalog for validation and held-out test splits."""

    def __init__(
        self,
        *,
        reports_dir: Path,
        tacocat_dir: Path | None = None,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.tacocat_dir = Path(tacocat_dir) if tacocat_dir is not None else None
        self._tables: dict[SplitName, pd.DataFrame] = {}
        self._by_id: dict[SplitName, dict[str, dict[str, Any]]] = {}

    def load(self) -> None:
        """Load validation and test splits from configured directories."""
        self._tables.clear()
        self._by_id.clear()

        val_df = self._load_validation()
        test_df = self._load_test()
        self._register("validation", val_df)
        self._register("test", test_df)

    def _register(self, split: SplitName, df: pd.DataFrame) -> None:
        self._tables[split] = df
        # Index rows with forbidden GT fields stripped from API cache
        safe_cols = [c for c in df.columns if c not in FORBIDDEN_RESPONSE_FIELDS]
        records = df[safe_cols].to_dict(orient="records")
        self._by_id[split] = {str(r["sample_id"]): r for r in records}

    def _load_validation(self) -> pd.DataFrame:
        canonical = self.reports_dir / "dataset/canonical_observations.csv"
        val_dir = self.reports_dir / "stage3/validation"
        br_csv = val_dir / "brightness_validation_predictions.csv"
        un_csv = val_dir / "unet_fp32_validation_predictions.csv"
        s2_csv = val_dir / "s2cloudless_validation_predictions.csv"

        parquet: Path | None = None
        if self.tacocat_dir is not None:
            candidate = self.tacocat_dir / "sample.parquet"
            if candidate.exists():
                parquet = candidate

        df = load_validation_table(
            canonical,
            br_csv,
            un_csv,
            s2_csv,
            sample_parquet=parquet,
        )
        # Optional one-to-one metadata joins (no GT columns joined)
        df = _left_join_optional(
            df,
            canonical,
            {
                "source_archive": "source_archive",
                "source_offset": "source_offset",
                "source_split": "source_split",
            },
        )
        df = _left_join_optional(
            df,
            un_csv,
            {
                "height": "height",
                "width": "width",
                "unet_predicted_clear_fraction": "unet_predicted_clear_fraction",
                "unet_predicted_clear_per_byte": "unet_predicted_clear_per_byte",
                "unet_inference_seconds": "unet_inference_seconds",
                "unet_tiles_processed": "unet_tiles_processed",
            },
        )
        df = _left_join_optional(
            df,
            br_csv,
            {
                "predicted_clear_fraction": "brightness_predicted_clear_fraction",
                "predicted_clear_per_byte": "brightness_predicted_clear_per_byte",
            },
        )
        df = _left_join_optional(
            df,
            s2_csv,
            {
                "predicted_clear_fraction": "s2cloudless_predicted_clear_fraction",
                "predicted_clear_per_byte": "s2cloudless_predicted_clear_per_byte",
                "inference_seconds": "s2cloudless_inference_seconds",
                "tiles_processed": "s2cloudless_tiles_processed",
                "threshold": "s2cloudless_threshold",
            },
        )
        return df

    def _load_test(self) -> pd.DataFrame:
        test_dir = self.reports_dir / "stage3/test"
        manifest = test_dir / "test_observation_manifest.csv"
        audit = test_dir / "test_full_resolution_audit.csv"
        br_csv = test_dir / "brightness_test_predictions.csv"
        un_csv = test_dir / "unet_test_predictions.csv"
        s2_csv = test_dir / "s2cloudless_test_predictions.csv"

        df = load_test_table(manifest, audit, br_csv, un_csv, s2_csv)
        # Optional one-to-one metadata joins (no GT columns joined)
        df = _left_join_optional(
            df,
            manifest,
            {
                "height": "height",
                "width": "width",
                "source_archive": "source_archive",
                "source_offset": "source_offset",
                "source_split": "source_split",
                "radio_add_offset": "radio_add_offset",
            },
        )
        df = _left_join_optional(
            df,
            un_csv,
            {
                "inference_seconds": "unet_inference_seconds",
                "tiles": "unet_tiles_processed",
            },
        )
        df = _left_join_optional(
            df,
            s2_csv,
            {
                "inference_seconds": "s2cloudless_inference_seconds",
                "tiles": "s2cloudless_tiles_processed",
                "threshold": "s2cloudless_threshold",
            },
        )
        return df

    @property
    def is_loaded(self) -> bool:
        return bool(self._tables)

    def counts(self) -> dict[str, int]:
        return {
            "validation": len(self._tables.get("validation", ())),
            "test": len(self._tables.get("test", ())),
        }

    def get_table(self, split: SplitName) -> pd.DataFrame:
        """Return a copy of the internal merged split table for server-side simulation only.

        NEVER expose this DataFrame directly from list/detail endpoints — it
        contains ``gt_clear_pixels`` strictly for simulator evaluation and
        Oracle reference calculations.
        """
        if split not in self._tables:
            raise KeyError(f"split not loaded: {split!r}")
        return self._tables[split].copy()

    def list_observations(
        self,
        *,
        split: SplitName,
        roi_id: str | None = None,
        sort_by: AllowedSortField = "fifo_rank",
        order: SortOrder = "asc",
        page: int = 1,
        page_size: int = 50,
    ) -> ObservationPage:
        """Return a filtered, sorted, paginated view of one split (no GT)."""
        if split not in self._tables:
            raise KeyError(f"split not loaded: {split!r}")

        df = self._tables[split]
        # Never expose GT columns in filtering, sorting, or serialization
        safe_cols = [c for c in df.columns if c not in FORBIDDEN_RESPONSE_FIELDS]
        view = df[safe_cols]

        if roi_id is not None:
            if "roi_id" not in view.columns:
                view = view.iloc[0:0]
            else:
                view = view[view["roi_id"] == roi_id]

        if sort_by in view.columns:
            ascending = order == "asc"
            view = view.sort_values(
                by=[sort_by, "sample_id"],
                ascending=[ascending, True],
                kind="mergesort",
                na_position="last",
            )
        else:
            view = view.sort_values(by=["sample_id"], ascending=[True], kind="mergesort")

        total = len(view)
        start = (page - 1) * page_size
        end = start + page_size
        page_rows = view.iloc[start:end].to_dict(orient="records")

        items = [self._to_list_item(split, r) for r in page_rows]
        return ObservationPage(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            split=split,
        )

    def get_observation(
        self,
        *,
        split: SplitName,
        observation_id: str,
    ) -> ObservationDetail | None:
        """Return a single observation record by explicit split and ID (no GT)."""
        split_map = self._by_id.get(split)
        if split_map is None:
            raise KeyError(f"split not loaded: {split!r}")
        row = split_map.get(observation_id)
        if row is None:
            return None
        return self._to_detail(split, row)

    @staticmethod
    def _to_list_item(split: SplitName, row: dict[str, Any]) -> ObservationListItem:
        return ObservationListItem(
            sample_id=str(row["sample_id"]),
            split=split,
            fifo_rank=int(row["fifo_rank"]),
            acquisition_datetime=_opt_str(row.get("acquisition_datetime")),
            roi_id=_opt_str(row.get("roi_id")),
            height=_opt_int(row.get("height")),
            width=_opt_int(row.get("width")),
            payload_size_bytes=int(row["payload_size_bytes"]),
            valid_pixels=int(row["valid_pixels"]),
            predictions=PredictionSummary(
                brightness_clear_pixels=_opt_int(row.get("brightness_clear_pixels")),
                s2cloudless_clear_pixels=_opt_int(row.get("s2cloudless_clear_pixels")),
                unet_clear_pixels=_opt_int(row.get("unet_clear_pixels")),
            ),
        )

    @staticmethod
    def _to_detail(split: SplitName, row: dict[str, Any]) -> ObservationDetail:
        return ObservationDetail(
            sample_id=str(row["sample_id"]),
            split=split,
            fifo_rank=int(row["fifo_rank"]),
            acquisition_datetime=_opt_str(row.get("acquisition_datetime")),
            roi_id=_opt_str(row.get("roi_id")),
            height=_opt_int(row.get("height")),
            width=_opt_int(row.get("width")),
            payload_size_bytes=int(row["payload_size_bytes"]),
            valid_pixels=int(row["valid_pixels"]),
            source_archive=_opt_str(row.get("source_archive")),
            source_offset=_opt_int(row.get("source_offset")),
            source_split=_opt_str(row.get("source_split")),
            radio_add_offset=_opt_int(row.get("radio_add_offset")),
            predictions=PredictionDetail(
                brightness_clear_pixels=_opt_int(row.get("brightness_clear_pixels")),
                s2cloudless_clear_pixels=_opt_int(row.get("s2cloudless_clear_pixels")),
                unet_clear_pixels=_opt_int(row.get("unet_clear_pixels")),
                brightness_predicted_clear_fraction=_opt_float(
                    row.get("brightness_predicted_clear_fraction")
                ),
                brightness_predicted_clear_per_byte=_opt_float(
                    row.get("brightness_predicted_clear_per_byte")
                ),
                s2cloudless_predicted_clear_fraction=_opt_float(
                    row.get("s2cloudless_predicted_clear_fraction")
                ),
                s2cloudless_predicted_clear_per_byte=_opt_float(
                    row.get("s2cloudless_predicted_clear_per_byte")
                ),
                s2cloudless_inference_seconds=_opt_float(
                    row.get("s2cloudless_inference_seconds")
                ),
                s2cloudless_tiles_processed=_opt_int(
                    row.get("s2cloudless_tiles_processed")
                ),
                s2cloudless_threshold=_opt_float(row.get("s2cloudless_threshold")),
                unet_predicted_clear_fraction=_opt_float(
                    row.get("unet_predicted_clear_fraction")
                ),
                unet_predicted_clear_per_byte=_opt_float(
                    row.get("unet_predicted_clear_per_byte")
                ),
                unet_inference_seconds=_opt_float(row.get("unet_inference_seconds")),
                unet_tiles_processed=_opt_int(row.get("unet_tiles_processed")),
            ),
        )
