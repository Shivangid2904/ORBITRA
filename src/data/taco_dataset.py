"""Minimal TACO dataset access layer for ORBITRA (Task 1.3).

Wraps the official ``taco-eo`` reader behind a small, dataset-specific
interface. This module handles *access only* — band extraction,
normalisation, patching and raster decoding are later-stage concerns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pyarrow as pa
import taco
from taco.errors import TacoError


class DatasetAccessError(RuntimeError):
    """Raised when the TACO dataset cannot be opened or queried."""


class TacoCloudDataset:
    """Read-only access to a CloudSEN12+ TACO distribution.

    Parameters
    ----------
    source:
        Local path (file or directory) or URI of the TACO dataset,
        e.g. a downloaded ``cloudsen12plus-l1c-high`` repository or a
        ``snapshot_download`` result from Hugging Face.
    """

    def __init__(self, source: str | Path | Sequence[str | Path]) -> None:
        if isinstance(source, (str, Path)) and not Path(source).exists() and "://" not in str(source):
            raise DatasetAccessError(
                f"TACO source not found: {source}. Download the dataset first "
                "(see docs/DATASET_DOCUMENTATION.md)."
            )
        try:
            self._dataset = taco.open_dataset(source)
        except (TacoError, OSError) as exc:
            raise DatasetAccessError(f"Failed to open TACO dataset at {source!r}: {exc}") from exc

    @property
    def sources(self) -> tuple[str, ...]:
        """Resolved source locations of the opened dataset."""
        return tuple(str(s) for s in self._dataset.sources)

    @property
    def structure(self) -> list[str]:
        """Structural file leaves declared by the dataset contract."""
        return sorted(self._dataset.contract.structure)

    def metadata(self, files: str | Sequence[str] | None = None) -> pa.Table:
        """Return the public ``dataset`` metadata table.

        ``files`` optionally restricts the query to specific structural
        leaves (e.g. ``["s2", "cloud"]``).
        """
        try:
            return self._dataset.read(files=files)
        except (TacoError, ValueError) as exc:
            raise DatasetAccessError(f"Failed to read dataset metadata: {exc}") from exc

    def split_column(self) -> str | None:
        """Name of the column carrying split labels, if present."""
        for name in self.metadata().column_names:
            if "split" in name.lower():
                return name
        return None

    def splits(self) -> dict[str, int]:
        """Mapping of split label -> sample count, if splits are exposed."""
        column = self.split_column()
        if column is None:
            return {}
        table = self.metadata()
        counts = table.column(column).to_pylist()
        result: dict[str, int] = {}
        for value in counts:
            key = str(value)
            result[key] = result.get(key, 0) + 1
        return result

    def sample_locations(self) -> pa.Table:
        """Metadata table including per-file asset locations."""
        return self._dataset.sql("SELECT * FROM dataset")
