"""Observation catalog response schemas (ground-truth strictly excluded).

Milestone 1 policy:
- Neither list items nor detail records expose ``gt_clear_pixels`` or any
  other ground-truth / evaluation label field.
- ``extra="forbid"`` guarantees no accidental field leakage during serialization.
- Optional metadata fields remain ``None`` when unavailable in source files.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .common import SplitName


class PredictionSummary(BaseModel):
    """Predicted Clear-pixel counts (no ground-truth metrics)."""

    model_config = ConfigDict(extra="forbid")

    brightness_clear_pixels: int | None = Field(
        default=None, ge=0, description="Brightness baseline predicted Clear pixels."
    )
    s2cloudless_clear_pixels: int | None = Field(
        default=None, ge=0, description="s2cloudless predicted Clear-proxy pixels."
    )
    unet_clear_pixels: int | None = Field(
        default=None, ge=0, description="U-Net FP32 predicted Clear pixels."
    )


class ObservationListItem(BaseModel):
    """Single row returned by ``GET /api/observations`` (no ground truth)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    split: SplitName
    fifo_rank: int = Field(..., ge=0)
    acquisition_datetime: str | None = None
    roi_id: str | None = None
    height: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, gt=0)
    payload_size_bytes: int = Field(..., gt=0)
    valid_pixels: int = Field(..., ge=0)
    predictions: PredictionSummary


class ObservationPage(BaseModel):
    """Paginated response returned by ``GET /api/observations``."""

    model_config = ConfigDict(extra="forbid")

    items: list[ObservationListItem]
    total: int = Field(..., ge=0)
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1, le=200)
    split: SplitName


class PredictionDetail(PredictionSummary):
    """Extended per-method prediction metadata where present in source CSVs."""

    model_config = ConfigDict(extra="forbid")

    brightness_predicted_clear_fraction: float | None = None
    brightness_predicted_clear_per_byte: float | None = None
    s2cloudless_predicted_clear_fraction: float | None = None
    s2cloudless_predicted_clear_per_byte: float | None = None
    s2cloudless_inference_seconds: float | None = None
    s2cloudless_tiles_processed: int | None = None
    s2cloudless_threshold: float | None = None
    unet_predicted_clear_fraction: float | None = None
    unet_predicted_clear_per_byte: float | None = None
    unet_inference_seconds: float | None = None
    unet_tiles_processed: int | None = None


class ObservationDetail(BaseModel):
    """Detailed observation record returned by ``GET /api/observations/{id}``.

    Ground-truth columns (``gt_clear_pixels``, ``invalid_pixels``, and
    evaluation TP/FP/FN counts) are intentionally excluded in Milestone 1.
    """

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    split: SplitName
    fifo_rank: int = Field(..., ge=0)
    acquisition_datetime: str | None = None
    roi_id: str | None = None
    height: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, gt=0)
    payload_size_bytes: int = Field(..., gt=0)
    valid_pixels: int = Field(..., ge=0)
    source_archive: str | None = None
    source_offset: int | None = None
    source_split: str | None = None
    radio_add_offset: int | None = None
    predictions: PredictionDetail
