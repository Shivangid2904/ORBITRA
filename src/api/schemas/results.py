"""Pydantic schemas for archived research results endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import SplitName


class DownlinkStrategyRow(BaseModel):
    """Single strategy × budget row from archived downlink CSVs."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    budget_fraction: float
    budget_bytes: int | None = None
    selected_observations: int | None = None
    bytes_used: int | None = None
    bytes_utilisation: float | None = None
    gt_clear_pixels_delivered: int | None = None
    percent_of_all_gt_clear: float
    clear_pixels_per_mb: float | None = None
    fractional_upper_bound_clear_pixels: float | None = None
    gap_to_upper_bound_pixels: float | None = None
    gap_to_upper_bound_percent: float | None = None
    selected_observations_std: float | None = None
    gt_clear_pixels_delivered_std: float | None = None
    percent_of_all_gt_clear_std: float | None = None


class RandomSummaryRow(BaseModel):
    """Aggregated Random baseline summary for one budget."""

    model_config = ConfigDict(extra="forbid")

    budget_fraction: float
    random_mean_clear_pixels: float
    random_std_clear_pixels: float
    random_mean_percent: float
    random_std_percent: float
    random_mean_images: float
    seeds: int = 30


class FractionalBoundRow(BaseModel):
    """Separate fractional-knapsack mathematical upper bound for one budget."""

    model_config = ConfigDict(extra="forbid")

    budget_fraction: float
    budget_bytes: int | None = None
    fractional_upper_bound_clear_pixels: float
    fractional_upper_bound_percent: float


class BootstrapCIRow(BaseModel):
    """Paired U-Net FP32 minus s2cloudless bootstrap summary row."""

    model_config = ConfigDict(extra="forbid")

    budget_fraction: float
    mean_difference_pp: float
    ci_95_lower_pp: float
    ci_95_upper_pp: float
    probability_unet_better: float | None = None
    resamples: int
    bootstrap_unit: str
    roi_clusters: int | None = None


class ValidationResultsResponse(BaseModel):
    """Archived full-resolution validation results (source='archived')."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["archived"] = "archived"
    split: Literal["validation"] = "validation"
    observations: int
    total_payload_bytes: int
    total_valid_pixels: int
    total_gt_clear_pixels: int
    budgets: list[float]
    downlink: list[DownlinkStrategyRow]
    random_summary: list[RandomSummaryRow]
    fractional_upper_bound: list[FractionalBoundRow]
    segmentation: dict[str, Any] = Field(
        default_factory=dict,
        description="Binary Clear full-resolution validation metrics per method.",
    )
    bootstrap: dict[str, list[BootstrapCIRow]] = Field(
        default_factory=dict,
        description="Separate 'paired_observation' and 'roi_cluster' bootstrap summaries.",
    )
    report_files: list[str]


class TestResultsResponse(BaseModel):
    """Archived held-out test results (source='archived', never mixed with validation)."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["archived"] = "archived"
    split: Literal["test"] = "test"
    split_label: Literal["held_out_test"] = "held_out_test"
    observations: int
    unique_rois: int
    total_payload_bytes: int
    total_valid_pixels: int
    total_gt_clear_pixels: int
    budgets: list[float]
    downlink: list[DownlinkStrategyRow]
    random_summary: list[RandomSummaryRow]
    fractional_upper_bound: list[FractionalBoundRow]
    bootstrap: dict[str, list[BootstrapCIRow]] = Field(
        default_factory=dict,
        description="Held-out test ROI-cluster bootstrap summary (no observation-level test bootstrap).",
    )
    stage2_crop_segmentation: dict[str, Any] = Field(
        default_factory=dict,
        description="Stage 2 crop-based 4-class test metrics (distinct from Stage 3 full-resolution).",
    )
    pixel_metrics_limitation: str
    report_files: list[str]


class ComparisonStrategySeries(BaseModel):
    """Chart-ready series for one strategy across budgets within a single split."""

    model_config = ConfigDict(extra="forbid")

    strategy_id: str
    label: str
    category: str
    values: list[float | None]
    std: list[float | None] | None = None


class ComparisonSplitBlock(BaseModel):
    """Per-split comparison block keeping validation and test strictly separate."""

    model_config = ConfigDict(extra="forbid")

    split: SplitName
    observations: int
    budgets: list[float]
    strategies: list[ComparisonStrategySeries]
    unet_vs_s2cloudless_roi_bootstrap: list[BootstrapCIRow]


class ComparisonResponse(BaseModel):
    """Side-by-side comparison response for charting (never averages splits)."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["archived"] = "archived"
    metric: Literal["percent_of_all_gt_clear"] = "percent_of_all_gt_clear"
    budgets: list[float]
    validation: ComparisonSplitBlock
    test: ComparisonSplitBlock
