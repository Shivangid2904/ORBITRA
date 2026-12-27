"""Pydantic schemas for live downlink simulation endpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .common import SplitName

EXECUTABLE_STRATEGY_IDS = (
    "fifo",
    "random",
    "brightness",
    "s2cloudless",
    "unet_fp32",
    "all_clear",
    "oracle_greedy",
)
ALLOWED_BUDGETS = (0.10, 0.25, 0.50, 0.75)

ExecutableStrategyId = Literal[
    "fifo",
    "random",
    "brightness",
    "s2cloudless",
    "unet_fp32",
    "all_clear",
    "oracle_greedy",
]


class SimulationRequest(BaseModel):
    """Request body for ``POST /api/simulations``."""

    model_config = ConfigDict(extra="forbid")

    split: SplitName
    strategies: list[ExecutableStrategyId] = Field(
        default_factory=lambda: list(EXECUTABLE_STRATEGY_IDS),
        min_length=1,
        description="Subset of executable strategy IDs.",
    )
    budgets: list[float] = Field(
        default_factory=lambda: list(ALLOWED_BUDGETS),
        min_length=1,
        description="Subset of canonical budgets: 0.10, 0.25, 0.50, 0.75.",
    )
    random_seeds: int = Field(
        default=30,
        ge=1,
        le=30,
        description="Number of canonical Random seeds (0..random_seeds-1) when 'random' is selected.",
    )
    random_seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional single explicit seed override when running 'random'.",
    )
    include_selection: bool = Field(
        default=False,
        description="If true, include ordered selected_sample_ids (no ground-truth labels).",
    )

    @field_validator("budgets")
    @classmethod
    def _validate_budgets(cls, values: list[float]) -> list[float]:
        out: list[float] = []
        for v in values:
            matched = next((b for b in ALLOWED_BUDGETS if abs(v - b) < 1e-9), None)
            if matched is None:
                raise ValueError(
                    f"unsupported budget {v!r}; allowed values are {list(ALLOWED_BUDGETS)}"
                )
            if matched not in out:
                out.append(matched)
        return out

    @field_validator("strategies")
    @classmethod
    def _dedupe_strategies(cls, values: list[str]) -> list[str]:
        seen: list[str] = []
        for v in values:
            if v not in seen:
                seen.append(v)
        return seen


class SimulationEvaluation(BaseModel):
    """Ground-truth evaluation metrics isolated from predictive selection."""

    model_config = ConfigDict(extra="forbid")

    evaluation_only: Literal[True] = True
    gt_clear_pixels_delivered: int
    percent_of_all_gt_clear: float
    clear_pixels_per_mb: float
    fractional_upper_bound_clear_pixels: float
    gap_to_upper_bound_pixels: float
    gap_to_upper_bound_percent: float


class SimulationStrategyResult(BaseModel):
    """Result row for one strategy × budget executed live."""

    model_config = ConfigDict(extra="forbid")

    strategy_id: str
    strategy: str
    category: str
    uses_ground_truth_for_selection: bool
    budget_fraction: float
    budget_bytes: int
    selected_observations: int
    bytes_used: int
    bytes_utilisation: float
    random_seed: int | None = None
    selected_sample_ids: list[str] | None = None
    evaluation: SimulationEvaluation


class SimulationRandomSummary(BaseModel):
    """Aggregated summary across Random seeds for one budget."""

    model_config = ConfigDict(extra="forbid")

    budget_fraction: float
    seeds: int
    mean_selected_observations: float
    mean_bytes_used: float
    mean_gt_clear_pixels_delivered: float
    std_gt_clear_pixels_delivered: float
    mean_percent_of_all_gt_clear: float
    std_percent_of_all_gt_clear: float


class SimulationUpperBound(BaseModel):
    """Separate fractional-knapsack mathematical upper bound per budget."""

    model_config = ConfigDict(extra="forbid")

    budget_fraction: float
    budget_bytes: int
    fractional_upper_bound_clear_pixels: float
    fractional_upper_bound_percent: float


class SimulationResponse(BaseModel):
    """Response for ``POST /api/simulations`` (source='live')."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["live"] = "live"
    split: SplitName
    observations: int
    total_payload_bytes: int
    elapsed_ms: float
    ranking_rule: str
    results: list[SimulationStrategyResult]
    random_summary: list[SimulationRandomSummary] = Field(default_factory=list)
    upper_bound: list[SimulationUpperBound]
