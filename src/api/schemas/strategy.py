"""Pydantic schemas for strategy catalogue endpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

StrategyCategory = Literal["scheduling", "predictive", "research_reference", "theoretical_bound"]


class StrategyInfo(BaseModel):
    """Metadata describing one prioritisation or reference strategy."""

    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    description: str
    category: StrategyCategory
    executable_in_simulator: bool
    requires_predictions: bool
    uses_ground_truth: bool
    deployable: bool
    scoring_formula: str
    default_seeds: int | None = None


class StrategyCatalogResponse(BaseModel):
    """Response for ``GET /api/strategies``."""

    model_config = ConfigDict(extra="forbid")

    items: list[StrategyInfo]
    total: int = Field(..., ge=0)
