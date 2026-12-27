"""Pydantic schemas for archived experiment catalogue endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ExperimentSummary(BaseModel):
    """Summary entry for one verified archived experiment."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    stage: str
    split: str
    status: str
    kind: str
    report_files: list[str]


class ExperimentListResponse(BaseModel):
    """Response for ``GET /api/experiments``."""

    model_config = ConfigDict(extra="forbid")

    items: list[ExperimentSummary]
    total: int = Field(..., ge=0)


class ExperimentDetail(ExperimentSummary):
    """Detailed verified metadata and highlights for one experiment."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = "isp-uv-es/cloudsen12plus-l1c-high-taco"
    description: str
    budgets: list[float] | None = None
    random_seeds: int | None = None
    config_summary: dict[str, Any] = Field(default_factory=dict)
    metrics_summary: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None
