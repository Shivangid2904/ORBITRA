"""Pydantic schemas for model status endpoint."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelStatusItem(BaseModel):
    """Metadata and deployment status for one model or baseline."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    architecture: str | None = None
    precision: str | None = None
    status: str
    deployable: bool
    available: bool
    loaded: bool = False
    artifact_path: str | None = None
    size_mb: float | None = None
    opset_version: int | None = None
    input_shape: list[Any] | None = None
    output_shape: list[Any] | None = None
    parameters: int | None = None
    checkpoint_epoch: int | None = None
    sha256: str | None = None
    performance_by_split: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None


class ModelsStatusResponse(BaseModel):
    """Response for ``GET /api/models/status``."""

    model_config = ConfigDict(extra="forbid")

    items: list[ModelStatusItem]
    total: int = Field(..., ge=0)
