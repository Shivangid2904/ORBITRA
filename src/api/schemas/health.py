"""Health endpoint response schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CatalogHealth(BaseModel):
    """Loaded observation catalog status and counts."""

    model_config = ConfigDict(extra="forbid")

    loaded: bool = Field(..., description="Whether at least one catalog split is loaded.")
    validation: int = Field(..., ge=0, description="Loaded validation observation count.")
    test: int = Field(..., ge=0, description="Loaded test observation count.")


class HealthResponse(BaseModel):
    """Response payload for ``GET /api/health``."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., description="Application health status.")
    version: str = Field(..., description="ORBITRA package version.")
    catalog: CatalogHealth
