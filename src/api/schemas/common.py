"""Shared API schema types and error envelope."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SplitName = Literal["validation", "test"]
SortOrder = Literal["asc", "desc"]
AllowedSortField = Literal[
    "fifo_rank",
    "sample_id",
    "acquisition_datetime",
    "payload_size_bytes",
    "valid_pixels",
    "roi_id",
    "brightness_clear_pixels",
    "s2cloudless_clear_pixels",
    "unet_clear_pixels",
]


class ErrorResponse(BaseModel):
    """Structured error envelope returned by all error handlers."""

    model_config = ConfigDict(extra="forbid")

    detail: str = Field(..., description="Human-readable error description.")
    code: str = Field(..., description="Machine-readable error code.")
