"""Observation catalog endpoints router (ground-truth excluded)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.deps import get_catalog
from src.api.schemas.common import AllowedSortField, ErrorResponse, SortOrder, SplitName
from src.api.schemas.observation import ObservationDetail, ObservationPage
from src.api.services.catalog import ObservationCatalog

router = APIRouter(prefix="/observations", tags=["observations"])


@router.get(
    "",
    response_model=ObservationPage,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid query parameter."},
        503: {"model": ErrorResponse, "description": "Catalog unavailable."},
    },
    summary="List observations for a split",
)
def list_observations(
    split: SplitName = Query(..., description="Official split: validation or test."),
    roi_id: str | None = Query(default=None, description="Optional exact ROI filter."),
    sort_by: AllowedSortField = Query(
        default="fifo_rank", description="Explicitly allowed sort field."
    ),
    order: SortOrder = Query(default="asc", description="Sort direction: asc or desc."),
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=50, ge=1, le=200, description="Items per page (max 200)."),
    catalog: ObservationCatalog = Depends(get_catalog),
) -> ObservationPage:
    """Return paginated, filtered, sorted observation metadata without ground truth."""
    return catalog.list_observations(
        split=split,
        roi_id=roi_id,
        sort_by=sort_by,
        order=order,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{observation_id}",
    response_model=ObservationDetail,
    responses={
        404: {"model": ErrorResponse, "description": "Observation not found."},
        422: {"model": ErrorResponse, "description": "Invalid query parameter."},
        503: {"model": ErrorResponse, "description": "Catalog unavailable."},
    },
    summary="Get observation details by ID",
)
def get_observation(
    observation_id: str,
    split: SplitName = Query(..., description="Official split: validation or test."),
    catalog: ObservationCatalog = Depends(get_catalog),
) -> ObservationDetail:
    """Return detailed metadata and predictions for one observation (no ground truth)."""
    obs = catalog.get_observation(split=split, observation_id=observation_id)
    if obs is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation {observation_id!r} not found in split {split!r}.",
        )
    return obs
