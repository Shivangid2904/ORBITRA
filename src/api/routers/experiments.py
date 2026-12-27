"""Archived experiment catalogue endpoints router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import get_experiments_service
from src.api.schemas.common import ErrorResponse
from src.api.schemas.experiments import ExperimentDetail, ExperimentListResponse
from src.api.services.experiments import ExperimentsService

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get(
    "",
    response_model=ExperimentListResponse,
    summary="List verified archived experiments",
)
def list_experiments(
    svc: ExperimentsService = Depends(get_experiments_service),
) -> ExperimentListResponse:
    return svc.list_experiments()


@router.get(
    "/{experiment_id}",
    response_model=ExperimentDetail,
    responses={404: {"model": ErrorResponse, "description": "Experiment not found."}},
    summary="Get metadata for one archived experiment",
)
def get_experiment(
    experiment_id: str,
    svc: ExperimentsService = Depends(get_experiments_service),
) -> ExperimentDetail:
    exp = svc.get_experiment(experiment_id)
    if exp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment {experiment_id!r} not found.",
        )
    return exp
