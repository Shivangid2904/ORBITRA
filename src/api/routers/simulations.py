"""Live downlink simulation endpoint router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import get_catalog
from src.api.schemas.common import ErrorResponse
from src.api.schemas.simulation import SimulationRequest, SimulationResponse
from src.api.services.catalog import ObservationCatalog
from src.api.services.simulation import SimulationService

router = APIRouter(prefix="/simulations", tags=["simulations"])


@router.post(
    "",
    response_model=SimulationResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid simulation parameters."},
        503: {"model": ErrorResponse, "description": "Observation catalog unavailable."},
    },
    summary="Execute a live deterministic downlink simulation",
)
def run_simulation(
    request: SimulationRequest,
    catalog: ObservationCatalog = Depends(get_catalog),
) -> SimulationResponse:
    svc = SimulationService(catalog)
    try:
        return svc.run(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
