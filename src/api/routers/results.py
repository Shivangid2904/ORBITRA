"""Archived research results endpoints router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import get_results_service
from src.api.schemas.common import ErrorResponse
from src.api.schemas.results import (
    ComparisonResponse,
    TestResultsResponse,
    ValidationResultsResponse,
)
from src.api.services.results import ResultsService

router = APIRouter(prefix="/results", tags=["results"])


@router.get(
    "/validation",
    response_model=ValidationResultsResponse,
    responses={503: {"model": ErrorResponse, "description": "Required validation report missing or malformed."}},
    summary="Archived full-resolution validation results",
)
def validation_results(
    svc: ResultsService = Depends(get_results_service),
) -> ValidationResultsResponse:
    try:
        return svc.get_validation_results()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Validation results unavailable: {exc}",
        ) from exc


@router.get(
    "/test",
    response_model=TestResultsResponse,
    responses={503: {"model": ErrorResponse, "description": "Required test report missing or malformed."}},
    summary="Archived held-out test results",
)
def test_results(
    svc: ResultsService = Depends(get_results_service),
) -> TestResultsResponse:
    try:
        return svc.get_test_results()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Test results unavailable: {exc}",
        ) from exc


@router.get(
    "/comparison",
    response_model=ComparisonResponse,
    responses={503: {"model": ErrorResponse, "description": "Required report missing or malformed."}},
    summary="Chart-ready validation vs held-out test comparison",
)
def comparison_results(
    svc: ResultsService = Depends(get_results_service),
) -> ComparisonResponse:
    try:
        return svc.get_comparison()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Comparison results unavailable: {exc}",
        ) from exc
