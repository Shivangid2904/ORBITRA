"""Strategy catalogue endpoint router."""

from __future__ import annotations

from fastapi import APIRouter

from src.api.schemas.strategy import StrategyCatalogResponse
from src.api.services.strategies import get_strategy_catalog

router = APIRouter(prefix="/strategies", tags=["strategies"])


@router.get(
    "",
    response_model=StrategyCatalogResponse,
    summary="List operational and research-reference strategies",
)
def list_strategies() -> StrategyCatalogResponse:
    return get_strategy_catalog()
