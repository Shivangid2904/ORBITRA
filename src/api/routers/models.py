"""Model and baseline status endpoint router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.deps import get_models_status_service
from src.api.schemas.models import ModelsStatusResponse
from src.api.services.models import ModelsStatusService

router = APIRouter(prefix="/models", tags=["models"])


@router.get(
    "/status",
    response_model=ModelsStatusResponse,
    summary="Report model and baseline artifact status (metadata only)",
)
def models_status(
    svc: ModelsStatusService = Depends(get_models_status_service),
) -> ModelsStatusResponse:
    return svc.get_status()
