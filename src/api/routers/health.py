"""Health endpoint router."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.schemas.health import CatalogHealth, HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health(request: Request) -> HealthResponse:
    """Return application status, version, and observation catalog counts."""
    catalog = getattr(request.app.state, "catalog", None)
    loaded = bool(catalog is not None and catalog.is_loaded)
    counts = catalog.counts() if loaded else {"validation": 0, "test": 0}
    return HealthResponse(
        status="ok" if loaded else "degraded",
        version=request.app.version,
        catalog=CatalogHealth(
            loaded=loaded,
            validation=counts["validation"],
            test=counts["test"],
        ),
    )
