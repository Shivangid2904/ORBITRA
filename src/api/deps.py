"""Dependency injection and path configuration for the ORBITRA API."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException, Request, status

from src.api.services.catalog import ObservationCatalog
from src.api.services.experiments import ExperimentsService
from src.api.services.models import ModelsStatusService
from src.api.services.results import ResultsService

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DEFAULT_TACOCAT_DIR = REPO_ROOT / "data/raw/cloudsen12plus-l1c-high/.tacocat"
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def get_reports_dir() -> Path:
    raw = os.environ.get("ORBITRA_REPORTS_DIR")
    return Path(raw).resolve() if raw else DEFAULT_REPORTS_DIR


def get_artifacts_dir() -> Path:
    raw = os.environ.get("ORBITRA_ARTIFACTS_DIR")
    return Path(raw).resolve() if raw else DEFAULT_ARTIFACTS_DIR


def get_tacocat_dir() -> Path:
    raw = os.environ.get("ORBITRA_TACOCAT_DIR")
    return Path(raw).resolve() if raw else DEFAULT_TACOCAT_DIR


def get_cors_origins() -> list[str]:
    raw = os.environ.get("ORBITRA_CORS_ORIGINS")
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return list(DEFAULT_CORS_ORIGINS)


def get_catalog(request: Request) -> ObservationCatalog:
    """Return the startup-loaded ``ObservationCatalog`` or raise 503."""
    catalog: ObservationCatalog | None = getattr(request.app.state, "catalog", None)
    if catalog is None or not catalog.is_loaded:
        error = getattr(request.app.state, "catalog_error", "Observation catalog is not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=error,
        )
    return catalog


def get_results_service(request: Request) -> ResultsService:
    svc: ResultsService | None = getattr(request.app.state, "results_service", None)
    if svc is None:
        return ResultsService(get_reports_dir())
    return svc


def get_experiments_service(request: Request) -> ExperimentsService:
    svc: ExperimentsService | None = getattr(request.app.state, "experiments_service", None)
    if svc is None:
        return ExperimentsService(get_reports_dir())
    return svc


def get_models_status_service(request: Request) -> ModelsStatusService:
    svc: ModelsStatusService | None = getattr(request.app.state, "models_status_service", None)
    if svc is None:
        return ModelsStatusService(
            reports_dir=get_reports_dir(),
            artifacts_dir=get_artifacts_dir(),
        )
    return svc
