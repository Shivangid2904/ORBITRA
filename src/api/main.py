"""ORBITRA Stage 4 FastAPI application factory (Milestones 1–3)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.deps import (
    get_artifacts_dir,
    get_cors_origins,
    get_reports_dir,
    get_tacocat_dir,
)
from src.api.routers import (
    experiments,
    health,
    models,
    observations,
    results,
    simulations,
    strategies,
)
from src.api.schemas.common import ErrorResponse
from src.api.services.catalog import ObservationCatalog
from src.api.services.experiments import ExperimentsService
from src.api.services.models import ModelsStatusService
from src.api.services.results import ResultsService

APP_VERSION = "0.1.0"


def _error_response(status_code: int, detail: str, code: str) -> JSONResponse:
    payload = ErrorResponse(detail=detail, code=code).model_dump()
    return JSONResponse(status_code=status_code, content=payload)


def create_app(
    *,
    reports_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    tacocat_dir: Path | None = None,
    catalog: ObservationCatalog | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rdir = reports_dir or get_reports_dir()
        adir = artifacts_dir or get_artifacts_dir()
        tdir = tacocat_dir if tacocat_dir is not None else get_tacocat_dir()

        app.state.results_service = ResultsService(rdir)
        app.state.experiments_service = ExperimentsService(rdir)
        app.state.models_status_service = ModelsStatusService(
            reports_dir=rdir,
            artifacts_dir=adir,
        )

        app.state.catalog_error = None
        if catalog is not None:
            app.state.catalog = catalog
        else:
            cat = ObservationCatalog(reports_dir=rdir, tacocat_dir=tdir)
            try:
                cat.load()
                app.state.catalog = cat
            except Exception as exc:
                app.state.catalog = None
                app.state.catalog_error = f"Failed to load observation catalog: {exc}"
        yield

    app = FastAPI(
        title="ORBITRA API",
        version=APP_VERSION,
        description=(
            "ORBITRA Stage 4 backend serving the observation catalog, archived "
            "Stage 2/3 research results, experiment catalogue, strategy metadata, "
            "live deterministic downlink simulations, and model status."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        code_map = {
            status.HTTP_400_BAD_REQUEST: "bad_request",
            status.HTTP_404_NOT_FOUND: "not_found",
            status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
        }
        return _error_response(
            exc.status_code,
            str(exc.detail),
            code_map.get(exc.status_code, f"http_{exc.status_code}"),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            str(exc.errors()),
            "validation_error",
        )

    app.include_router(health.router, prefix="/api")
    app.include_router(observations.router, prefix="/api")
    app.include_router(results.router, prefix="/api")
    app.include_router(experiments.router, prefix="/api")
    app.include_router(strategies.router, prefix="/api")
    app.include_router(simulations.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    return app


app = create_app()
