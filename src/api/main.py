"""ORBITRA Stage 4 FastAPI application factory (Milestone 1)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.deps import get_cors_origins, get_reports_dir, get_tacocat_dir
from src.api.routers import health, observations
from src.api.schemas.common import ErrorResponse
from src.api.services.catalog import ObservationCatalog

APP_VERSION = "0.1.0"


def _error_response(status_code: int, detail: str, code: str) -> JSONResponse:
    payload = ErrorResponse(detail=detail, code=code).model_dump()
    return JSONResponse(status_code=status_code, content=payload)


def create_app(
    *,
    reports_dir: Path | None = None,
    tacocat_dir: Path | None = None,
    catalog: ObservationCatalog | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.catalog_error = None
        if catalog is not None:
            app.state.catalog = catalog
        else:
            cat = ObservationCatalog(
                reports_dir=reports_dir or get_reports_dir(),
                tacocat_dir=tacocat_dir if tacocat_dir is not None else get_tacocat_dir(),
            )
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
            "ORBITRA Stage 4 Milestone 1 backend serving the observation catalog "
            "and health endpoints. Ground-truth evaluation labels are strictly "
            "excluded from observation list and detail responses."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET"],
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
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            str(exc.errors()),
            "validation_error",
        )

    app.include_router(health.router, prefix="/api")
    app.include_router(observations.router, prefix="/api")
    return app


app = create_app()
