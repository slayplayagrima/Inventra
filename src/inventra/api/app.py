"""FastAPI application factory and the `inventra-api` entry point.

Security model (demo): every /api route needs the X-API-Key header, compared in constant time;
without a configured key the API refuses all requests. /health, /ready and the interactive
docs are open but expose no data. Request bodies are capped while they stream in. Errors return
a short message, never a stack trace.
"""

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

import inventra
from inventra.api.deps import require_api_key
from inventra.api.routers import catalog, exports, health, imports, provenance
from inventra.config import PipelineConfig, Settings
from inventra.db.migrate import upgrade
from inventra.db.session import make_engine, session_factory
from inventra.ingest import ImportRejectedError
from inventra.services.jobs import JobRunner

logger = logging.getLogger("inventra.api")
MULTIPART_OVERHEAD = 64 * 1024
DESCRIPTION = """
Inventory forecasting and replenishment API (Kalman LL+S7 forecasts, order-up-to policy with
lead-time calibration).

**Demo instance:** data resets whenever the server restarts; do not upload real customer data.
Lead-time uncertainty was calibrated on an M5 benchmark sample. For any other dataset it is
labelled `transferred` (not validated on that data). Recorded sales are treated as demand,
which understates demand during stockouts.

Workflow: import sales (`missing_day_policy` is required) → import stock counts → import a
calibration export → start a forecast job → download the order list and forecasts.

Catalog and supply files (items, SKU aliases, suppliers, supply terms, open orders and dated
stock counts) are stored under /api/v1/catalog; the supply planner (`planner: "supply"`)
uses them. Each supply line has a mode: M0 (the item's own min/max rule), M1 (provisional
uncertainty) or M2 (validated on this dataset by a validation job), and lines whose stock count
is missing, old or inconsistent say "count this item" instead of giving a quantity.
"""


def create_app(
    settings: Settings | None = None,
    factory: sessionmaker[Session] | None = None,
    runner: JobRunner | None = None,
) -> FastAPI:
    """Build the app. Migrations are not run here (see `main` and the container entrypoint)."""
    settings = settings or Settings()
    factory = factory or session_factory(make_engine(settings.database_url))
    app = FastAPI(
        title="Inventra API",
        version=inventra.__version__,
        description=DESCRIPTION,
        max_body_size=settings.max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD,
        # No OpenTelemetry exporter is configured, so FastAPI's native telemetry stays off.
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.state.settings = settings
    app.state.factory = factory
    app.state.runner = runner or JobRunner(factory, PipelineConfig())
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
            expose_headers=["Content-Disposition", "X-Inventra-Recommendation-Run"],
        )

    @app.exception_handler(ImportRejectedError)
    async def _rejected(_: Request, exc: ImportRejectedError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc), "details": exc.details},
        )

    @app.exception_handler(ValidationError)
    async def _invalid(_: Request, exc: ValidationError) -> JSONResponse:
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors(include_input=False)]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": "invalid file content", "errors": errors[:50]},
        )

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": str(exc)}
        )

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "internal error"},
        )

    protected: list[Any] = [Depends(require_api_key)]
    app.include_router(health.router)
    app.include_router(imports.router, dependencies=protected)
    app.include_router(provenance.router, dependencies=protected)
    app.include_router(exports.router, dependencies=protected)
    app.include_router(catalog.router, dependencies=protected)
    return app


def main() -> None:
    """`inventra-api`: migrate the database, then serve on $PORT (default 8000)."""
    import uvicorn

    settings = Settings()
    logging.basicConfig(level=settings.log_level)
    url = settings.database_url
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    upgrade(url)
    uvicorn.run(
        create_app(settings),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        proxy_headers=True,
    )
