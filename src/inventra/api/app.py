"""FastAPI application factory and the `inventra-api` entry point.

Security model (demo): every /api route needs the X-API-Key header, compared in constant time,
or the web app's session cookie (set by signing in with the key; requests that change data also
need the session's CSRF token). Without a configured key the API refuses all requests. /health,
/ready and the interactive docs are open but expose no data. Request bodies are capped while
they stream in. Errors return a short message, never a stack trace.

When `INVENTRA_WEB_DIST` points at a built web app (`web/dist`), it is served at `/`, with a
strict Content-Security-Policy on every response except the interactive docs.
"""

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

import inventra
from inventra.api.deps import require_api_key
from inventra.api.routers import catalog, exports, health, imports, plans, provenance, session
from inventra.api.websession import SessionStore
from inventra.config import PipelineConfig, Settings
from inventra.db.migrate import upgrade
from inventra.db.session import make_engine, session_factory
from inventra.ingest import ImportRejectedError
from inventra.services.jobs import JobRunner

logger = logging.getLogger("inventra.api")
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")
NOT_THE_WEB_APP = ("api/", "docs", "redoc", "openapi.json", "health", "ready")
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
uncertainty) or M2 (validated on this dataset by a validation job). A line whose stock count
disagrees with the previous count minus sales plus receipts says "count this item" instead of
giving a quantity; demo stock or a count older than 14 days only adds "stock unverified".

The retailer web app (served at `/` when built) signs in once with the key through
/api/v1/session and then uses a session cookie with a CSRF token.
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
    app.state.sessions = SessionStore(settings.session_hours * 3600)
    csp = (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
        f"form-action 'self'; frame-ancestors {settings.frame_ancestors}"
    )

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith(DOCS_PATHS):
            response.headers.setdefault("Content-Security-Policy", csp)
        return response

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["X-API-Key", "Content-Type", "X-CSRF-Token"],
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
    app.include_router(plans.router, dependencies=protected)
    app.include_router(session.router)
    if settings.web_dist is not None:
        _serve_web_app(app, settings.web_dist)
    return app


def _serve_web_app(app: FastAPI, dist: Path) -> None:
    """Serve the built single-page app: hashed assets under /assets (cached for a year), any
    other path that is not the API gets index.html (never cached), so client routes reload."""
    index = dist / "index.html"
    if not index.is_file():
        raise RuntimeError(f"INVENTRA_WEB_DIST has no index.html: {dist}")
    root = dist.resolve()
    if (dist / "assets").is_dir():
        app.mount("/assets", _ImmutableStatic(directory=dist / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def _web_app(path: str) -> Response:
        if path.startswith(NOT_THE_WEB_APP):
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND, content={"detail": "Not Found"}
            )
        candidate = (root / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


class _ImmutableStatic(StaticFiles):
    """Vite puts a content hash in every asset name, so assets never change."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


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
