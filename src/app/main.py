"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .config import get_settings
from .llm import get_provider, provider_mode
from .routes import router
from .store import NotFound, get_store

DESCRIPTION = """
Agentic recovery for airline irregular operations (IROPS).

The decisions are deterministic and auditable; only the language is
generative. Every score decomposes into named, published weights, every
agent step writes a hash-chained audit event, and no plan is actionable
until a human approves it.
""".strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = get_store()
    provider = get_provider(settings)
    app.state.provider_mode = provider_mode(provider)
    app.state.counts = store.counts()
    yield


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Passenger Disruption & Rebooking Copilot",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )

    app.include_router(router, prefix="/api")

    # One error envelope for the whole API: {"error": {code, message, detail}}.
    ERROR_CODES = {
        404: "not_found",
        409: "invalid_state_transition",
        422: "validation_error",
    }

    @app.exception_handler(NotFound)
    async def _not_found_handler(request: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "not_found", "message": str(exc), "detail": None}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": ERROR_CODES.get(exc.status_code, "error"),
                    "message": str(exc.detail),
                    "detail": None,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "request body failed validation",
                    "detail": exc.errors(),
                }
            },
        )

    if settings.ui_dir.exists():
        app.mount("/static", StaticFiles(directory=settings.ui_dir), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(settings.ui_dir / "index.html")

    return app


app = create_app()
