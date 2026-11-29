"""FastAPI application (ADR-0002, docs/11). Serves the built web UI at / (ADR-0008)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from aeris import __version__
from aeris.api.deps import aeris_error_handler, check_auth
from aeris.api.routes import knowledge, models, projects, runs, system, ws
from aeris.core.types import AerisError
from aeris.logging import configure_logging
from aeris.services.context import get_app

STATIC = Path(__file__).resolve().parents[1] / "web" / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    app = get_app()
    yield
    app.shutdown()


def create_app() -> FastAPI:
    api = FastAPI(title="Aeris - Autonomous Experimentation, Research, Inference & Science", version=__version__, lifespan=lifespan,
                  openapi_url="/api/openapi.json", docs_url="/api/docs")
    api.add_exception_handler(AerisError, aeris_error_handler)  # type: ignore[arg-type]
    api.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                                                      "tauri://localhost", "http://tauri.localhost"],
                       allow_methods=["*"], allow_headers=["*"])
    deps = [Depends(check_auth)]
    api.include_router(system.router)
    for r in (projects.router, runs.router, models.router, knowledge.router):
        api.include_router(r, dependencies=deps)
    api.include_router(ws.router)

    if STATIC.exists() and (STATIC / "index.html").exists():
        api.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

        @api.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith(("api/", "ws/")):
                return JSONResponse({"error": {"code": "UNKNOWN_ID", "message": "not found"}}, status_code=404)
            f = STATIC / full_path
            if full_path and f.is_file() and STATIC in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(STATIC / "index.html")
    else:
        @api.get("/", include_in_schema=False)
        def root():
            return {"name": "Aeris API", "version": __version__, "docs": "/api/docs",
                    "ui": "frontend not built (cd frontend && pnpm build)"}
    return api


app = create_app()
