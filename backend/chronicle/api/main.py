"""FastAPI application factory, Bearer token middleware, CORS, and optional Phase 4 worker."""

from __future__ import annotations

import asyncio
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from chronicle.api.agent_routes import router as agent_router
from chronicle.api.power_routes import router as power_router
from chronicle.api.routes import router as v1_router
from chronicle.api.studio_routes import router as studio_router
from chronicle.config import Settings, get_settings
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.usage import backfill_all_historical_jobs
from chronicle.core.vps_worker import vps_extractor_loop
from chronicle.db.database import Database


class _NoCacheStaticFiles(StaticFiles):
    """Serve Studio UI assets with no-store headers so updates are never stale behind Cloudflare/browser cache."""

    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        return resp


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    embed_client: EmbeddingClient | None = None,
) -> FastAPI:
    """Create and configure the Chronicle FastAPI application."""
    cfg = settings or get_settings()
    database = db or Database(cfg.db_path)
    database.init_db()
    try:
        backfill_all_historical_jobs(database)
    except Exception:
        pass

    if embed_client is None and cfg.embed_url:
        emb: EmbeddingClient | None = EmbeddingClient(
            url=cfg.embed_url,
            model=cfg.embed_model,
            api_key=cfg.embed_api_key,
            dim=cfg.embed_dim,
            timeout_sec=cfg.embed_timeout_sec,
        )
    else:
        emb = embed_client

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        worker_task = None
        if cfg.vps_extractor_enabled and cfg.extractor_url.strip():
            worker_task = asyncio.create_task(vps_extractor_loop(app_inst))
        try:
            yield
        finally:
            if worker_task is not None:
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(title="Chronicle Memory System", version="0.4.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = database
    app.state.embed_client = emb

    @app.middleware("http")
    async def bearer_auth_middleware(request: Request, call_next):
        path = request.url.path
        if (
            request.method == "OPTIONS"
            or path in ("/", "/health", "/favicon.ico", "/ui")
            or path.startswith("/ui/")
        ):
            return await call_next(request)
        token = cfg.api_token.strip()
        if token:
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                return JSONResponse(status_code=401, content={"detail": "Missing Bearer token"})
            provided = auth[7:].strip()
            if not hmac.compare_digest(provided, token):
                return JSONResponse(status_code=403, content={"detail": "Invalid Bearer token"})
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost|tauri\.localhost)(:\d+)?$|^tauri://localhost$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "chronicle", "version": "0.4.0"}

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui/")

    app.include_router(v1_router)
    app.include_router(studio_router)
    app.include_router(power_router)
    app.include_router(agent_router)

    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.is_dir():
        app.mount("/ui", _NoCacheStaticFiles(directory=str(ui_dir), html=True), name="studio-ui")

    return app


app = create_app()
