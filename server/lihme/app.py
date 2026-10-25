"""FastAPI application factory."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from lihme.api.openai import error_response, router
from lihme.chat_service import AppState
from lihme.config import Settings
from lihme.runtime import make_runtime
from lihme.runtime.base import ModelRuntime
from lihme.runtime.gate import RuntimeGate
from lihme.store.db import connect, migrate

log = logging.getLogger(__name__)


def create_app(settings: Settings, runtime: ModelRuntime | None = None) -> FastAPI:
    conn = connect(settings.db_path)
    try:
        migrate(conn, backup_dir=settings.data_dir / "backups")
    finally:
        conn.close()
    state = AppState(settings, runtime or make_runtime(settings), RuntimeGate(), settings.db_path)
    lock = settings.data_dir / "serve.lock"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if lock.exists():
            log.warning("overwriting stale %s", lock)
        lock.write_text(str(os.getpid()))
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)

    app = FastAPI(title="LIHME", lifespan=lifespan)
    app.state.lihme = state

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_request, exc):
        return error_response(400, "invalid request body", "invalid_request_error")

    app.include_router(router)
    return app
