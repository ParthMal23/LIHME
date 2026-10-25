"""FastAPI application factory."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from lihme.api import ollama, openai
from lihme.chat_service import AppState
from lihme.consolidate.scheduler import IdleScheduler
from lihme.consolidate.worker import has_work, run_consolidation
from lihme.config import Settings
from lihme.proc import pid_alive
from lihme.runtime import make_runtime
from lihme.runtime.base import ModelRuntime
from lihme.runtime.gate import RuntimeGate
from lihme.store.db import connect, migrate

log = logging.getLogger(__name__)
def _claim_lock(lock) -> None:
    if lock.exists():
        text = lock.read_text().strip()
        pid = int(text) if text.isdigit() else 0
        if pid_alive(pid):
            raise RuntimeError(f"another lihme server is running (pid {pid}); remove {lock} if it is not")
        log.warning("overwriting stale %s (pid %s)", lock, text)
    lock.write_text(str(os.getpid()))


def _release_lock(lock) -> None:
    try:
        if lock.read_text().strip() == str(os.getpid()):
            lock.unlink()
    except FileNotFoundError:
        pass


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
        _claim_lock(lock)
        scheduler = IdleScheduler(
            settings.idle_seconds,
            lambda: run_consolidation(settings.db_path, state.runtime, state.gate, settings),
            has_work=lambda: has_work(settings.db_path))
        state.on_activity = scheduler.touch
        try:
            yield
        finally:
            state.on_activity = lambda: None
            with state.gate.foreground():  # preempts and cancels an in-flight background run
                pass
            scheduler.stop()
            _release_lock(lock)

    app = FastAPI(title="LIHME", lifespan=lifespan)
    app.state.lihme = state

    @app.exception_handler(RequestValidationError)
    async def _bad_request(request, exc):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": "invalid request body"}, status_code=400)
        return openai.error_response(400, "invalid request body", "invalid_request_error")

    app.include_router(openai.router)
    app.include_router(ollama.router)
    return app
