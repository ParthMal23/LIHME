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
_STILL_ACTIVE = 259


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
        try:
            yield
        finally:
            _release_lock(lock)

    app = FastAPI(title="LIHME", lifespan=lifespan)
    app.state.lihme = state

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_request, exc):
        return error_response(400, "invalid request body", "invalid_request_error")

    app.include_router(router)
    return app
