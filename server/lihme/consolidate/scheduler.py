"""Idle scheduler: run a job once the server has been quiet for `idle_seconds`."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)


class IdleScheduler:
    """Daemon thread. `touch()` (called on every chat request) re-arms the idle timer.
    When idle >= idle_seconds the job runs, but only if `has_work()` is true; then the
    scheduler disarms until the next touch (so a failing job cannot spin)."""

    def __init__(self, idle_seconds: float, run: Callable[[], object],
                 has_work: Callable[[], bool] = lambda: True) -> None:
        self._idle = idle_seconds
        self._run = run
        self._has_work = has_work
        self._cond = threading.Condition()
        self._last = time.monotonic()
        self._armed = True  # first run happens after one idle period, for work left from earlier
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="lihme-idle", daemon=True)
        self._thread.start()

    def touch(self) -> None:
        with self._cond:
            self._last = time.monotonic()
            self._armed = True
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stopped:
                    if not self._armed:
                        self._cond.wait()
                        continue
                    due = self._last + self._idle - time.monotonic()
                    if due <= 0:
                        break
                    self._cond.wait(due)
                if self._stopped:
                    return
                self._armed = False  # a touch during the run re-arms
            try:
                if self._has_work():
                    self._run()
            except Exception:
                log.exception("idle consolidation failed")
