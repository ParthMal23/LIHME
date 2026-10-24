from __future__ import annotations

import threading
from collections import deque
from contextlib import contextmanager


class RuntimeGate:
    """One holder at a time; foreground is FIFO and preempts a background holder."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._held = False
        self._bg_event: threading.Event | None = None
        self._queue: deque[object] = deque()

    @contextmanager
    def foreground(self):
        ticket = object()
        with self._cond:
            self._queue.append(ticket)
            if self._bg_event is not None:
                self._bg_event.set()
            while self._held or self._queue[0] is not ticket:
                self._cond.wait()
            self._queue.popleft()
            self._held = True
        try:
            yield
        finally:
            with self._cond:
                self._held = False
                self._cond.notify_all()

    @contextmanager
    def background(self):
        event = threading.Event()
        with self._cond:
            # ponytail: background yields to any queued foreground, can starve under constant load
            while self._held or self._queue:
                self._cond.wait()
            self._held = True
            self._bg_event = event
        try:
            yield event
        finally:
            with self._cond:
                self._bg_event = None
                self._held = False
                self._cond.notify_all()
