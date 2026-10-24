from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError, NotSupported

_DIMS = 768
_WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    # crude plural strip so "lives"/"live" share a bucket
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


class FakeRuntime:
    model_id = "fake"
    embed_dims = _DIMS
    supports_kv = False

    def __init__(
        self,
        chat_replies: Sequence[str] = (),
        json_replies: Sequence[dict | str] = (),
        token_delay: float = 0.0,
    ) -> None:
        self._chat = list(chat_replies)
        self._json = list(json_replies)
        self._delay = token_delay
        self._lock = threading.Lock()
        self.calls: list[tuple[str, tuple]] = []

    def _pop(self, queue: list, default):
        with self._lock:
            return queue.pop(0) if queue else default

    def stream_chat(self, messages, *, max_tokens, temperature, cancel=None) -> Iterator[str]:
        self.calls.append(("stream_chat", (tuple(messages), max_tokens, temperature)))
        words = self._pop(self._chat, "ok").split(" ")
        for i, word in enumerate(words[:max_tokens]):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if self._delay:
                time.sleep(self._delay)
            yield word if i == 0 else " " + word
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    def complete_json(self, messages, schema, *, max_tokens, cancel=None) -> dict:
        self.calls.append(("complete_json", (tuple(messages), schema, max_tokens)))
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        reply = self._pop(self._json, {})
        if isinstance(reply, dict):
            return dict(reply)
        try:
            out = json.loads(reply)
        except json.JSONDecodeError as exc:
            raise JsonOutputError(str(exc)) from exc
        if not isinstance(out, dict):
            raise JsonOutputError("expected a JSON object")
        return out

    def embed(self, texts: Sequence[str], kind: Literal["query", "document"]) -> list[list[float]]:
        self.calls.append(("embed", (tuple(texts), kind)))
        return [self._embed_one(t) for t in texts]

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        vec = [0.0] * _DIMS
        for w in _WORD.findall(text.lower()):
            h = int.from_bytes(hashlib.sha256(_stem(w).encode()).digest()[:4], "big")
            vec[h % _DIMS] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0], norm = 1.0, 1.0
        return [x / norm for x in vec]

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        raise NotSupported("fake runtime has no KV cache")

    def load_prefix(self, path: Path) -> int:
        raise NotSupported("fake runtime has no KV cache")
