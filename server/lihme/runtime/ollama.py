from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import httpx

from lihme.config import Settings
from lihme.runtime._util import _check_schema, _normalise
from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError, NotSupported, RuntimeFailure

_EMBED_MODEL = "nomic-embed-text"


def _dicts(messages: Sequence[ChatMessage]) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


class OllamaRuntime:
    embed_dims = 768
    supports_kv = False

    def __init__(self, settings: Settings) -> None:
        self._url = settings.ollama_url.rstrip("/")
        self._threads = settings.n_threads
        self._client = httpx.Client(timeout=httpx.Timeout(600.0, connect=5.0))
        self.model_id = settings.ollama_model

    def _body(self, messages, *, max_tokens: int, temperature: float, **extra) -> dict:
        return {
            "model": self.model_id, "messages": _dicts(messages),
            "options": {"num_predict": max_tokens, "temperature": temperature,
                        "num_thread": self._threads},
            **extra,
        }

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        body = self._body(messages, max_tokens=max_tokens, temperature=temperature, stream=True)
        return self._stream(body, cancel)

    def _stream(self, body: dict, cancel: threading.Event | None) -> Iterator[str]:
        """Yield content deltas of a streamed /api/chat; closing the response stops generation."""
        try:
            with self._client.stream("POST", f"{self._url}/api/chat", json=body) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel is not None and cancel.is_set():
                        resp.close()
                        raise Cancelled()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "error" in obj:
                        raise RuntimeFailure(f"ollama error: {obj['error']}")
                    text = obj.get("message", {}).get("content")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise RuntimeFailure(f"ollama request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeFailure(f"malformed ollama stream line: {exc}") from exc

    def complete_json(
        self,
        messages: Sequence[ChatMessage],
        schema: dict,
        *,
        max_tokens: int,
        cancel: threading.Event | None = None,
    ) -> dict:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        body = self._body(messages, max_tokens=max_tokens, temperature=0.0,
                          stream=True, format=schema)
        text = "".join(self._stream(body, cancel))  # RuntimeFailure propagates: transient
        try:
            obj = json.loads(text)
        except ValueError as exc:
            raise JsonOutputError(f"ollama JSON completion failed: {exc}") from exc
        _check_schema(obj, schema)
        return obj

    def embed(
        self, texts: Sequence[str], kind: Literal["query", "document"]
    ) -> list[list[float]]:
        prefix = f"search_{kind}: "
        try:
            resp = self._client.post(
                f"{self._url}/api/embed",
                json={"model": _EMBED_MODEL, "input": [prefix + t for t in texts]},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeFailure(f"ollama embed failed: {exc}") from exc
        return [_normalise(v) for v in resp.json()["embeddings"]]

    def count_tokens(self, text: str) -> int:
        # ponytail: ~4 chars/token estimate; Ollama has no tokenize endpoint
        return max(1, len(text) // 4)

    def save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        raise NotSupported("ollama runtime has no KV cache control")

    def load_prefix(self, path: Path) -> int:
        raise NotSupported("ollama runtime has no KV cache control")
