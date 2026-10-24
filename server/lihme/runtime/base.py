from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class JsonOutputError(Exception):
    """Model output did not parse or validate against the schema."""


class Cancelled(Exception):
    """Generation was cancelled via the cancel event."""


class RuntimeFailure(Exception):
    """The model backend failed (HTTP error, in-stream error, malformed output)."""


class NotSupported(Exception):
    """Operation not supported by this runtime."""


class ModelRuntime(Protocol):
    model_id: str
    embed_dims: int
    supports_kv: bool

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]: ...

    def complete_json(
        self,
        messages: Sequence[ChatMessage],
        schema: dict,
        *,
        max_tokens: int,
        cancel: threading.Event | None = None,
    ) -> dict: ...

    def embed(
        self, texts: Sequence[str], kind: Literal["query", "document"]
    ) -> list[list[float]]: ...

    def count_tokens(self, text: str) -> int: ...

    def save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int: ...

    def load_prefix(self, path: Path) -> int: ...
