from __future__ import annotations

from lihme.config import Settings
from lihme.runtime.base import ModelRuntime


def make_runtime(settings: Settings) -> ModelRuntime:
    """Build the runtime named by settings.runtime; imports are lazy."""
    if settings.runtime == "fake":
        from lihme.runtime.fake import FakeRuntime

        return FakeRuntime()
    if settings.runtime == "llamacpp":
        from lihme.runtime.llamacpp import LlamaCppRuntime

        return LlamaCppRuntime(settings)
    if settings.runtime == "ollama":
        from lihme.runtime.ollama import OllamaRuntime

        return OllamaRuntime(settings)
    raise ValueError(f"invalid runtime: {settings.runtime!r}")
