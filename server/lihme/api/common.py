"""Request parsing and stream handling shared by the OpenAI and Ollama adapters."""

from collections.abc import Callable, Iterator

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from lihme.chat_service import AppState, ChatRequest, handle_chat
from lihme.runtime.base import ChatMessage, RuntimeFailure

ROLES = ("system", "user", "assistant")


def text_of(content) -> str:
    if isinstance(content, list):  # multimodal parts: keep text, ignore the rest
        return " ".join(p["text"] for p in content
                        if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def convert_messages(raw: list) -> list[ChatMessage]:
    out = []
    for m in raw:
        role = m.get("role") if isinstance(m, dict) else None
        if role == "developer":
            role = "system"
        if role == "tool":  # tool results are not part of the remembered conversation
            continue
        if role not in ROLES:
            raise ValueError(f"each message needs a role in {list(ROLES)}")
        text = text_of(m.get("content"))
        if role == "assistant" and not text:  # tool_calls-only turn
            continue
        out.append(ChatMessage(role, text))
    return out


def number(body: dict, key: str, cast, ok, default, rule: str, label: str | None = None):
    if body.get(key) is None:
        return default
    try:
        value = cast(body[key])
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"'{label or key}' must be {rule}") from None
    if not ok(value):
        raise ValueError(f"'{label or key}' must be {rule}")
    return value


def max_tokens_of(body: dict, key: str, label: str | None = None):
    return number(body, key, int, lambda v: v > 0, None, "a positive integer", label)


def temperature_of(body: dict, key: str = "temperature", label: str | None = None):
    return number(body, key, float, lambda v: 0 <= v <= 2, 0.7, "between 0 and 2", label)


def build_request(request: Request, messages: list[ChatMessage], *, stream: bool,
                  max_tokens: int | None, temperature: float) -> ChatRequest:
    if all(m.role == "system" for m in messages):
        raise ValueError("request has no non-system messages")
    return ChatRequest(
        client=request.headers.get("user-agent") or "unknown", messages=messages,
        stream=stream,
        max_tokens=None if max_tokens is None else min(max_tokens, request.app.state.lihme.settings.n_ctx),
        temperature=temperature,
        session_header=request.headers.get("x-lihme-session"),
    )


def error_kind(exc: Exception) -> str:
    return "runtime_error" if isinstance(exc, RuntimeFailure) else "server_error"


class GatedStreamingResponse(StreamingResponse):
    """Closes the reply generators when the response ends, however it ends.

    Starlette never closes a sync iterator on disconnect; without this the runtime
    gate would stay held until garbage collection."""

    def __init__(self, content, closers, **kwargs) -> None:
        super().__init__(content, **kwargs)
        self._closers = closers

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await run_in_threadpool(lambda: [c.close() for c in self._closers])


def respond(state: AppState, req: ChatRequest, *, media_type: str,
            stream_body: Callable[[Iterator[str], str | None], Iterator[str]],
            reply: Callable[[str], object],
            fail: Callable[[int, str, Exception], object]):
    """Run the chat. Streaming primes the first token so pre-generation failures become 502/500."""
    chunks = handle_chat(state, req)
    try:
        if req.stream:
            first = next(chunks, None)
            body_iter = stream_body(chunks, first)
            return GatedStreamingResponse(body_iter, (body_iter, chunks), media_type=media_type)
        full = "".join(chunks)
    except Exception as exc:
        chunks.close()
        return fail(502 if isinstance(exc, RuntimeFailure) else 500, str(exc) or type(exc).__name__, exc)
    return reply(full)
