"""OpenAI-compatible routes: /v1/chat/completions, /v1/models, /health."""

import json
import time
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Body, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from lihme.chat_service import ChatRequest, handle_chat
from lihme.runtime.base import ChatMessage, RuntimeFailure

router = APIRouter()
ROLES = ("system", "user", "assistant")


def error_body(message: str, kind: str) -> dict:
    return {"error": {"message": message, "type": kind}}


def error_response(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(error_body(message, kind), status_code=status)


def _text(content) -> str:
    if isinstance(content, list):  # multimodal parts: keep text, ignore the rest
        return " ".join(p["text"] for p in content
                        if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def _messages(raw: list) -> list[ChatMessage]:
    out = []
    for m in raw:
        role = m.get("role") if isinstance(m, dict) else None
        if role == "developer":
            role = "system"
        if role == "tool":  # tool results are not part of the remembered conversation
            continue
        if role not in ROLES:
            raise ValueError(f"each message needs a role in {list(ROLES)}")
        text = _text(m.get("content"))
        if role == "assistant" and not text:  # tool_calls-only turn
            continue
        out.append(ChatMessage(role, text))
    return out


def _number(body: dict, key: str, cast, ok, default, rule: str):
    if body.get(key) is None:
        return default
    try:
        value = cast(body[key])
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be {rule}") from None
    if not ok(value):
        raise ValueError(f"'{key}' must be {rule}")
    return value


def parse_request(body: dict, request: Request) -> ChatRequest:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    messages = _messages(raw)
    if all(m.role == "system" for m in messages):
        raise ValueError("request has no non-system messages")
    max_tokens = _number(body, "max_tokens", int, lambda v: v > 0, None, "a positive integer")
    temperature = _number(body, "temperature", float, lambda v: 0 <= v <= 2, 0.7, "between 0 and 2")
    return ChatRequest(
        client=request.headers.get("user-agent") or "unknown", messages=messages,
        stream=bool(body.get("stream")), max_tokens=max_tokens, temperature=temperature,
        session_header=request.headers.get("x-lihme-session"),
    )


def _data(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def _error_kind(exc: Exception) -> str:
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


def _sse(chunks: Iterator[str], first: str | None, meta: dict) -> Iterator[str]:
    def frame(delta: dict, finish: str | None = None) -> str:
        return _data({**meta, "object": "chat.completion.chunk",
                      "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    try:
        yield frame({"role": "assistant", "content": first or ""})
        for token in chunks:
            yield frame({"content": token})
        yield frame({}, "stop")
    except Exception as exc:  # the stream has started, so report the failure in-band
        yield _data(error_body(str(exc), _error_kind(exc)))
    yield "data: [DONE]\n\n"


@router.post("/v1/chat/completions")
def chat_completions(request: Request, body: dict = Body(...)):
    try:
        req = parse_request(body, request)
    except ValueError as exc:
        return error_response(400, str(exc), "invalid_request_error")
    state = request.app.state.lihme
    meta = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": "lihme"}
    chunks = handle_chat(state, req)
    try:
        if req.stream:  # prime: pull the first token so pre-generation failures become a 502
            first = next(chunks, None)
            body_iter = _sse(chunks, first, meta)
            return GatedStreamingResponse(body_iter, (body_iter, chunks), media_type="text/event-stream")
        reply = "".join(chunks)
    except Exception as exc:
        chunks.close()
        status = 502 if isinstance(exc, RuntimeFailure) else 500
        return error_response(status, str(exc) or type(exc).__name__, _error_kind(exc))
    count = state.runtime.count_tokens
    prompt_tokens = sum(count(m.content) for m in req.messages)
    done = count(reply)
    return {**meta, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": done,
                      "total_tokens": prompt_tokens + done}}


@router.get("/v1/models")
def list_models(request: Request):
    ids = ["lihme", request.app.state.lihme.runtime.model_id]
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "lihme"} for i in ids]}


@router.get("/health")
def health():
    return {"status": "ok"}
