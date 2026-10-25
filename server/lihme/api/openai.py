"""OpenAI-compatible routes: /v1/chat/completions, /v1/models, /health."""

import json
import time
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, StreamingResponse

from lihme.chat_service import ChatRequest, handle_chat
from lihme.runtime.base import ChatMessage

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


def parse_request(body: dict, request: Request) -> ChatRequest:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    messages = []
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise ValueError(f"each message needs a role in {list(ROLES)}")
        messages.append(ChatMessage(m["role"], _text(m.get("content"))))
    if all(m.role == "system" for m in messages):
        raise ValueError("request has no non-system messages")
    try:
        max_tokens = int(body["max_tokens"]) if body.get("max_tokens") else None
        temperature = float(body.get("temperature", 0.7))
    except (TypeError, ValueError):
        raise ValueError("'max_tokens' and 'temperature' must be numbers") from None
    return ChatRequest(
        client=request.headers.get("user-agent") or "unknown", messages=messages,
        stream=bool(body.get("stream")), max_tokens=max_tokens, temperature=temperature,
        session_header=request.headers.get("x-lihme-session"),
    )


def _data(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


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
        yield _data(error_body(str(exc), "runtime_error"))
    finally:
        chunks.close()  # releases the gate if the client went away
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
            return StreamingResponse(_sse(chunks, first, meta), media_type="text/event-stream")
        reply = "".join(chunks)
    except Exception as exc:
        chunks.close()
        return error_response(502, str(exc) or type(exc).__name__, "runtime_error")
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
