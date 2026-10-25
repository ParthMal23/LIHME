"""OpenAI-compatible routes: /v1/chat/completions, /v1/models, /health."""

import json
import time
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from lihme.api.common import (build_request, convert_messages, error_kind, max_tokens_of, respond,
                              temperature_of)
from lihme.chat_service import ChatRequest

router = APIRouter()


def error_body(message: str, kind: str) -> dict:
    return {"error": {"message": message, "type": kind}}


def error_response(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(error_body(message, kind), status_code=status)


def parse_request(body: dict, request: Request) -> ChatRequest:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    return build_request(request, convert_messages(raw), stream=bool(body.get("stream")),
                         max_tokens=max_tokens_of(body, "max_tokens"), temperature=temperature_of(body))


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
        yield _data(error_body(str(exc), error_kind(exc)))
    yield "data: [DONE]\n\n"


@router.post("/v1/chat/completions")
def chat_completions(request: Request, body: dict = Body(...)):
    try:
        req = parse_request(body, request)
    except ValueError as exc:
        return error_response(400, str(exc), "invalid_request_error")
    state = request.app.state.lihme
    meta = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": "lihme"}

    def reply(text: str) -> dict:
        count = state.runtime.count_tokens
        prompt_tokens = sum(count(m.content) for m in req.messages)
        done = count(text)
        return {**meta, "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": done,
                          "total_tokens": prompt_tokens + done}}

    return respond(state, req, media_type="text/event-stream",
                   stream_body=lambda chunks, first: _sse(chunks, first, meta), reply=reply,
                   fail=lambda status, msg, exc: error_response(status, msg, error_kind(exc)))


@router.get("/v1/models")
def list_models(request: Request):
    ids = ["lihme", request.app.state.lihme.runtime.model_id]
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "lihme"} for i in ids]}


@router.get("/health")
def health():
    return {"status": "ok"}
