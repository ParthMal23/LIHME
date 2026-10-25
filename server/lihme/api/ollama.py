"""Ollama-compatible routes: /api/chat, /api/generate, /api/tags, /api/version."""

import json
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from importlib.metadata import version

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from lihme.api.common import (build_request, convert_messages, max_tokens_of, respond,
                              temperature_of)
from lihme.chat_service import ChatRequest
from lihme.runtime.base import ChatMessage

router = APIRouter()
NDJSON = "application/x-ndjson"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


async def _json_body(request: Request):
    """Ollama clients often omit Content-Type, so parse the raw body ourselves."""
    try:
        body = json.loads(await request.body())
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _parse(body: dict, request: Request, messages: list[ChatMessage]) -> ChatRequest:
    options = body.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("'options' must be an object")
    if options.get("num_predict") in (-1, -2):  # Ollama's "unlimited" / "fill context": use our default
        options = {k: v for k, v in options.items() if k != "num_predict"}
    return build_request(
        request, messages, stream=body.get("stream", True) is not False,  # Ollama streams by default
        max_tokens=max_tokens_of(options, "num_predict", "options.num_predict"),
        temperature=temperature_of(options, label="options.temperature"))


def _chat_messages(body: dict) -> list[ChatMessage]:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    return convert_messages(raw)


def _generate_messages(body: dict) -> list[ChatMessage]:
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("'prompt' must be a non-empty string")
    system = body.get("system")
    head = [ChatMessage("system", system)] if isinstance(system, str) and system else []
    return [*head, ChatMessage("user", prompt)]


def _line(obj: dict) -> str:
    return json.dumps(obj) + "\n"


def _stream(chunks: Iterator[str], first: str | None, frame: Callable[[str, bool], dict]) -> Iterator[str]:
    try:
        if first is not None:
            yield _line(frame(first, False))
        for token in chunks:
            yield _line(frame(token, False))
        yield _line(frame("", True))
    except Exception as exc:  # the stream has started, so report the failure in-band
        yield _line({"error": str(exc) or type(exc).__name__})


def _serve(request: Request, body: dict | None, to_messages, field: str):
    if body is None:
        return _error(400, "request body must be a JSON object")
    try:
        req = _parse(body, request, to_messages(body))
    except ValueError as exc:
        return _error(400, str(exc))

    def frame(text: str, done: bool) -> dict:
        content = {"message": {"role": "assistant", "content": text}} if field == "message" \
            else {"response": text}
        return {"model": "lihme", "created_at": _now(), **content, "done": done,
                **({"done_reason": "stop"} if done else {})}

    return respond(request.app.state.lihme, req, media_type=NDJSON,
                   stream_body=lambda chunks, first: _stream(chunks, first, frame),
                   reply=lambda text: frame(text, True),
                   fail=lambda status, msg, _exc: _error(status, msg))


@router.post("/api/chat")
def chat(request: Request, body=Depends(_json_body)):
    return _serve(request, body, _chat_messages, "message")


@router.post("/api/generate")
def generate(request: Request, body=Depends(_json_body)):
    return _serve(request, body, _generate_messages, "response")


@router.get("/api/tags")
def tags(request: Request):
    stamp = _now()
    names = ["lihme", request.app.state.lihme.runtime.model_id]
    return {"models": [{"name": n, "model": n, "modified_at": stamp, "size": 0, "digest": "",
                        "details": {}} for n in names]}


@router.get("/api/version")
def api_version():
    return {"version": version("lihme")}
