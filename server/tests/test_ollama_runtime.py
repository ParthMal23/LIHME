import json
import threading

import httpx
import pytest
import respx

from lihme.runtime import make_runtime
from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError, NotSupported
from lihme.runtime.fake import FakeRuntime
from lihme.runtime.ollama import OllamaRuntime

URL = "http://localhost:11434"
MSGS = [ChatMessage("user", "hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def _rt(settings):
    return OllamaRuntime(settings)


def _ndjson(parts):
    lines = [json.dumps({"message": {"content": p}, "done": False}) for p in parts]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    return "\n".join(lines) + "\n"


@respx.mock
def test_stream_chat_parses_ndjson(settings):
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, text=_ndjson(["a", "b", "c"])))
    assert list(_rt(settings).stream_chat(MSGS, max_tokens=8, temperature=0.0)) == ["a", "b", "c"]


@respx.mock
def test_stream_chat_cancel(settings):
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, text=_ndjson(["a", "b"])))
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        list(_rt(settings).stream_chat(MSGS, max_tokens=8, temperature=0.0, cancel=ev))


@respx.mock
def test_complete_json_ok_and_sends_schema(settings):
    route = respx.post(f"{URL}/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": '{"a": "x"}'}})
    )
    assert _rt(settings).complete_json(MSGS, SCHEMA, max_tokens=8) == {"a": "x"}
    body = json.loads(route.calls[0].request.content)
    assert body["format"] == SCHEMA and body["stream"] is False


@respx.mock
@pytest.mark.parametrize("content", ["nope", '{"b": 1}'])
def test_complete_json_bad_output_raises(settings, content):
    respx.post(f"{URL}/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": content}})
    )
    with pytest.raises(JsonOutputError):
        _rt(settings).complete_json(MSGS, SCHEMA, max_tokens=8)


@respx.mock
def test_complete_json_http_error_raises(settings):
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(500))
    with pytest.raises(JsonOutputError):
        _rt(settings).complete_json(MSGS, SCHEMA, max_tokens=8)


@respx.mock
def test_embed_sends_prefix(settings):
    route = respx.post(f"{URL}/api/embed").mock(
        return_value=httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})
    )
    out = _rt(settings).embed(["hello"], "document")
    body = json.loads(route.calls[0].request.content)
    assert body["input"][0].startswith("search_document: ")
    assert out == [[0.6, 0.8]]


def test_kv_not_supported(settings, tmp_path):
    rt = _rt(settings)
    assert rt.supports_kv is False
    with pytest.raises(NotSupported):
        rt.save_prefix(MSGS, tmp_path / "x")
    with pytest.raises(NotSupported):
        rt.load_prefix(tmp_path / "x")


def test_make_runtime_fake_and_invalid(settings):
    assert isinstance(make_runtime(settings), FakeRuntime)
    from dataclasses import replace

    with pytest.raises(ValueError):
        make_runtime(replace(settings, runtime="bogus"))
