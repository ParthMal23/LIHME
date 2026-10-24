import math
import threading

import pytest

from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError, NotSupported
from lihme.runtime.fake import FakeRuntime

MSGS = [ChatMessage("user", "hi")]


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_embed_similarity():
    rt = FakeRuntime()
    a, b, c = rt.embed(
        ["my sister lives in pune", "where does my sister live", "favorite movie is inception"],
        "document",
    )
    assert cos(a, b) > cos(a, c)
    for v in (a, b, c):
        assert len(v) == 768
        assert abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-6


def test_json_reply_string_raises():
    rt = FakeRuntime(json_replies=["{not json"])
    with pytest.raises(JsonOutputError):
        rt.complete_json(MSGS, {}, max_tokens=10)


def test_json_reply_dict_and_order():
    rt = FakeRuntime(json_replies=[{"a": 1}, {"a": 2}])
    assert rt.complete_json(MSGS, {}, max_tokens=10) == {"a": 1}
    assert rt.complete_json(MSGS, {}, max_tokens=10) == {"a": 2}
    assert [c[0] for c in rt.calls] == ["complete_json", "complete_json"]


def test_stream_replies_and_tokens():
    rt = FakeRuntime(chat_replies=["hello big world"])
    assert "".join(rt.stream_chat(MSGS, max_tokens=10, temperature=0)) == "hello big world"
    assert rt.count_tokens("a b c") == 3


def test_stream_cancel():
    rt = FakeRuntime(chat_replies=["one two three four"], token_delay=0.01)
    cancel = threading.Event()
    gen = rt.stream_chat(MSGS, max_tokens=10, temperature=0, cancel=cancel)
    next(gen)
    cancel.set()
    with pytest.raises(Cancelled):
        list(gen)


def test_kv_not_supported(tmp_path):
    rt = FakeRuntime()
    assert rt.supports_kv is False
    with pytest.raises(NotSupported):
        rt.save_prefix(MSGS, tmp_path / "p")
    with pytest.raises(NotSupported):
        rt.load_prefix(tmp_path / "p")
