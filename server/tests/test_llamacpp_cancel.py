"""Fast tests for LlamaCppRuntime cancel and warm-state logic, against a stub Llama (no model)."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from lihme.runtime.base import Cancelled, ChatMessage
from lihme.runtime.llamacpp import LlamaCppRuntime, _collect, _prefill

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
MSGS = [ChatMessage("user", "hi")]


class _StubLlama:
    def __init__(self, chunks=('{"a": ', '"x"}'), on_chunk=None):
        self.chunks, self.on_chunk = chunks, on_chunk
        self.n_tokens, self.input_ids = 0, np.zeros(256, dtype=np.intc)
        self.scores = np.zeros((4, 3), dtype=np.single)
        self.evals, self.calls, self.loaded = [], [], []

    @property
    def _input_ids(self):
        return self.input_ids[: self.n_tokens]

    @staticmethod
    def longest_token_prefix(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def eval(self, toks):
        self.evals = [*self.evals, list(toks)]
        self.input_ids[self.n_tokens: self.n_tokens + len(toks)] = toks
        self.n_tokens += len(toks)

    def create_chat_completion(self, **kw):
        self.calls = [*self.calls, kw]

        def gen():
            for i, c in enumerate(self.chunks):
                if self.on_chunk:
                    self.on_chunk(i)
                yield {"choices": [{"delta": {"content": c}}]}
        return gen()

    def save_state(self):
        return SimpleNamespace(input_ids=self.input_ids.copy(), n_tokens=self.n_tokens,
                               llama_state=b"s", llama_state_size=1, seed=0)

    def load_state(self, st):
        self.loaded = [*self.loaded, st.n_tokens]
        self.input_ids, self.n_tokens = st.input_ids.copy(), st.n_tokens


def _rt(llm, tokens=tuple(range(10))):
    rt = LlamaCppRuntime.__new__(LlamaCppRuntime)
    rt._chat, rt._n_ctx, rt._chat_lock, rt.model_id = llm, 4096, threading.Lock(), "stub"
    rt._fg_state, rt._bg_dirty = None, False
    rt._render_tokens = lambda messages, generation_prompt=False: list(tokens)
    return rt


def test_collect_joins_deltas():
    chunks = [{"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"content": "ab"}}]}]
    assert _collect(iter(chunks), None) == "ab"


def test_collect_cancel_mid_stream():
    ev = threading.Event()

    def chunks():
        yield {"choices": [{"delta": {"content": "a"}}]}
        ev.set()
        yield {"choices": [{"delta": {"content": "b"}}]}
        raise AssertionError("kept generating after cancel")

    with pytest.raises(Cancelled):
        _collect(chunks(), ev)


def test_prefill_slices_and_leaves_last_token():
    llm = _StubLlama()
    _prefill(llm, list(range(10)), None, slice_=4)
    assert llm.evals == [[0, 1, 2, 3], [4, 5, 6, 7], [8]] and llm.n_tokens == 9


def test_prefill_reuses_cached_prefix():
    llm = _StubLlama()
    llm.eval([0, 1, 2, 3, 99, 98])
    _prefill(llm, list(range(8)), None, slice_=4)
    assert llm.evals[-1] == [4, 5, 6] and list(llm._input_ids) == list(range(7))


def test_prefill_cancel_between_slices():
    llm, ev = _StubLlama(), threading.Event()
    real = llm.eval

    def eval_then_cancel(toks):
        real(toks)
        ev.set()

    llm.eval = eval_then_cancel
    with pytest.raises(Cancelled):
        _prefill(llm, list(range(10)), ev, slice_=4)
    assert llm.evals == [[0, 1, 2, 3]]


def test_complete_json_streams_with_grammar():
    llm = _StubLlama()
    assert _rt(llm).complete_json(MSGS, SCHEMA, max_tokens=8) == {"a": "x"}
    kw = llm.calls[0]
    assert kw["stream"] is True and kw["response_format"] == {"type": "json_object", "schema": SCHEMA}
    assert kw["temperature"] == 0.0 and kw["max_tokens"] == 8


def test_complete_json_cancel_mid_stream():
    ev = threading.Event()
    llm = _StubLlama(chunks=("{", '"a"', ': "x"}'), on_chunk=lambda i: i == 1 and ev.set())
    with pytest.raises(Cancelled):
        _rt(llm).complete_json(MSGS, SCHEMA, max_tokens=8, cancel=ev)


def test_foreground_state_saved_once_and_restored():
    llm = _StubLlama(chunks=('{"a": "x"}',))
    rt = _rt(llm)
    llm.eval([7, 7, 7])  # a warm conversation
    rt.complete_json(MSGS, SCHEMA, max_tokens=8)
    rt.complete_json(MSGS, SCHEMA, max_tokens=8)  # second background call: no new snapshot
    assert rt._fg_state["n_tokens"] == 3
    list(rt.stream_chat(MSGS, max_tokens=4, temperature=0.0))
    assert llm.loaded == [3] and rt._fg_state is None and not rt._bg_dirty
    list(rt.stream_chat(MSGS, max_tokens=4, temperature=0.0))
    assert llm.loaded == [3]  # no background since: nothing to restore


def test_no_restore_without_background():
    llm = _StubLlama()
    list(_rt(llm).stream_chat(MSGS, max_tokens=4, temperature=0.0))
    assert llm.loaded == []


def test_restore_failure_resets_and_clears_flags():
    llm = _StubLlama(chunks=('{"a": "x"}',))
    resets = []
    llm.reset = lambda: resets.append(1)

    def broken(_st):
        raise RuntimeError("Failed to set llama state data")

    llm.load_state = broken
    rt = _rt(llm)
    llm.eval([7, 7, 7])
    rt.complete_json(MSGS, SCHEMA, max_tokens=8)
    assert list(rt.stream_chat(MSGS, max_tokens=4, temperature=0.0)) == ['{"a": "x"}']
    assert resets == [1] and rt._fg_state is None and not rt._bg_dirty
