from __future__ import annotations

import json
import logging
import pickle
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

from lihme.config import Settings
from lihme.runtime._util import _check_schema, _normalise
from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError, NotSupported


def _dicts(messages: Sequence[ChatMessage]) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]

log = logging.getLogger(__name__)

PREFILL_SLICE = 64  # prompt tokens evaluated between cancel checks (about 2.4 s at 27 tok/s)


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _collect(chunks, cancel: threading.Event | None) -> str:
    """Join streamed chat-completion deltas, checking cancel before every chunk."""
    parts: list[str] = []
    try:
        for chunk in chunks:
            _check(cancel)
            text = chunk["choices"][0]["delta"].get("content")
            if text:
                parts = [*parts, text]
    finally:
        getattr(chunks, "close", lambda: None)()
    return "".join(parts)


def _prefill(llm, tokens: Sequence[int], cancel: threading.Event | None, slice_: int = PREFILL_SLICE) -> None:
    """Evaluate all but the last prompt token in slices, checking cancel between them.
    llama.cpp's own prefill is one blocking eval; after this, create_chat_completion finds the
    prompt cached and evaluates only the last token."""
    end = len(tokens) - 1
    llm.n_tokens = min(llm.longest_token_prefix(llm._input_ids, tokens), max(end, 0))
    for i in range(llm.n_tokens, end, slice_):
        _check(cancel)
        llm.eval(tokens[i:min(i + slice_, end)])


def _pool(emb) -> list[float]:
    """Return a 1-D vector; mean-pool if the runtime gave per-token rows."""
    if emb and isinstance(emb[0], (list, tuple)):
        return [sum(col) / len(emb) for col in zip(*emb)]
    return list(emb)


class LlamaCppRuntime:
    embed_dims = 768
    supports_kv = True

    def __init__(self, settings: Settings) -> None:
        from llama_cpp import Llama

        self._chat = Llama(
            model_path=str(settings.chat_model_path),
            n_ctx=settings.n_ctx,
            n_threads=settings.n_threads,
            verbose=False,
        )
        self._embed = Llama(
            model_path=str(settings.embed_model_path),
            embedding=True,
            n_ctx=2048,
            n_threads=settings.n_threads,
            verbose=False,
        )
        self._n_ctx = settings.n_ctx
        # the embedding model is used outside the chat gate; the chat model by background jobs
        self._embed_lock = threading.Lock()
        self._chat_lock = threading.Lock()  # stream_chat is serialised by the gate instead
        self.model_id = settings.chat_model_path.name
        # Background complete_json overwrites the chat KV state; the foreground state is
        # snapshotted before the first background call and restored by the next stream_chat.
        self._fg_state: dict | None = None
        self._bg_dirty = False

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        self._enter_foreground()
        stream = self._chat.create_chat_completion(
            messages=_dicts(messages), max_tokens=max_tokens,
            temperature=temperature, stream=True,
        )
        for chunk in stream:
            _check(cancel)
            text = chunk["choices"][0]["delta"].get("content")
            if text:
                yield text

    def complete_json(
        self,
        messages: Sequence[ChatMessage],
        schema: dict,
        *,
        max_tokens: int,
        cancel: threading.Event | None = None,
    ) -> dict:
        _check(cancel)
        with self._chat_lock:
            self._enter_background()
            tokens = self._render_tokens(messages, generation_prompt=True)
            if len(tokens) < self._n_ctx:  # else create_chat_completion raises its own ValueError
                _prefill(self._chat, tokens, cancel)
            text = _collect(self._chat.create_chat_completion(
                messages=_dicts(messages), max_tokens=max_tokens, temperature=0.0,
                response_format={"type": "json_object", "schema": schema}, stream=True,
            ), cancel)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise JsonOutputError(f"invalid JSON: {exc}") from exc
        _check_schema(obj, schema)
        return obj

    def embed(
        self, texts: Sequence[str], kind: Literal["query", "document"]
    ) -> list[list[float]]:
        prefix = f"search_{kind}: "
        with self._embed_lock:
            res = self._embed.create_embedding([prefix + t for t in texts])
        return [_normalise(_pool(d["embedding"])) for d in res["data"]]

    def count_tokens(self, text: str) -> int:
        return len(self._chat.tokenize(text.encode("utf-8"), add_bos=False))

    def _enter_background(self) -> None:
        """Snapshot the warm chat state once, before the first background call after a foreground one."""
        if not self._bg_dirty:
            self._fg_state = self._snapshot() if self._chat.n_tokens else None
            self._bg_dirty = True

    def _enter_foreground(self) -> None:
        """Restore the warm chat state; on failure, start cold from a clean context."""
        with self._chat_lock:
            try:
                if self._bg_dirty and self._fg_state is not None:
                    self._restore(self._fg_state)
            except Exception:
                log.exception("restoring the chat state failed; the next prompt is prefilled cold")
                self._chat.reset()
            finally:
                self._fg_state, self._bg_dirty = None, False

    def _snapshot(self) -> dict:
        """The chat context's state without scores (logits are recomputed on the next eval)."""
        st = self._chat.save_state()
        return {"input_ids": st.input_ids, "n_tokens": st.n_tokens, "llama_state": st.llama_state,
                "llama_state_size": st.llama_state_size, "seed": st.seed}

    def _restore(self, state: dict) -> None:
        from llama_cpp.llama import LlamaState

        llm = self._chat
        # load_state copies scores into llm.scores[:n]; pass that view back rather than allocating
        llm.load_state(LlamaState(scores=llm.scores[: state["n_tokens"]], **state))

    def _render_tokens(self, messages: Sequence[ChatMessage], generation_prompt: bool = False) -> list[int]:
        """Tokens of the chat-template render of messages, as create_chat_completion builds them."""
        from llama_cpp import llama_chat_format

        llm = self._chat
        tok = lambda i: llm._model.token_get_text(i) if i != -1 else ""  # noqa: E731
        fmt = llama_chat_format.Jinja2ChatFormatter(
            template=llm.metadata["tokenizer.chat_template"],
            eos_token=tok(llm.token_eos()),
            bos_token=tok(llm.token_bos()),
            add_generation_prompt=generation_prompt,
        )
        res = fmt(messages=_dicts(messages))
        return llm.tokenize(res.prompt.encode("utf-8"), add_bos=not res.added_special, special=True)

    def save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        with self._chat_lock:
            return self._save_prefix(messages, path)

    def _save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        llm = self._chat
        tokens = self._render_tokens(messages)
        llm.reset()
        llm.eval(tokens)
        self._fg_state, self._bg_dirty = None, False  # the state was replaced on purpose
        meta = {"model_id": self.model_id, "n_ctx": self._n_ctx, "n": len(tokens)}
        payload = {"meta": meta, **self._snapshot()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        return len(tokens)

    def load_prefix(self, path: Path) -> int:
        with self._chat_lock:
            return self._load_prefix(path)

    def _load_prefix(self, path: Path) -> int:
        with path.open("rb") as fh:
            p = pickle.load(fh)  # trusted: written by save_prefix in our data dir
        meta = p["meta"]
        if meta["model_id"] != self.model_id or meta["n_ctx"] != self._n_ctx:
            raise NotSupported(
                f"prefix state built for {meta['model_id']} n_ctx={meta['n_ctx']}, "
                f"runtime is {self.model_id} n_ctx={self._n_ctx}"
            )
        self._restore({k: v for k, v in p.items() if k != "meta"})
        self._fg_state, self._bg_dirty = None, False  # the state was replaced on purpose
        return meta["n"]
