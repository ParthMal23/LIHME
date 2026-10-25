from __future__ import annotations

import json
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

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        stream = self._chat.create_chat_completion(
            messages=_dicts(messages), max_tokens=max_tokens,
            temperature=temperature, stream=True,
        )
        for chunk in stream:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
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
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        with self._chat_lock:
            res = self._chat.create_chat_completion(
                messages=_dicts(messages), max_tokens=max_tokens, temperature=0.0,
                response_format={"type": "json_object", "schema": schema},
            )
        try:
            obj = json.loads(res["choices"][0]["message"]["content"])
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

    def _render_prefix_tokens(self, messages: Sequence[ChatMessage]) -> list[int]:
        """Tokens of the chat-template render of messages, without a generation prompt."""
        from llama_cpp import llama_chat_format

        llm = self._chat
        tok = lambda i: llm._model.token_get_text(i) if i != -1 else ""  # noqa: E731
        fmt = llama_chat_format.Jinja2ChatFormatter(
            template=llm.metadata["tokenizer.chat_template"],
            eos_token=tok(llm.token_eos()),
            bos_token=tok(llm.token_bos()),
            add_generation_prompt=False,
        )
        res = fmt(messages=_dicts(messages))
        return llm.tokenize(res.prompt.encode("utf-8"), add_bos=not res.added_special, special=True)

    def save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        with self._chat_lock:
            return self._save_prefix(messages, path)

    def _save_prefix(self, messages: Sequence[ChatMessage], path: Path) -> int:
        llm = self._chat
        tokens = self._render_prefix_tokens(messages)
        llm.reset()
        llm.eval(tokens)
        st = llm.save_state()
        meta = {"model_id": self.model_id, "n_ctx": self._n_ctx, "n": len(tokens)}
        # Scores (logits) are dropped: they are recomputed on the next eval.
        payload = {
            "meta": meta, "input_ids": st.input_ids, "n_tokens": st.n_tokens,
            "llama_state": st.llama_state, "llama_state_size": st.llama_state_size,
            "seed": st.seed,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        return len(tokens)

    def load_prefix(self, path: Path) -> int:
        with self._chat_lock:
            return self._load_prefix(path)

    def _load_prefix(self, path: Path) -> int:
        import numpy as np
        from llama_cpp.llama import LlamaState

        with path.open("rb") as fh:
            p = pickle.load(fh)  # trusted: written by save_prefix in our data dir
        meta = p["meta"]
        if meta["model_id"] != self.model_id or meta["n_ctx"] != self._n_ctx:
            raise NotSupported(
                f"prefix state built for {meta['model_id']} n_ctx={meta['n_ctx']}, "
                f"runtime is {self.model_id} n_ctx={self._n_ctx}"
            )
        llm = self._chat
        scores = np.zeros((p["n_tokens"], llm._n_vocab), dtype=np.single)
        llm.load_state(LlamaState(
            input_ids=p["input_ids"], scores=scores, n_tokens=p["n_tokens"],
            llama_state=p["llama_state"], llama_state_size=p["llama_state_size"], seed=p["seed"],
        ))
        return meta["n"]
