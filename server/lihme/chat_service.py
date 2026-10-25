"""Chat orchestration: session, recall, prompt assembly, gated generation, reply logging."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lihme.config import Settings
from lihme.prompt import assemble, build_core, build_recall_text
from lihme.recall.search import recall
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.runtime.gate import RuntimeGate
from lihme.sessions import log_new_messages, log_reply, resolve_session
from lihme.store.db import connect
from lihme.store.profile import get_profile


@dataclass
class AppState:
    settings: Settings
    runtime: ModelRuntime
    gate: RuntimeGate
    db_path: Path
    on_activity: Callable[[], None] = field(default=lambda: None)  # wired by the idle scheduler
    on_recall: Callable[[float], None] | None = None  # private hook: recall took_ms (used by eval)


@dataclass(frozen=True)
class ChatRequest:
    client: str
    messages: Sequence[ChatMessage]
    stream: bool
    max_tokens: int | None
    temperature: float
    session_header: str | None


def _recall_query(messages: Sequence[ChatMessage]) -> str:
    """Latest user message plus the turn before it."""
    prior = [m for m in messages if m.role != "system"]
    idx = max((i for i, m in enumerate(prior) if m.role == "user"), default=len(prior) - 1)
    parts = ([prior[idx - 1].content] if idx > 0 else []) + [prior[idx].content]
    return "\n".join(parts)


def handle_chat(state: AppState, req: ChatRequest) -> Iterator[str]:
    """Yield reply text chunks. One sqlite connection per call; the gate is held only
    while the model streams, and is released if the consumer closes the generator."""
    rt, cfg = state.runtime, state.settings
    conn = connect(state.db_path)
    try:
        embed_docs = lambda texts: rt.embed(texts, "document")  # noqa: E731
        session = resolve_session(conn, client=req.client, messages=req.messages,
                                  header_session=req.session_header)
        log_new_messages(conn, embed_docs, session, req.messages)
        found = recall(
            conn, _recall_query(req.messages),
            embed_query=lambda q: rt.embed([q], "query")[0], count_tokens=rt.count_tokens,
            max_facts=cfg.recall_max_facts, max_turns=cfg.recall_max_turns,
            token_budget=cfg.recall_token_budget, exclude_session_id=session.id,
        )
        if state.on_recall:
            state.on_recall(found.took_ms)
        profile = get_profile(conn, session.profile_version_id) if session.profile_version_id else None
        max_reply = min(req.max_tokens or cfg.max_reply_tokens, cfg.n_ctx // 2)
        prompt = assemble(build_core(profile), build_recall_text(found), req.messages,
                          n_ctx=cfg.n_ctx, max_reply_tokens=max_reply, count_tokens=rt.count_tokens)
        parts: list[str] = []
        try:
            with state.gate.foreground():
                for token in rt.stream_chat(prompt, max_tokens=max_reply, temperature=req.temperature):
                    parts.append(token)
                    yield token
        finally:  # also runs on GeneratorExit (client disconnect) and on model errors
            reply = "".join(parts)
            if reply:
                log_reply(conn, embed_docs, session, reply)
    finally:
        try:
            conn.close()
        finally:
            state.on_activity()  # any request counts as activity, even one that failed early
