"""Prompt assembly: core, client history, recall, latest user message. Pure functions."""

from collections.abc import Callable, Sequence

from lihme.recall.search import RecallResult
from lihme.runtime.base import ChatMessage
from lihme.store.models import ProfileVersion

PREAMBLE = (
    "You are a helpful assistant with long-term memory of the user. "
    "Use the remembered information below when it is relevant. "
    "Do not say that you are reading from memory. "
    "If remembered information conflicts with what the user says now, trust the user."
)
RECALL_HEADER = "Things you remember (with dates):"
MESSAGE_OVERHEAD_TOKENS = 4  # chat-template markup per message


def build_core(profile: ProfileVersion | None) -> ChatMessage:
    if profile is None:
        return ChatMessage("system", PREAMBLE)
    return ChatMessage("system", PREAMBLE + "\n\nAbout the user:\n" + profile.text)


def build_recall_text(result: RecallResult) -> str | None:
    lines = []
    for rf in result.facts:
        f = rf.fact
        statement = " ".join(f.statement.split())
        if f.valid_to:
            frm = f"from {f.valid_from[:10]} " if f.valid_from else ""
            line = f"- {statement} ({frm}until {f.valid_to[:10]})"
        else:
            line = f"- {statement} (since {(f.valid_from or f.created_at)[:10]})"
        lines.append(line)
    for rt in result.turns:
        content = " ".join(rt.turn.content.split("\n"))
        lines.append(f'- On {rt.turn.created_at[:10]} the user said: "{content}"')
    if not lines:
        return None
    return "\n".join([RECALL_HEADER, *lines])


def assemble(
    core: ChatMessage,
    recall_text: str | None,
    client_messages: Sequence[ChatMessage],
    *,
    n_ctx: int,
    max_reply_tokens: int,
    count_tokens: Callable[[str], int],
    merge_recall_into_user: bool = False,
) -> list[ChatMessage]:
    budget = n_ctx - max_reply_tokens
    msgs = list(client_messages)
    last_user = max((i for i, m in enumerate(msgs) if m.role == "user"), default=None)
    if last_user is None:
        head, latest, tail = msgs, None, []
    else:
        head, latest, tail = msgs[:last_user], msgs[last_user], msgs[last_user + 1 :]

    recall_lines = recall_text.split("\n") if recall_text else []
    # a single-line text has no header/body split and is dropped as a unit
    units = len(recall_lines) - 1 if len(recall_lines) > 1 else len(recall_lines)

    def compose(kept: int, head_: list[ChatMessage], tail_: list[ChatMessage]):
        # kept == 0 means the recall block is dropped (header alone is never sent)
        text = "\n".join(recall_lines[: kept + 1]) if kept > 0 else None
        out = [core, *head_]
        if latest is None:
            if text:
                out.append(ChatMessage("system", text))
            return out
        if text and merge_recall_into_user:
            out.append(ChatMessage(latest.role, text + "\n\n" + latest.content))
        else:
            if text:
                out.append(ChatMessage("system", text))
            out.append(latest)
        return out + tail_

    def cost(out: list[ChatMessage]) -> int:
        return sum(count_tokens(m.content) + MESSAGE_OVERHEAD_TOKENS for m in out)

    kept = units
    while kept > 0 and cost(compose(kept, head, tail)) > budget:
        kept -= 1
    # ponytail: recomputes cost per drop (O(n^2)); fine for chat-sized histories
    while cost(compose(kept, head, tail)) > budget:
        victim = next((i for i, m in enumerate(head) if m.role != "system"), None)
        if victim is not None:
            head = head[:victim] + head[victim + 1 :]
            continue
        victim = next((i for i, m in enumerate(tail) if m.role != "system"), None)
        if victim is None:
            break
        tail = tail[:victim] + tail[victim + 1 :]
    return compose(kept, head, tail)
