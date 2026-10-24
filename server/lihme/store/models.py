"""Immutable row models shared by the repositories."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

DocEmbedder = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class Turn:
    id: int
    session_id: int
    role: str
    content: str
    created_at: str
    redacted: bool
    source: str


@dataclass(frozen=True)
class Fact:
    id: int
    entity: str
    attribute: str
    value: str
    value_type: str
    statement: str
    importance: float
    status: str
    valid_from: str | None
    valid_to: str | None
    supersedes_id: int | None
    topic_id: int | None
    created_by: str
    created_at: str
    updated_at: str
    last_recalled_at: str | None
    source_turn_ids: tuple[int, ...]


@dataclass(frozen=True)
class FactInput:
    entity: str
    attribute: str
    value: str
    value_type: str
    statement: str
    importance: float
    topic_id: int | None = None
    valid_from: str | None = None


@dataclass(frozen=True)
class Topic:
    id: int
    parent_id: int | None
    label: str
    summary: str | None


@dataclass(frozen=True)
class TopicNode:
    topic: Topic
    children: tuple["TopicNode", ...]
    fact_count: int


@dataclass(frozen=True)
class ProfileVersion:
    id: int
    text: str
    token_count: int
    fact_ids: tuple[int, ...]
    created_at: str
