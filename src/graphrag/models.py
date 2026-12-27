"""Core typed interfaces shared across the retrieval engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Chunk:
    """A source-backed text chunk produced during document ingestion."""

    chunk_id: str
    doc_id: str
    text: str
    source: str
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Entity:
    """A canonicalized entity node in the source-backed knowledge graph."""

    entity_id: str
    name: str
    entity_type: str = "UNKNOWN"
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Edge:
    """A directed relationship triple backed by one or more source chunks."""

    source_entity_id: str
    relation: str
    target_entity_id: str
    source_chunk_ids: tuple[str, ...]
    confidence: float = 1.0


@dataclass(frozen=True)
class Candidate:
    """A retrieved chunk candidate produced by a retriever or fusion step."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalTrace:
    """Observability record for routing, retrieval, and fallback decisions."""

    initial_route: str
    strategies_used: tuple[str, ...]
    escalated: bool = False
    stop_reason: str = ""
    sufficiency_score: float | None = None
    elapsed_ms: float = 0.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryResult:
    """Structured output returned for a user query."""

    query: str
    answer: str | None
    citations: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    trace: RetrievalTrace
    abstained: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Retriever(Protocol):
    """Minimal protocol implemented by lexical, dense, hybrid, and graph retrievers."""

    name: str

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        """Return up to top_k ranked candidates for the given query."""
        ...
