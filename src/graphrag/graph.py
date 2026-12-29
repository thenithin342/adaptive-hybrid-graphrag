"""Source-backed NetworkX MultiDiGraph knowledge graph and bounded retrieval."""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from graphrag.indexes import SQLiteChunkStore
from graphrag.models import Candidate, Chunk, Edge, Entity

GRAPH_SCHEMA_VERSION = 1

_NOISE_ENTITY_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "he", "her", "his", "i", "if", "in", "is", "it", "its", "my", "no",
        "not", "of", "on", "or", "our", "she", "that", "the", "their", "there",
        "these", "they", "this", "those", "to", "was", "we", "were", "what",
        "when", "where", "which", "who", "why", "will", "with", "you", "your",
    }
)

_ENTITY_PHRASE = (
    r"(?:[A-Z][A-Za-z0-9\-_./]*|[A-Z0-9]+-[A-Z0-9]+)"
    r"(?:\s+(?:[A-Z][A-Za-z0-9\-_./]*|of|&)){0,4}"
)

# Deterministic, domain-general relationship patterns (no fixture-specific names).
_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "PREVIOUSLY_WORKED_IN",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:previously|formerly)\s+worked\s+(?:in|at)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.90,
    ),
    (
        "WORKED_IN",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?<!previously\s)(?<!formerly\s)worked\s+(?:in|at)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
    (
        "MANAGES",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:manages|leads|heads|directs)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.92,
    ),
    (
        "DEVELOPED",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:developed|built|created|authored|designed|implemented)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.92,
    ),
    (
        "OWNED_BY",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:is\s+)?(?:owned|maintained|operated)\s+by\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.92,
    ),
    (
        "OWNS",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:owns|maintains|operates)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.90,
    ),
    (
        "DEPENDS_ON",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:depends\s+on|requires|relies\s+on|uses)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.88,
    ),
    (
        "REPORTS_TO",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+reports\s+to\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.90,
    ),
    (
        "PART_OF",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:is\s+part\s+of|belongs\s+to)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.88,
    ),
    (
        "LOCATED_IN",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:is\s+)?located\s+in\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.88,
    ),
    (
        "CAUSES",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:causes|triggers|results\s+in)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
    (
        "RESOLVES",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:resolves|fixes|mitigates)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
)

_EXTENDED_ENTITY = r"[A-Za-z0-9][A-Za-z0-9\-_./]{1,30}(?:\s+[A-Za-z0-9][A-Za-z0-9\-_./]{1,25}){0,3}"

# Additional scientific & encyclopedic explicit patterns enabled only in 'extended_rules'.
_EXTENDED_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "INHIBITS",
        re.compile(
            rf"(?P<subj>{_EXTENDED_ENTITY})\s+(?:inhibits?|suppresses?|blocks?|prevents?|reduces?)\s+(?:the\s+)?(?P<obj>{_EXTENDED_ENTITY})",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "ACTIVATES",
        re.compile(
            rf"(?P<subj>{_EXTENDED_ENTITY})\s+(?:activates?|induces?|promotes?|increases?|stimulates?)\s+(?:the\s+)?(?P<obj>{_EXTENDED_ENTITY})",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "REGULATES",
        re.compile(
            rf"(?P<subj>{_EXTENDED_ENTITY})\s+(?:regulates?|controls?|modulates?|mediates?)\s+(?:the\s+)?(?P<obj>{_EXTENDED_ENTITY})",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "ENCODES",
        re.compile(
            rf"(?P<subj>{_EXTENDED_ENTITY})\s+(?:encodes?|expresses?|codes?\s+for)\s+(?:the\s+)?(?P<obj>{_EXTENDED_ENTITY})",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "ASSOCIATED_WITH",
        re.compile(
            rf"(?P<subj>{_EXTENDED_ENTITY})\s+(?:is\s+associated\s+with|associated\s+with|correlates?\s+with|linked\s+to)\s+(?:the\s+)?(?P<obj>{_EXTENDED_ENTITY})",
            re.IGNORECASE,
        ),
        0.70,
    ),
    (
        "BORN_IN",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:was\s+)?born\s+(?:[A-Za-z]+\s+\d{{1,2}},?\s+\d{{4}}\s+)?in\s+(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
    (
        "FOUNDED",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:founded|co-founded|established)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
    (
        "AUTHORED",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:wrote|authored|composed|directed|produced)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
    (
        "MEMBER_OF",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:is|was)\s+(?:a\s+|an\s+)?(?:member|drummer|singer|founder|director|leader|host|editor|author|president|governor|senator)\s+(?:of|for)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.80,
    ),
    (
        "NAMED_AFTER",
        re.compile(
            rf"(?P<subj>{_ENTITY_PHRASE})\s+(?:is|was)?\s*named\s+(?:after|for)\s+(?:the\s+)?(?P<obj>{_ENTITY_PHRASE})",
        ),
        0.85,
    ),
)

_CAPITALIZED_SPAN_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,3})\b"
)

_RELATION_QUERY_HINTS: dict[str, frozenset[str]] = {
    "MANAGES": frozenset({"manage", "manages", "manager", "lead", "leads", "team", "head", "heads", "direct"}),
    "DEVELOPED": frozenset({"develop", "developed", "build", "built", "create", "created", "author", "design", "product", "system", "service"}),
    "OWNED_BY": frozenset({"own", "owns", "owned", "owner", "department", "division", "maintain", "maintained", "operate"}),
    "OWNS": frozenset({"own", "owns", "owned", "owner", "department", "division", "maintain", "operate"}),
    "DEPENDS_ON": frozenset({"depend", "depends", "dependency", "require", "requires", "rely", "use", "uses"}),
    "REPORTS_TO": frozenset({"report", "reports", "manager", "boss", "supervisor"}),
    "PART_OF": frozenset({"part", "belong", "belongs", "division", "unit", "department"}),
    "LOCATED_IN": frozenset({"where", "location", "located", "city", "site", "region", "office"}),
    "CAUSES": frozenset({"cause", "causes", "trigger", "triggers", "why", "error"}),
    "RESOLVES": frozenset({"fix", "fixes", "resolve", "resolves", "mitigate", "solution"}),
    "PREVIOUSLY_WORKED_IN": frozenset({"previous", "previously", "former", "formerly", "used", "prior", "past"}),
    "WORKED_IN": frozenset({"work", "worked", "previous", "formerly", "department"}),
    "INHIBITS": frozenset({"inhibit", "inhibits", "suppress", "block", "prevent", "reduce"}),
    "ACTIVATES": frozenset({"activate", "activates", "induce", "induces", "promote", "increase"}),
    "REGULATES": frozenset({"regulate", "regulates", "control", "modulate", "mediate"}),
    "ENCODES": frozenset({"encode", "encodes", "express", "expresses"}),
    "ASSOCIATED_WITH": frozenset({"associated", "correlate", "linked", "risk"}),
    "BORN_IN": frozenset({"born", "birthplace", "where", "from"}),
    "FOUNDED": frozenset({"founded", "founder", "established"}),
    "AUTHORED": frozenset({"wrote", "written", "author", "composed", "directed", "produced", "music"}),
    "MEMBER_OF": frozenset({"member", "band", "group", "part", "served"}),
    "NAMED_AFTER": frozenset({"named", "after"}),
    "MENTIONS": frozenset(),
}

_PAST_QUERY_WORDS = frozenset({"previous", "previously", "former", "formerly", "prior", "past", "used"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")


def normalize_entity_name(name: str) -> str:
    """Normalize surface entity text for conservative matching and deduplication."""
    cleaned = name.strip().strip(".,;:!?()[]{}\"'")
    cleaned = re.sub(r"['’]s$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower()


def _display_entity_name(name: str) -> str:
    cleaned = name.strip().strip(".,;:!?()[]{}\"'")
    cleaned = re.sub(r"['’]s$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)


def _infer_entity_type(name: str) -> str:
    """Infer coarse entity type from generic surface cues only."""
    low = name.lower()
    if re.search(r"\b(?:department|division|unit|ministry|office)\b", low):
        return "DEPARTMENT"
    if re.search(r"\b(?:team|group|squad|committee|crew)\b", low):
        return "TEAM"
    if re.search(r"\b(?:product|service|system|platform|module|gateway|engine|project)\b", low):
        return "PRODUCT"
    if re.search(r"\b[A-Z]{1,4}-\d+\b", name):
        return "ERROR_CODE"
    if re.search(r"\b(?:corp|inc|ltd|labs|company|foundation)\b", low):
        return "ORG"
    return "UNKNOWN"


def _make_entity_id(normalized_name: str, entity_type: str = "UNKNOWN") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", normalized_name).strip("_") or "entity"
    key = f"{normalized_name}|{entity_type}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _is_valid_entity_span(span: str) -> bool:
    display = _display_entity_name(span)
    if not display:
        return False
    words = display.split()
    if len(words) > 6:
        return False
    norm = normalize_entity_name(display)
    if not norm or norm in _NOISE_ENTITY_WORDS:
        return False
    if len(norm) == 1 and not norm.isdigit():
        return False
    return True


def _extract_triples_from_text(
    text: str, *, mode: str = "strict_rules"
) -> list[tuple[str, str, str, float, str]]:
    """Extract (subject_name, relation, object_name, confidence, edge_kind) triples.

    mode='strict_rules' preserves the original M2/M5 rule-based extractor exactly.
    mode='extended_rules' adds domain-general scientific & encyclopedic patterns.
    """
    patterns = (
        _RELATION_PATTERNS
        if mode == "strict_rules"
        else (_RELATION_PATTERNS + _EXTENDED_RELATION_PATTERNS)
    )
    triples: list[tuple[str, str, str, float, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        sent = sentence.strip()
        if not sent:
            continue
        for relation, pattern, confidence in patterns:
            for match in pattern.finditer(sent):
                subj = _display_entity_name(match.group("subj"))
                obj = _display_entity_name(match.group("obj"))
                if not _is_valid_entity_span(subj) or not _is_valid_entity_span(obj):
                    continue
                if subj.lower().split()[0] in _NOISE_ENTITY_WORDS and mode != "strict_rules":
                    continue
                if obj.lower().split()[-1] in _NOISE_ENTITY_WORDS and mode != "strict_rules":
                    continue
                if normalize_entity_name(subj) == normalize_entity_name(obj):
                    continue
                key = (normalize_entity_name(subj), relation, normalize_entity_name(obj))
                if key in seen:
                    continue
                seen.add(key)
                triples.append((subj, relation, obj, confidence, "explicit"))
    return triples


def _extract_associative_mentions(
    title: str, text: str, *, max_mentions: int = 8
) -> list[tuple[str, str, str, float, str]]:
    """Extract weak title->entity MENTIONS links explicitly marked edge_kind='associative'.

    Never treats co-occurrence as a factual semantic relationship.
    """
    clean_title = _display_entity_name(title)
    if not _is_valid_entity_span(clean_title) or len(clean_title) < 3:
        return []
    if clean_title.lower() in _NOISE_ENTITY_WORDS or clean_title.isdigit():
        return []
    norm_title = normalize_entity_name(clean_title)
    triples: list[tuple[str, str, str, float, str]] = []
    seen: set[str] = set()
    for match in _CAPITALIZED_SPAN_RE.finditer(text):
        cand = _display_entity_name(match.group(1))
        if not _is_valid_entity_span(cand):
            continue
        norm_cand = normalize_entity_name(cand)
        if not norm_cand or norm_cand == norm_title or norm_cand in seen:
            continue
        if len(norm_cand) < 3 or norm_cand in _NOISE_ENTITY_WORDS:
            continue
        if norm_cand.split()[0] in _NOISE_ENTITY_WORDS:
            continue
        seen.add(norm_cand)
        triples.append((clean_title, "MENTIONS", cand, 0.35, "associative"))
        if len(triples) >= max_mentions:
            break
    return triples


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    with open(tmp_path, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def _payload_checksum(payload_without_checksum: dict[str, Any]) -> str:
    canonical = json.dumps(payload_without_checksum, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GraphTraversalConfig:
    """Bounded best-first traversal budgets.

    Note: max_time_ms is a cooperative deadline checked during entity linking,
    node expansion, edge enumeration, and provenance collection—not a hard
    real-time guarantee.
    """

    max_hops: int = 3
    max_expanded_nodes: int = 25
    max_edges: int = 250
    max_heap_size: int = 500
    max_time_ms: float = 100.0
    allowed_relations: frozenset[str] | None = None
    bidirectional: bool = True

    def __post_init__(self) -> None:
        if self.max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        if self.max_expanded_nodes < 0:
            raise ValueError("max_expanded_nodes must be non-negative")
        if self.max_edges < 0:
            raise ValueError("max_edges must be non-negative")
        if self.max_heap_size <= 0:
            raise ValueError("max_heap_size must be positive")
        if self.max_time_ms <= 0:
            raise ValueError("max_time_ms must be positive")


@dataclass(frozen=True)
class TraversalStats:
    """Diagnostics for a single graph retrieval call."""

    seed_entities: tuple[str, ...] = ()
    ambiguous_terms: tuple[str, ...] = ()
    expanded_nodes: int = 0
    traversed_edges: int = 0
    max_hop_reached: int = 0
    timed_out: bool = False
    hit_node_budget: bool = False
    hit_edge_budget: bool = False
    hit_heap_budget: bool = False
    stop_reason: str = ""
    traversal_ms: float = 0.0
    elapsed_ms: float = 0.0
    paths: tuple[str, ...] = field(default_factory=tuple)


class KnowledgeGraph:
    """Source-backed NetworkX MultiDiGraph with conservative entity resolution."""

    def __init__(
        self,
        *,
        extraction_mode: str = "strict_rules",
        include_associative_mentions: bool = False,
    ) -> None:
        if extraction_mode not in {"strict_rules", "extended_rules"}:
            raise ValueError(f"Unsupported extraction_mode: {extraction_mode!r}")
        self.extraction_mode = extraction_mode
        self.include_associative_mentions = include_associative_mentions
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        # normalized surface form -> set of candidate entity_ids (len > 1 means ambiguous)
        self._surface_index: dict[str, set[str]] = {}
        self._max_surface_words: int = 0
        # chunk_id -> doc_id
        self._chunk_to_doc: dict[str, str] = {}
        # chunk_id -> doc_version (when provided)
        self._chunk_versions: dict[str, int] = {}
        # chunk_id -> set of (src, dst, relation) edge keys for O(|candidate_edges|) lookup
        self._chunk_to_edges: dict[str, set[tuple[str, str, str]]] = {}

    @property
    def node_count(self) -> int:
        return int(self.graph.number_of_nodes())

    @property
    def edge_count(self) -> int:
        return int(self.graph.number_of_edges())

    def _register_surface(self, surface: str, entity_id: str) -> None:
        norm = normalize_entity_name(surface)
        if norm:
            self._surface_index.setdefault(norm, set()).add(entity_id)
            word_count = len(norm.split())
            if word_count > self._max_surface_words:
                self._max_surface_words = word_count

    def _rebuild_surface_index(self) -> None:
        self._surface_index = {}
        self._max_surface_words = 0
        for entity_id, data in self.graph.nodes(data=True):
            self._register_surface(data["name"], entity_id)
            for alias in data.get("aliases", ()):
                self._register_surface(alias, entity_id)

    def add_entity(
        self,
        name: str,
        *,
        entity_type: str | None = None,
        aliases: Sequence[str] = (),
        entity_id: str | None = None,
    ) -> str:
        """Add or conservatively resolve an entity node.

        Never merges two distinct known entity types (e.g. TEAM vs PRODUCT)
        and never merges when a surface name maps ambiguously to multiple IDs.
        """
        display = _display_entity_name(name)
        norm = normalize_entity_name(display)
        if not norm:
            raise ValueError(f"Invalid entity name: {name!r}")
        inferred_type = entity_type or _infer_entity_type(display)

        if entity_id is not None and entity_id in self.graph:
            existing = self.graph.nodes[entity_id]
            merged_aliases = sorted(set(existing.get("aliases", ())) | set(aliases))
            existing["aliases"] = tuple(merged_aliases)
            if existing.get("entity_type") == "UNKNOWN" and inferred_type != "UNKNOWN":
                existing["entity_type"] = inferred_type
            self._register_surface(existing["name"], entity_id)
            for alias in merged_aliases:
                self._register_surface(alias, entity_id)
            return entity_id

        if entity_id is None:
            matches = sorted(self._surface_index.get(norm, set()))
            compatible = [
                eid
                for eid in matches
                if self._types_compatible(self.graph.nodes[eid].get("entity_type", "UNKNOWN"), inferred_type)
            ]
            if len(compatible) == 1:
                eid = compatible[0]
                existing = self.graph.nodes[eid]
                if existing.get("entity_type") == "UNKNOWN" and inferred_type != "UNKNOWN":
                    existing["entity_type"] = inferred_type
                merged_aliases = sorted(set(existing.get("aliases", ())) | set(aliases))
                existing["aliases"] = tuple(merged_aliases)
                for alias in aliases:
                    self._register_surface(alias, eid)
                return eid
            target_id = _make_entity_id(norm, inferred_type)
        else:
            target_id = entity_id

        if target_id not in self.graph:
            self.graph.add_node(
                target_id,
                name=display,
                normalized_name=norm,
                entity_type=inferred_type,
                aliases=tuple(sorted(set(aliases))),
            )
        self._register_surface(display, target_id)
        for alias in aliases:
            self._register_surface(alias, target_id)
        return target_id

    @staticmethod
    def _types_compatible(existing_type: str, incoming_type: str) -> bool:
        if existing_type == incoming_type:
            return True
        return existing_type == "UNKNOWN" or incoming_type == "UNKNOWN"

    def add_alias(self, entity_id: str, alias: str) -> None:
        """Register an alias for an entity without overwriting other entities."""
        if entity_id not in self.graph:
            raise KeyError(f"Unknown entity_id: {entity_id!r}")
        norm = normalize_entity_name(alias)
        if not norm:
            raise ValueError(f"Invalid alias: {alias!r}")
        data = self.graph.nodes[entity_id]
        aliases = set(data.get("aliases", ()))
        aliases.add(alias.strip())
        data["aliases"] = tuple(sorted(aliases))
        self._register_surface(alias, entity_id)

    def add_edge(
        self,
        source_entity_id: str,
        relation: str,
        target_entity_id: str,
        source_chunk_ids: Sequence[str],
        *,
        confidence: float = 1.0,
        edge_kind: str = "explicit",
        doc_ids: dict[str, str] | None = None,
        doc_versions: dict[str, int] | None = None,
    ) -> None:
        """Add or merge provenance on a directed source-backed edge."""
        if source_entity_id not in self.graph or target_entity_id not in self.graph:
            raise KeyError("Edge endpoints must exist in graph")
        chunk_set = {cid for cid in source_chunk_ids if cid}
        if not chunk_set:
            raise ValueError("Every graph edge must have at least one source_chunk_id")

        if doc_ids:
            self._chunk_to_doc.update(doc_ids)
        if doc_versions:
            self._chunk_versions.update(doc_versions)

        if self.graph.has_edge(source_entity_id, target_entity_id, key=relation):
            data = self.graph.edges[source_entity_id, target_entity_id, relation]
            merged = sorted(set(data["source_chunk_ids"]) | chunk_set)
            data["source_chunk_ids"] = tuple(merged)
            data["confidence"] = max(float(data["confidence"]), float(confidence))
            if edge_kind == "explicit":
                data["edge_kind"] = "explicit"
        else:
            self.graph.add_edge(
                source_entity_id,
                target_entity_id,
                key=relation,
                relation=relation,
                source_chunk_ids=tuple(sorted(chunk_set)),
                confidence=float(confidence),
                edge_kind=edge_kind,
            )
        edge_key = (source_entity_id, target_entity_id, relation)
        for cid in chunk_set:
            self._chunk_to_edges.setdefault(cid, set()).add(edge_key)

    def get_entity(self, entity_id: str) -> Entity | None:
        if entity_id not in self.graph:
            return None
        d = self.graph.nodes[entity_id]
        return Entity(
            entity_id=entity_id,
            name=str(d["name"]),
            entity_type=str(d.get("entity_type", "UNKNOWN")),
            aliases=tuple(d.get("aliases", ())),
        )

    def all_edges(self) -> list[Edge]:
        edges: list[Edge] = []
        for u, v, _, data in self.graph.edges(keys=True, data=True):
            edges.append(
                Edge(
                    source_entity_id=str(u),
                    relation=str(data["relation"]),
                    target_entity_id=str(v),
                    source_chunk_ids=tuple(data["source_chunk_ids"]),
                    confidence=float(data.get("confidence", 1.0)),
                )
            )
        edges.sort(key=lambda e: (e.source_entity_id, e.relation, e.target_entity_id))
        return edges

    def edges_for_chunks(self, chunk_ids: Sequence[str] | set[str]) -> list[Edge]:
        """Return only edges backed by the given chunk IDs (avoids full graph scan)."""
        edge_keys: set[tuple[str, str, str]] = set()
        for cid in chunk_ids:
            edge_keys.update(self._chunk_to_edges.get(cid, ()))
        edges: list[Edge] = []
        for u, v, rel in sorted(edge_keys):
            if not self.graph.has_edge(u, v, key=rel):
                continue
            data = self.graph.edges[u, v, rel]
            edges.append(
                Edge(
                    source_entity_id=u,
                    relation=rel,
                    target_entity_id=v,
                    source_chunk_ids=tuple(data["source_chunk_ids"]),
                    confidence=float(data.get("confidence", 1.0)),
                )
            )
        return edges

    def edge_kind_counts(self) -> dict[str, int]:
        explicit = 0
        associative = 0
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            if data.get("edge_kind", "explicit") == "associative":
                associative += 1
            else:
                explicit += 1
        return {"explicit": explicit, "associative": associative}

    def add_chunks(self, chunks: Sequence[Chunk]) -> dict[str, int]:
        """Extract entities/relationships deterministically from chunks with provenance."""
        edges_added = 0
        for chunk in chunks:
            self._chunk_to_doc[chunk.chunk_id] = chunk.doc_id
            doc_ver = chunk.metadata.get("doc_version")
            if isinstance(doc_ver, int):
                self._chunk_versions[chunk.chunk_id] = doc_ver

            triples = _extract_triples_from_text(chunk.text, mode=self.extraction_mode)
            if self.include_associative_mentions:
                title = str(chunk.section or chunk.metadata.get("orig_title") or chunk.metadata.get("title") or "")
                triples.extend(_extract_associative_mentions(title, chunk.text))

            for subj_name, relation, obj_name, confidence, edge_kind in triples:
                src_id = self.add_entity(subj_name)
                dst_id = self.add_entity(obj_name)
                had_edge = self.graph.has_edge(src_id, dst_id, key=relation)
                self.add_edge(
                    src_id,
                    relation,
                    dst_id,
                    [chunk.chunk_id],
                    confidence=confidence,
                    edge_kind=edge_kind,
                    doc_ids={chunk.chunk_id: chunk.doc_id},
                    doc_versions={chunk.chunk_id: doc_ver} if isinstance(doc_ver, int) else None,
                )
                if not had_edge:
                    edges_added += 1
        return {"edges_added": edges_added, "nodes": self.node_count, "edges": self.edge_count}

    def remove_chunks(self, chunk_ids: Sequence[str] | set[str]) -> dict[str, int]:
        """Remove chunk provenance; keep multi-source edges still backed by other chunks."""
        targets = set(chunk_ids)
        if not targets:
            return {"edges_removed": 0, "edges_updated": 0, "nodes_removed": 0}

        edges_to_remove: list[tuple[str, str, str]] = []
        edges_updated = 0
        for u, v, key, data in list(self.graph.edges(keys=True, data=True)):
            current = set(data["source_chunk_ids"])
            if not (current & targets):
                continue
            remaining = sorted(current - targets)
            if remaining:
                data["source_chunk_ids"] = tuple(remaining)
                edges_updated += 1
            else:
                edges_to_remove.append((str(u), str(v), str(key)))

        for u, v, key in edges_to_remove:
            self.graph.remove_edge(u, v, key=key)

        for cid in targets:
            self._chunk_to_doc.pop(cid, None)
            self._chunk_versions.pop(cid, None)
            self._chunk_to_edges.pop(cid, None)

        isolated = [n for n in list(self.graph.nodes()) if self.graph.degree(n) == 0]
        for node in isolated:
            self.graph.remove_node(node)
        if isolated:
            self._rebuild_surface_index()

        return {
            "edges_removed": len(edges_to_remove),
            "edges_updated": edges_updated,
            "nodes_removed": len(isolated),
        }

    def remove_document(self, doc_id: str) -> dict[str, int]:
        """Remove all provenance associated with a document ID."""
        chunk_ids = [cid for cid, did in self._chunk_to_doc.items() if did == doc_id]
        return self.remove_chunks(chunk_ids)

    def referenced_chunk_ids(self) -> set[str]:
        """Return all chunk IDs currently backing at least one graph edge."""
        referenced: set[str] = set()
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            referenced.update(data.get("source_chunk_ids", ()))
        return referenced

    def find_stale_chunk_ids(self, store: SQLiteChunkStore) -> list[str]:
        """Identify edge provenance chunk IDs missing or version-mismatched in store."""
        referenced = sorted(self.referenced_chunk_ids())
        if not referenced:
            return []
        present = store.get_chunks_by_ids(referenced)
        stale: list[str] = []
        for cid in referenced:
            chunk = present.get(cid)
            if chunk is None:
                stale.append(cid)
                continue
            recorded_ver = self._chunk_versions.get(cid)
            store_ver = chunk.metadata.get("doc_version")
            if (
                isinstance(recorded_ver, int)
                and isinstance(store_ver, int)
                and recorded_ver != store_ver
            ):
                stale.append(cid)
        return stale

    def reconcile_with_store(self, store: SQLiteChunkStore) -> dict[str, int]:
        """Synchronize graph provenance against the current SQLiteChunkStore.

        Removes missing or version-mismatched chunk IDs from edge provenance
        while preserving multi-source edges still backed by valid chunks.
        """
        stale_ids = self.find_stale_chunk_ids(store)
        result = self.remove_chunks(stale_ids)
        return {"stale_chunks_removed": len(stale_ids), **result}

    def link_query_entities(
        self,
        query: str,
        *,
        deadline: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> tuple[list[str], list[str], bool]:
        """Link query text to unambiguous seed entity IDs via O(query n-grams) lookup.

        Uses longest-first non-overlapping token n-gram lookup against _surface_index
        so linking cost depends on query length rather than graph size. Preserves
        word boundaries, possessive handling, ambiguity tracking, deterministic
        ordering, and cooperative deadline checks.
        """
        if not query or not query.strip() or not self._surface_index:
            return [], [], False

        # Extract boundary-safe tokens (matching surface normalization rules).
        cleaned_query = re.sub(r"['’]s\b", "", query.lower())
        tokens = _WORD_RE.findall(cleaned_query)
        if not tokens:
            return [], [], False

        n_tokens = len(tokens)
        max_len = min(n_tokens, self._max_surface_words)
        used_indices: set[int] = set()
        seed_ids: list[str] = []
        seen_seeds: set[str] = set()
        ambiguous: list[str] = []
        timed_out = False

        for length in range(max_len, 0, -1):
            for start in range(0, n_tokens - length + 1):
                if deadline is not None and clock() >= deadline:
                    timed_out = True
                    break
                end = start + length
                if any(idx in used_indices for idx in range(start, end)):
                    continue
                surface = normalize_entity_name(" ".join(tokens[start:end]))
                if not surface:
                    continue
                entity_ids = self._surface_index.get(surface)
                if not entity_ids:
                    continue
                used_indices.update(range(start, end))
                sorted_ids = sorted(entity_ids)
                if len(sorted_ids) == 1:
                    eid = sorted_ids[0]
                    if eid not in seen_seeds:
                        seen_seeds.add(eid)
                        seed_ids.append(eid)
                elif surface not in ambiguous:
                    ambiguous.append(surface)
            if timed_out:
                break
        return seed_ids, ambiguous, timed_out

    def save(self, path: str | Path) -> None:
        """Persist graph safely as checksummed JSON without pickle."""
        nodes = []
        for entity_id in sorted(self.graph.nodes()):
            d = self.graph.nodes[entity_id]
            nodes.append(
                {
                    "entity_id": str(entity_id),
                    "name": str(d["name"]),
                    "normalized_name": str(d["normalized_name"]),
                    "entity_type": str(d.get("entity_type", "UNKNOWN")),
                    "aliases": list(d.get("aliases", ())),
                }
            )
        edges = [
            {
                "source_entity_id": e.source_entity_id,
                "relation": e.relation,
                "target_entity_id": e.target_entity_id,
                "source_chunk_ids": list(e.source_chunk_ids),
                "confidence": e.confidence,
            }
            for e in self.all_edges()
        ]
        body: dict[str, Any] = {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "nodes": nodes,
            "edges": edges,
            "chunk_to_doc": dict(sorted(self._chunk_to_doc.items())),
            "chunk_versions": dict(sorted(self._chunk_versions.items())),
        }
        payload = {**body, "checksum_sha256": _payload_checksum(body)}
        _atomic_write_json(Path(path), payload)

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeGraph:
        """Load and strictly validate a checksummed JSON knowledge graph."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Graph file not found: {src}")
        try:
            payload = json.loads(src.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed graph JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError("Graph JSON must be an object")
        if payload.get("schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError(f"Unsupported graph schema_version: {payload.get('schema_version')!r}")
        for key in ("nodes", "edges", "chunk_to_doc", "chunk_versions", "checksum_sha256"):
            if key not in payload:
                raise ValueError(f"Missing key in graph JSON: {key!r}")

        body = {k: v for k, v in payload.items() if k != "checksum_sha256"}
        if _payload_checksum(body) != payload["checksum_sha256"]:
            raise ValueError("Graph JSON checksum mismatch (corrupted file)")

        kg = cls()
        node_ids: set[str] = set()
        for node in payload["nodes"]:
            eid = node["entity_id"]
            if not isinstance(eid, str) or not eid or eid in node_ids:
                raise ValueError(f"Invalid or duplicate entity_id: {eid!r}")
            node_ids.add(eid)
            kg.graph.add_node(
                eid,
                name=str(node["name"]),
                normalized_name=str(node["normalized_name"]),
                entity_type=str(node.get("entity_type", "UNKNOWN")),
                aliases=tuple(str(a) for a in node.get("aliases", ())),
            )

        for edge in payload["edges"]:
            src_id = str(edge["source_entity_id"])
            dst_id = str(edge["target_entity_id"])
            rel = str(edge["relation"])
            chunks = edge["source_chunk_ids"]
            if src_id not in node_ids or dst_id not in node_ids:
                raise ValueError(f"Edge references unknown node: {src_id!r} -> {dst_id!r}")
            if not isinstance(chunks, list) or not chunks or not all(isinstance(c, str) and c for c in chunks):
                raise ValueError(f"Edge {src_id!r}-[{rel}]->{dst_id!r} missing valid source_chunk_ids")
            unique_chunks = tuple(sorted(set(chunks)))
            kg.graph.add_edge(
                src_id,
                dst_id,
                key=rel,
                relation=rel,
                source_chunk_ids=unique_chunks,
                confidence=float(edge.get("confidence", 1.0)),
            )
            edge_key = (src_id, dst_id, rel)
            for cid in unique_chunks:
                kg._chunk_to_edges.setdefault(cid, set()).add(edge_key)

        kg._chunk_to_doc = {str(k): str(v) for k, v in payload["chunk_to_doc"].items()}
        kg._chunk_versions = {str(k): int(v) for k, v in payload["chunk_versions"].items()}
        kg._rebuild_surface_index()
        return kg


class GraphRetriever:
    """Bounded, relevance-aware best-first graph retriever implementing Retriever."""

    name = "graph"

    def __init__(
        self,
        store: SQLiteChunkStore,
        knowledge_graph: KnowledgeGraph,
        *,
        config: GraphTraversalConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.store = store
        self.kg = knowledge_graph
        self.config = config or GraphTraversalConfig()
        self.clock = clock
        self.last_stats = TraversalStats()

    def _edge_priority(
        self,
        relation: str,
        neighbor_name: str,
        confidence: float,
        hop: int,
        query_tokens: set[str],
    ) -> float:
        hints = _RELATION_QUERY_HINTS.get(relation, frozenset())
        rel_match = 0.55 if (query_tokens & hints) else 0.10
        if relation in {"PREVIOUSLY_WORKED_IN", "WORKED_IN"} and not (query_tokens & _PAST_QUERY_WORDS):
            rel_match = 0.02
        neighbor_tokens = {t.lower() for t in _WORD_RE.findall(neighbor_name)}
        lexical = 0.35 * (len(query_tokens & neighbor_tokens) / max(1, len(neighbor_tokens)))
        hop_decay = 1.0 / (1.0 + 0.15 * hop)
        return (rel_match + lexical + 0.25 * confidence) * hop_decay

    def _iter_incident_edges(
        self, node_id: str, bidirectional: bool
    ):
        """Yield incident edges lazily without materializing full high-degree adjacency."""
        for _, nbr, key, data in self.kg.graph.out_edges(node_id, keys=True, data=True):
            yield str(nbr), str(key), data, "->"
        if bidirectional:
            for nbr, _, key, data in self.kg.graph.in_edges(node_id, keys=True, data=True):
                yield str(nbr), str(key), data, "<-"

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        t0 = self.clock()
        if top_k <= 0 or not query or not query.strip() or self.kg.node_count == 0:
            self.last_stats = TraversalStats(stop_reason="empty_graph" if self.kg.node_count == 0 else "invalid_query")
            return []

        cfg = self.config
        deadline = t0 + (cfg.max_time_ms / 1000.0)
        seed_ids, ambiguous, link_timed_out = self.kg.link_query_entities(
            query, deadline=deadline, clock=self.clock
        )
        if not seed_ids:
            traversal_ms = (self.clock() - t0) * 1000
            self.last_stats = TraversalStats(
                seed_entities=(),
                ambiguous_terms=tuple(ambiguous),
                timed_out=link_timed_out,
                stop_reason="timed_out" if link_timed_out else "no_seed_entities",
                traversal_ms=traversal_ms,
                elapsed_ms=traversal_ms,
            )
            return []

        query_tokens = {t.lower() for t in _WORD_RE.findall(query)}

        # Heap entries: (-priority, hop, node_id, path_str, path_nodes)
        heap: list[tuple[float, int, str, str, frozenset[str]]] = []
        for sid in seed_ids:
            name = str(self.kg.graph.nodes[sid]["name"])
            if len(heap) >= cfg.max_heap_size:
                break
            heapq.heappush(heap, (-1.0, 0, sid, name, frozenset((sid,))))

        # Allow a strictly shorter path to revisit a node previously expanded via a longer path.
        best_hop: dict[str, int] = {}
        chunk_scores: dict[str, float] = {}
        chunk_reasons: dict[str, list[str]] = {}
        paths_seen: list[str] = []
        expanded_nodes = 0
        traversed_edges = 0
        max_hop_reached = 0
        timed_out = link_timed_out
        hit_node_budget = False
        hit_edge_budget = False
        hit_heap_budget = False
        stop_reason = "timed_out" if link_timed_out else "exhausted"

        while heap and not timed_out:
            if self.clock() >= deadline:
                timed_out = True
                stop_reason = "timed_out"
                break
            _, hop, node_id, path_str, path_nodes = heapq.heappop(heap)
            if node_id in best_hop and hop >= best_hop[node_id]:
                continue
            if expanded_nodes >= cfg.max_expanded_nodes:
                hit_node_budget = True
                stop_reason = "max_expanded_nodes"
                break

            best_hop[node_id] = hop
            expanded_nodes += 1
            max_hop_reached = max(max_hop_reached, hop)

            if hop >= cfg.max_hops:
                continue

            for nbr, relation, data, arrow in self._iter_incident_edges(node_id, cfg.bidirectional):
                if self.clock() >= deadline:
                    timed_out = True
                    stop_reason = "timed_out"
                    break
                if traversed_edges >= cfg.max_edges:
                    hit_edge_budget = True
                    stop_reason = "max_edges"
                    break
                if cfg.allowed_relations is not None and relation not in cfg.allowed_relations:
                    continue
                # Per-path cycle prevention without blocking strictly shorter alternate paths.
                if nbr in path_nodes:
                    continue
                next_hop = hop + 1
                if nbr in best_hop and next_hop >= best_hop[nbr]:
                    continue

                traversed_edges += 1
                nbr_name = str(self.kg.graph.nodes[nbr]["name"])
                conf = float(data.get("confidence", 1.0))
                edge_score = self._edge_priority(relation, nbr_name, conf, next_hop, query_tokens)
                new_path = f"{path_str} {arrow}[{relation}]{arrow} {nbr_name}"
                if len(paths_seen) < 20:
                    paths_seen.append(new_path)

                for cid in data.get("source_chunk_ids", ()):
                    if self.clock() >= deadline:
                        timed_out = True
                        stop_reason = "timed_out"
                        break
                    prev = chunk_scores.get(cid, 0.0)
                    chunk_scores[cid] = max(prev, edge_score) + (0.05 if prev > 0 else 0.0)
                    reasons = chunk_reasons.setdefault(cid, [])
                    if new_path not in reasons and len(reasons) < 5:
                        reasons.append(new_path)

                if timed_out:
                    break
                if len(heap) >= cfg.max_heap_size:
                    hit_heap_budget = True
                    if stop_reason == "exhausted":
                        stop_reason = "max_heap_size"
                    continue
                heapq.heappush(heap, (-edge_score, next_hop, nbr, new_path, path_nodes | {nbr}))

            if hit_edge_budget or timed_out:
                break

        traversal_ms = (self.clock() - t0) * 1000
        if not chunk_scores:
            elapsed_ms = (self.clock() - t0) * 1000
            self.last_stats = TraversalStats(
                seed_entities=tuple(seed_ids),
                ambiguous_terms=tuple(ambiguous),
                expanded_nodes=expanded_nodes,
                traversed_edges=traversed_edges,
                max_hop_reached=max_hop_reached,
                timed_out=timed_out,
                hit_node_budget=hit_node_budget,
                hit_edge_budget=hit_edge_budget,
                hit_heap_budget=hit_heap_budget,
                stop_reason=stop_reason,
                traversal_ms=traversal_ms,
                elapsed_ms=elapsed_ms,
                paths=tuple(paths_seen),
            )
            return []

        chunk_map = self.store.get_chunks_by_ids(list(chunk_scores.keys()))
        ranked = sorted(
            ((score, cid) for cid, score in chunk_scores.items() if cid in chunk_map),
            key=lambda item: (-item[0], item[1]),
        )
        elapsed_ms = (self.clock() - t0) * 1000
        self.last_stats = TraversalStats(
            seed_entities=tuple(seed_ids),
            ambiguous_terms=tuple(ambiguous),
            expanded_nodes=expanded_nodes,
            traversed_edges=traversed_edges,
            max_hop_reached=max_hop_reached,
            timed_out=timed_out,
            hit_node_budget=hit_node_budget,
            hit_edge_budget=hit_edge_budget,
            hit_heap_budget=hit_heap_budget,
            stop_reason=stop_reason,
            traversal_ms=traversal_ms,
            elapsed_ms=elapsed_ms,
            paths=tuple(paths_seen),
        )
        return [
            Candidate(
                chunk=chunk_map[cid],
                score=score,
                rank=rank,
                retriever=self.name,
                reasons=tuple(chunk_reasons[cid][:3]),
            )
            for rank, (score, cid) in enumerate(ranked[:top_k], start=1)
        ]
