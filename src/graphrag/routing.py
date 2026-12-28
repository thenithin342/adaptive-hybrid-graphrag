"""Deterministic, explainable rule-based query router for M3."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from graphrag.config import RouterConfig
from graphrag.graph import KnowledgeGraph

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_IDENTIFIER_RE = re.compile(
    r"^(?:[A-Za-z]+-\d+(?:[-_][A-Za-z0-9]+)*|v\d+\.\d+(?:\.\d+)*|[A-Za-z]+_[A-Za-z0-9_]+|[A-Za-z0-9]+/[A-Za-z0-9_./-]+)$",
    re.IGNORECASE,
)

_RELATION_TERMS = frozenset(
    {
        "own", "owns", "owned", "owner", "manage", "manages", "managed", "lead",
        "leads", "develop", "developed", "build", "built", "create", "created",
        "depend", "depends", "dependency", "report", "reports", "department",
        "division", "team", "located", "location", "part", "belong", "belongs",
        "maintain", "maintained", "operate", "operates",
    }
)
_MULTIHOP_CUES = (
    re.compile(r"['’]s\s+(?:team|department|division|product|system|service|manager|owner)", re.IGNORECASE),
    re.compile(r"\b(?:which|what|who)\s+\w+\s+(?:owns?|manages?|leads?|developed|built|created|depends?|reports?)\b", re.IGNORECASE),
    re.compile(r"\b(?:dependency|chain|indirect|upstream|downstream|through|via)\b", re.IGNORECASE),
    re.compile(r"\b(?:that|which|who)\s+(?:was\s+)?(?:developed|built|created|managed|led|owned|used)\s+by\b", re.IGNORECASE),
)
_PARAPHRASE_STARTERS = frozenset({"why", "how", "explain", "describe", "troubleshoot", "reason"})
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "my", "not", "of", "on",
        "or", "the", "this", "to", "what", "when", "where", "which", "who",
        "why", "will", "with",
    }
)


@dataclass(frozen=True)
class RoutingDecision:
    """Recorded decision produced by a query router."""

    strategy: str
    triggered_rules: tuple[str, ...]
    features: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class RuleRouter:
    """Configurable, deterministic rule-based router over retrieval strategies.

    Selects among 'bm25', 'dense', 'hybrid_rrf', and 'graph' using surface
    query features and optional entity-linking count (zero LLM/API calls).
    """

    def __init__(
        self,
        config: RouterConfig | None = None,
        *,
        knowledge_graph: KnowledgeGraph | None = None,
    ) -> None:
        self.config = config or RouterConfig()
        self.kg = knowledge_graph

    def route(self, query: str) -> RoutingDecision:
        raw = (query or "").strip()
        if not raw:
            return RoutingDecision(
                strategy="bm25",
                triggered_rules=("empty_query_default",),
                features={"token_count": 0},
                reason="Empty query defaults to cheapest lexical route.",
            )

        tokens = _TOKEN_RE.findall(raw)
        low_tokens = [t.lower() for t in tokens]
        content_tokens = [t for t in low_tokens if t not in _STOPWORDS]
        identifiers = tuple(t for t in tokens if _IDENTIFIER_RE.match(t))
        relation_hits = tuple(sorted(set(low_tokens) & _RELATION_TERMS))
        multihop_match = any(pat.search(raw) for pat in _MULTIHOP_CUES)
        has_question_mark = raw.endswith("?")
        starts_paraphrase = bool(low_tokens and low_tokens[0] in _PARAPHRASE_STARTERS)

        linked_entity_count = 0
        ambiguous_terms: tuple[str, ...] = ()
        if self.kg is not None and self.kg.node_count > 0:
            seeds, amb, _ = self.kg.link_query_entities(raw)
            linked_entity_count = len(seeds)
            ambiguous_terms = tuple(amb)

        features: dict[str, Any] = {
            "token_count": len(tokens),
            "content_token_count": len(content_tokens),
            "identifiers": list(identifiers),
            "relation_terms": list(relation_hits),
            "multihop_cue": multihop_match,
            "starts_paraphrase": starts_paraphrase,
            "linked_entity_count": linked_entity_count,
            "ambiguous_terms": list(ambiguous_terms),
        }

        rules: list[str] = []

        # 1. Exact identifiers + relation/multi-hop -> hybrid_rrf (mixed needs).
        if identifiers and (multihop_match or len(relation_hits) >= 2):
            rules.extend(("has_exact_identifier", "mixed_relationship_signal"))
            return RoutingDecision(
                strategy="hybrid_rrf",
                triggered_rules=tuple(rules),
                features=features,
                reason="Query combines exact identifier with relationship/multi-hop cues.",
            )

        # 2. Exact identifiers or error codes -> BM25.
        if self.config.prefer_bm25_on_identifiers and identifiers:
            rules.append("exact_identifier_match")
            return RoutingDecision(
                strategy="bm25",
                triggered_rules=tuple(rules),
                features=features,
                reason=f"Detected exact identifier(s): {', '.join(identifiers)}.",
            )

        # 3. Multi-hop / relational queries -> Graph.
        if self.config.prefer_graph_on_multihop_cues and (
            multihop_match
            or (len(relation_hits) >= 2 and (linked_entity_count >= 1 or has_question_mark))
            or (linked_entity_count >= 1 and len(relation_hits) >= 1)
        ):
            if multihop_match:
                rules.append("multihop_syntax_cue")
            if relation_hits:
                rules.append("relationship_terms_present")
            if linked_entity_count >= 1:
                rules.append("linked_seed_entities")
            return RoutingDecision(
                strategy="graph",
                triggered_rules=tuple(rules),
                features=features,
                reason="Query asks about connected entities or explicit relationships.",
            )

        # 4. Ambiguous entity terms -> hybrid_rrf.
        if ambiguous_terms:
            rules.append("ambiguous_entity_alias")
            return RoutingDecision(
                strategy="hybrid_rrf",
                triggered_rules=tuple(rules),
                features=features,
                reason="Ambiguous entity mention favors combined lexical and semantic search.",
            )

        # 5. Paraphrase / natural-language explanatory question -> dense.
        if self.config.prefer_dense_on_paraphrase and (
            starts_paraphrase
            or (has_question_mark and len(content_tokens) >= 4 and not relation_hits)
        ):
            rules.append("natural_language_paraphrase")
            return RoutingDecision(
                strategy="dense",
                triggered_rules=tuple(rules),
                features=features,
                reason="Natural-language question without exact code or relation cues.",
            )

        # 6. Short keyword lookup -> BM25.
        if len(tokens) <= self.config.short_keyword_max_tokens and not starts_paraphrase:
            rules.append("short_keyword_query")
            return RoutingDecision(
                strategy="bm25",
                triggered_rules=tuple(rules),
                features=features,
                reason="Short keyword-style query routed to fast lexical search.",
            )

        # 7. Default uncertain/mixed -> hybrid_rrf.
        rules.append("mixed_or_uncertain_default")
        return RoutingDecision(
            strategy="hybrid_rrf",
            triggered_rules=tuple(rules),
            features=features,
            reason="Mixed or uncertain query defaults to fixed BM25 + dense fusion.",
        )
