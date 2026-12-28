"""Explainable heuristic evidence sufficiency and contradiction checking."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from graphrag.config import EvidenceConfig
from graphrag.graph import KnowledgeGraph
from graphrag.models import Candidate

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_IDENTIFIER_RE = re.compile(
    r"^(?:[A-Za-z]+-\d+(?:[-_][A-Za-z0-9]+)*|v\d+\.\d+(?:\.\d+)*|[A-Za-z]+_[A-Za-z0-9_]+|[A-Za-z0-9]+/[A-Za-z0-9_./-]+)$",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "my", "not", "of", "on",
        "or", "the", "this", "to", "what", "when", "where", "which", "who",
        "why", "will", "with", "period", "tell", "me", "about",
    }
)
# Functional relations where two distinct objects for the same subject conflict.
_FUNCTIONAL_RELATIONS = frozenset({"OWNED_BY", "LOCATED_IN"})
_OPPOSING_STATUS_PAIRS = (
    ("enabled", "disabled"),
    ("supported", "unsupported"),
    ("active", "inactive"),
    ("required", "optional"),
)


@dataclass(frozen=True)
class EvidenceAssessment:
    """Result of heuristic evidence sufficiency evaluation.

    NOTE: score, relevance, coverage, and completeness are uncalibrated
    heuristic proxies in [0, 1]—never calibrated answer-confidence probabilities.
    """

    sufficient: bool
    score: float
    relevance: float
    coverage: float
    completeness: float
    reasons: tuple[str, ...] = ()
    missing_terms: tuple[str, ...] = ()
    missing_identifiers: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    has_valid_provenance: bool = False
    bridge_chunk_ids: tuple[str, ...] = ()
    details: dict[str, object] = field(default_factory=dict)


_RAW_SIGNAL_RE = re.compile(r"^(?P<name>[A-Za-z0-9_]+):rank=\d+:raw=(?P<val>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
_FUSED_RETRIEVERS = frozenset({"hybrid_rrf", "adaptive_rrf", "always_on"})


def _extract_raw_signals(candidate: Candidate) -> list[tuple[str, float]]:
    """Recover original (retriever_name, raw_score) signals preserved through RRF."""
    signals: list[tuple[str, float]] = []
    for reason in candidate.reasons:
        match = _RAW_SIGNAL_RE.match(reason)
        if match:
            try:
                val = float(match.group("val"))
            except ValueError:
                continue
            signals.append((match.group("name"), val))
    return signals


def _exact_id_in_text(identifier: str, text: str) -> bool:
    pattern = (
        rf"(?<![A-Za-z0-9\-_])(?<![A-Za-z0-9][./])"
        rf"{re.escape(identifier)}"
        rf"(?![A-Za-z0-9\-_])(?![./][A-Za-z0-9])"
    )
    return bool(re.search(pattern, text, re.IGNORECASE))


class EvidenceChecker:
    """Evaluate retrieved candidate evidence against configurable heuristics."""

    def __init__(
        self,
        config: EvidenceConfig | None = None,
        *,
        knowledge_graph: KnowledgeGraph | None = None,
    ) -> None:
        self.config = config or EvidenceConfig()
        self.kg = knowledge_graph

    def _score_retriever_relevance(self, retriever_name: str, raw: float) -> float:
        cfg = self.config
        if retriever_name == "bm25":
            norm = min(1.0, max(0.0, raw / max(cfg.bm25_saturation, 1e-6)))
            return norm * 0.5 if raw < cfg.min_bm25_relevance else norm
        if retriever_name == "dense":
            norm = max(0.0, min(1.0, raw))
            return norm * 0.4 if raw < cfg.min_dense_cosine else norm
        if retriever_name == "graph":
            norm = min(1.0, max(0.0, raw))
            return norm * 0.5 if raw < cfg.min_graph_score else norm
        if retriever_name in _FUSED_RETRIEVERS:
            norm = min(1.0, max(0.0, raw / 0.033))
            return norm * 0.4 if raw < cfg.min_rrf_score else norm
        return max(0.0, min(1.0, raw))

    def _normalized_relevance(self, candidates: Sequence[Candidate]) -> float:
        if not candidates:
            return 0.0
        best = 0.0
        for cand in candidates[:3]:
            raw_signals = _extract_raw_signals(cand)
            if cand.retriever in _FUSED_RETRIEVERS and raw_signals:
                # Score original retriever signals rather than treating RRF rank sum as relevance.
                norm = max(self._score_retriever_relevance(name, val) for name, val in raw_signals)
            else:
                norm = self._score_retriever_relevance(cand.retriever, float(cand.score))
            if norm > best:
                best = norm
        return best

    def _detect_contradictions(
        self,
        candidates: Sequence[Candidate],
        identifiers: Sequence[str],
    ) -> list[str]:
        """Heuristic contradiction check over candidate-linked graph edges and exact IDs.

        Limitations: only checks conflicting functional graph relations (OWNED_BY,
        LOCATED_IN) and opposing status keywords around exact IDs—not general NLI.
        """
        contradictions: list[str] = []
        chunk_ids = {c.chunk.chunk_id for c in candidates}

        # 1. Inspect only edges referenced by candidate chunks (avoids full graph scan).
        if self.kg is not None and chunk_ids:
            claims: dict[tuple[str, str], dict[str, set[str]]] = {}
            candidate_edges = (
                self.kg.edges_for_chunks(chunk_ids)
                if hasattr(self.kg, "edges_for_chunks")
                else self.kg.all_edges()
            )
            for edge in candidate_edges:
                if edge.relation not in _FUNCTIONAL_RELATIONS:
                    continue
                overlap = set(edge.source_chunk_ids) & chunk_ids
                if not overlap:
                    continue
                claims.setdefault((edge.source_entity_id, edge.relation), {}).setdefault(
                    edge.target_entity_id, set()
                ).update(overlap)
            for (subj, rel), targets in claims.items():
                if len(targets) > 1:
                    subj_ent = self.kg.get_entity(subj)
                    subj_name = subj_ent.name if subj_ent else subj
                    obj_names = sorted(
                        (self.kg.get_entity(t).name if self.kg.get_entity(t) else t)
                        for t in targets
                    )
                    contradictions.append(
                        f"Conflicting {rel} claims for {subj_name}: {', '.join(obj_names)}"
                    )

        # 2. Check opposing status keywords referencing the same exact identifier.
        if identifiers and len(candidates) >= 2:
            for ident in identifiers:
                ident_texts = [
                    c.chunk.text.lower()
                    for c in candidates
                    if _exact_id_in_text(ident, f"{c.chunk.section}\n{c.chunk.text}")
                ]
                if len(ident_texts) < 2:
                    continue
                for pos, neg in _OPPOSING_STATUS_PAIRS:
                    has_pos = any(re.search(rf"\b{pos}\b", t) for t in ident_texts)
                    has_neg = any(re.search(rf"\b{neg}\b", t) for t in ident_texts)
                    if has_pos and has_neg:
                        msg = f"Opposing status claims ({pos}/{neg}) for identifier {ident}"
                        if msg not in contradictions:
                            contradictions.append(msg)
        return contradictions

    def assess(
        self,
        query: str,
        candidates: Sequence[Candidate],
        *,
        expected_bridge_chunk_ids: Sequence[str] = (),
    ) -> EvidenceAssessment:
        cfg = self.config
        if not candidates:
            return EvidenceAssessment(
                sufficient=False,
                score=0.0,
                relevance=0.0,
                coverage=0.0,
                completeness=0.0,
                reasons=("no_candidates",),
                has_valid_provenance=False,
            )

        valid_provenance = all(
            bool(c.chunk.chunk_id and c.chunk.source and c.chunk.text.strip())
            for c in candidates
        )
        combined_text = "\n".join(f"{c.chunk.section}\n{c.chunk.text}" for c in candidates)
        combined_low = combined_text.lower()

        tokens = _TOKEN_RE.findall(query or "")
        identifiers = tuple(t for t in tokens if _IDENTIFIER_RE.match(t))
        content_terms = sorted(
            {t.lower() for t in tokens if t.lower() not in _STOPWORDS and len(t) >= 3}
        )

        missing_ids = tuple(i for i in identifiers if not _exact_id_in_text(i, combined_text))
        missing_terms = tuple(
            t for t in content_terms if not re.search(rf"\b{re.escape(t)}\b", combined_low)
        )

        # Coverage proxy (E): term overlap + exact identifiers + optional linked entities.
        if content_terms:
            term_cov = (len(content_terms) - len(missing_terms)) / len(content_terms)
        else:
            term_cov = 1.0
        id_cov = (
            (len(identifiers) - len(missing_ids)) / len(identifiers)
            if identifiers
            else 1.0
        )

        linked_entity_cov = 1.0
        missing_entities: list[str] = []
        if self.kg is not None and self.kg.node_count > 0:
            seeds, _, _ = self.kg.link_query_entities(query)
            if seeds:
                present = 0
                for sid in seeds:
                    ent = self.kg.get_entity(sid)
                    if ent and ent.name.lower() in combined_low:
                        present += 1
                    elif ent:
                        missing_entities.append(ent.name)
                linked_entity_cov = present / len(seeds)

        # When a dense signal (direct or preserved through RRF) is strong, soften strict
        # lexical-term misses for paraphrases while still penalizing low-cosine unanswerables.
        dense_threshold = max(cfg.min_dense_cosine, 0.50)
        has_strong_dense = False
        for c in candidates[:2]:
            if c.retriever == "dense" and c.score >= dense_threshold:
                has_strong_dense = True
                break
            if c.retriever in _FUSED_RETRIEVERS:
                if any(name == "dense" and val >= dense_threshold for name, val in _extract_raw_signals(c)):
                    has_strong_dense = True
                    break
        if has_strong_dense and not identifiers:
            term_cov = max(term_cov, 0.65)

        coverage = 0.45 * term_cov + 0.35 * id_cov + 0.20 * linked_entity_cov

        # Completeness proxy (C): provenance + graph bridge retention + multi-chunk support.
        bridge_ids = tuple(sorted(set(expected_bridge_chunk_ids)))
        cand_ids = {c.chunk.chunk_id for c in candidates}
        if bridge_ids:
            bridge_cov = len(set(bridge_ids) & cand_ids) / len(bridge_ids)
        else:
            bridge_cov = 1.0 if len(candidates) >= 1 else 0.0
        prov_score = 1.0 if valid_provenance else 0.0
        has_graph_path = any(
            ("->[" in " ".join(c.reasons) or "<-[" in " ".join(c.reasons)) for c in candidates
        )
        path_bonus = 1.0 if (has_graph_path or not self._looks_relational(query)) else 0.6
        completeness = 0.45 * prov_score + 0.35 * bridge_cov + 0.20 * path_bonus

        relevance = self._normalized_relevance(candidates)
        contradictions = tuple(self._detect_contradictions(candidates, identifiers))

        score = (
            cfg.relevance_weight * relevance
            + cfg.coverage_weight * coverage
            + cfg.completeness_weight * completeness
        )
        score = max(0.0, min(1.0, score))

        reasons: list[str] = []
        sufficient = True

        if not valid_provenance:
            sufficient = False
            reasons.append("invalid_provenance")
        if cfg.require_exact_identifiers and missing_ids:
            sufficient = False
            reasons.append(f"missing_exact_identifiers:{','.join(missing_ids)}")
        if content_terms and term_cov == 0.0 and not has_strong_dense:
            sufficient = False
            reasons.append("no_query_term_overlap")
        if cfg.require_all_linked_entities and missing_entities:
            sufficient = False
            reasons.append(f"missing_entities:{','.join(missing_entities)}")
        if cfg.abstain_on_contradiction and contradictions:
            sufficient = False
            reasons.append("contradictory_evidence")
        if score < cfg.sufficiency_threshold:
            sufficient = False
            reasons.append(f"score_below_threshold:{score:.3f}<{cfg.sufficiency_threshold:.3f}")
        if sufficient:
            reasons.append(f"heuristic_sufficient:{score:.3f}")

        return EvidenceAssessment(
            sufficient=sufficient,
            score=score,
            relevance=relevance,
            coverage=coverage,
            completeness=completeness,
            reasons=tuple(reasons),
            missing_terms=missing_terms,
            missing_identifiers=missing_ids,
            contradictions=contradictions,
            has_valid_provenance=valid_provenance,
            bridge_chunk_ids=bridge_ids,
            details={
                "term_coverage": round(term_cov, 4),
                "identifier_coverage": round(id_cov, 4),
                "entity_coverage": round(linked_entity_cov, 4),
                "bridge_coverage": round(bridge_cov, 4),
                "has_graph_path": has_graph_path,
            },
        )

    @staticmethod
    def _looks_relational(query: str) -> bool:
        low = (query or "").lower()
        return any(
            word in low
            for word in ("owns", "owned", "manages", "developed", "depends", "department", "division")
        )
