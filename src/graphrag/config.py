"""Configuration dataclasses for M3 adaptive routing, evidence checking, and engine budgets."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RouterConfig:
    """Thresholds and toggles for the deterministic rule-based router."""

    prefer_bm25_on_identifiers: bool = True
    prefer_graph_on_multihop_cues: bool = True
    prefer_dense_on_paraphrase: bool = True
    short_keyword_max_tokens: int = 4


@dataclass(frozen=True)
class EvidenceConfig:
    """Weights and thresholds for heuristic evidence sufficiency checking.

    All scores are uncalibrated heuristic proxies in [0, 1], NOT factual
    probabilities or answer-confidence guarantees. Tune only on validation data.
    """

    relevance_weight: float = 0.40
    coverage_weight: float = 0.35
    completeness_weight: float = 0.25
    sufficiency_threshold: float = 0.62
    min_bm25_relevance: float = 1.5
    bm25_saturation: float = 8.0
    min_dense_cosine: float = 0.35
    min_rrf_score: float = 0.015
    min_graph_score: float = 0.40
    require_exact_identifiers: bool = True
    require_all_linked_entities: bool = False
    abstain_on_contradiction: bool = True

    def __post_init__(self) -> None:
        total = self.relevance_weight + self.coverage_weight + self.completeness_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Evidence weights must sum to 1.0, got {total:.4f}")
        if not 0.0 <= self.sufficiency_threshold <= 1.0:
            raise ValueError("sufficiency_threshold must be in [0, 1]")


@dataclass(frozen=True)
class EngineBudgetConfig:
    """Resource budgets for online retrieval and adaptive escalation.

    max_time_ms is a cooperative deadline checked between retrieval operations,
    not a hard real-time guarantee.
    """

    max_retrieval_ops: int = 3
    max_time_ms: float = 250.0
    top_k: int = 5
    rrf_k: int = 60
    preserve_graph_bridges: bool = True
    max_bridge_chunks: int = 3
    escalation_order: tuple[str, ...] = ("bm25", "dense", "graph")

    def __post_init__(self) -> None:
        if self.max_retrieval_ops <= 0:
            raise ValueError("max_retrieval_ops must be positive")
        if self.max_time_ms <= 0:
            raise ValueError("max_time_ms must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")


@dataclass(frozen=True)
class EngineConfig:
    """Combined configuration for AdaptiveRetrievalEngine."""

    router: RouterConfig = field(default_factory=RouterConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    budget: EngineBudgetConfig = field(default_factory=EngineBudgetConfig)
