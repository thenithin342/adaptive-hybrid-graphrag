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
    allow_escalation: bool = True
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
class ContextConfig:
    """Token budget configuration for grounded prompt context construction."""

    max_context_tokens: int = 1536
    prompt_overhead_tokens: int = 160
    reserved_output_tokens: int = 256
    require_bridge_chunks: bool = True

    def __post_init__(self) -> None:
        if self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if self.prompt_overhead_tokens < 0 or self.reserved_output_tokens < 0:
            raise ValueError("overhead and reserved output tokens must be non-negative")
        if self.available_evidence_tokens <= 0:
            raise ValueError(
                "max_context_tokens must exceed prompt_overhead_tokens + reserved_output_tokens"
            )

    @property
    def available_evidence_tokens(self) -> int:
        return self.max_context_tokens - self.prompt_overhead_tokens - self.reserved_output_tokens


@dataclass(frozen=True)
class GenerationConfig:
    """Provider-agnostic generation adapter configuration (API-free mock by default)."""

    provider: str = "mock"
    model: str = "mock-grounded-v1"
    timeout_s: float = 30.0
    temperature: float = 0.0
    answer_style: str = "grounded"  # "grounded" (default) or "short_span" (QA eval only)
    api_key_env: str = "GRAPHRAG_LLM_API_KEY"
    base_url_env: str = "GRAPHRAG_LLM_BASE_URL"

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.answer_style not in {"grounded", "short_span"}:
            raise ValueError(f"Unsupported answer_style: {self.answer_style!r}")


@dataclass(frozen=True)
class EngineConfig:
    """Combined configuration for AdaptiveRetrievalEngine."""

    router: RouterConfig = field(default_factory=RouterConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    budget: EngineBudgetConfig = field(default_factory=EngineBudgetConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
