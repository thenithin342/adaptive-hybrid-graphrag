"""Budget-aware adaptive retrieval engine with escalation, reuse, and abstention."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from graphrag.config import EngineConfig
from graphrag.evidence import EvidenceAssessment, EvidenceChecker
from graphrag.graph import KnowledgeGraph
from graphrag.models import Candidate, QueryResult, RetrievalTrace, Retriever
from graphrag.retrieval import reciprocal_rank_fusion
from graphrag.routing import RoutingDecision, RuleRouter


@dataclass(frozen=True)
class AdaptiveQueryRecord:
    """Extended observability record returned alongside QueryResult."""

    result: QueryResult
    routing: RoutingDecision
    assessments: tuple[tuple[str, EvidenceAssessment], ...]
    retrieval_ops: int
    errors: tuple[str, ...]
    abstention_reason: str = ""
    retrieval_ms: float = 0.0
    total_ms: float = 0.0
    budget_exceeded: bool = False
    deadline_ms: float = 0.0


class AdaptiveRetrievalEngine:
    """Execute initial route, check sufficiency, escalate within budget, or abstain.

    Reuses already-executed retriever results rather than repeating work, preserves
    graph bridge evidence across fusion, handles retriever errors gracefully, and
    records full provenance/routing traces. Performs NO LLM generation (M4 scope).
    """

    def __init__(
        self,
        retrievers: Mapping[str, Retriever],
        *,
        config: EngineConfig | None = None,
        router: RuleRouter | None = None,
        evidence_checker: EvidenceChecker | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.retrievers = dict(retrievers)
        self.config = config or EngineConfig()
        self.kg = knowledge_graph
        self.router = router or RuleRouter(self.config.router, knowledge_graph=knowledge_graph)
        self.evidence_checker = evidence_checker or EvidenceChecker(
            self.config.evidence, knowledge_graph=knowledge_graph
        )
        self.clock = clock

    def _expand_strategy(self, strategy: str) -> list[str]:
        """Expand 'hybrid_rrf' into its constituent base strategies to avoid duplicate work."""
        if strategy == "hybrid_rrf":
            base = [s for s in ("bm25", "dense") if s in self.retrievers]
            if base:
                return base
        return [strategy] if strategy in self.retrievers else []

    def _next_unused_strategy(self, executed: set[str]) -> str | None:
        for candidate in self.config.budget.escalation_order:
            if candidate in self.retrievers and candidate not in executed:
                return candidate
        for candidate in sorted(self.retrievers.keys()):
            if candidate != "hybrid_rrf" and candidate not in executed:
                return candidate
        return None

    def _fuse_and_preserve_bridges(
        self,
        results_by_strategy: Mapping[str, Sequence[Candidate]],
        *,
        top_k: int,
    ) -> tuple[list[Candidate], list[str]]:
        active_lists = [list(cands) for cands in results_by_strategy.values() if cands]
        if not active_lists:
            return [], []

        if len(active_lists) == 1:
            fused = list(active_lists[0][:top_k])
        else:
            fused = reciprocal_rank_fusion(
                active_lists,
                k=self.config.budget.rrf_k,
                top_k=max(top_k, top_k + self.config.budget.max_bridge_chunks),
                retriever_name="adaptive_rrf",
            )

        graph_cands = list(results_by_strategy.get("graph", ()))
        bridge_ids = [
            c.chunk.chunk_id
            for c in graph_cands[: self.config.budget.max_bridge_chunks]
            if any(("->[" in r or "<-[" in r) for r in c.reasons)
        ]

        if not self.config.budget.preserve_graph_bridges or not bridge_ids:
            return fused[:top_k], bridge_ids

        # Keep top fused items and ensure critical graph bridge chunks are not pruned.
        selected = fused[:top_k]
        selected_ids = {c.chunk.chunk_id for c in selected}
        graph_map = {c.chunk.chunk_id: c for c in graph_cands}
        for bid in bridge_ids:
            if bid in selected_ids:
                continue
            bridge_cand = graph_map.get(bid)
            if bridge_cand is None:
                continue
            if len(selected) < top_k:
                selected.append(bridge_cand)
            elif len(selected) < top_k + self.config.budget.max_bridge_chunks:
                selected.append(bridge_cand)
            selected_ids.add(bid)

        return selected, bridge_ids

    def run(self, query: str, *, top_k: int | None = None) -> AdaptiveQueryRecord:
        """Execute adaptive retrieval with cooperative time-budget reporting.

        Late-evidence policy:
        - If a non-interruptible op finishes after deadline and evidence is sufficient:
          return the evidence (abstained=False), set stop_reason='sufficient_evidence_after_deadline',
          set budget_exceeded=True, and skip any further operations.
        - If deadline is exceeded and evidence is insufficient: do not escalate further,
          abstain explicitly with stop_reason='timed_out' and budget_exceeded=True.
        """
        t_start = self.clock()
        budget = self.config.budget
        effective_top_k = top_k if top_k is not None else budget.top_k
        deadline = t_start + (budget.max_time_ms / 1000.0)

        if not query or not query.strip() or effective_top_k <= 0:
            routing = self.router.route(query)
            elapsed = (self.clock() - t_start) * 1000
            trace = RetrievalTrace(
                initial_route=routing.strategy,
                strategies_used=(),
                escalated=False,
                stop_reason="invalid_query",
                sufficiency_score=0.0,
                elapsed_ms=elapsed,
                notes=("abstention:invalid_query",),
            )
            result = QueryResult(
                query=query,
                answer=None,
                citations=(),
                candidates=(),
                trace=trace,
                abstained=True,
            )
            return AdaptiveQueryRecord(
                result=result,
                routing=routing,
                assessments=(),
                retrieval_ops=0,
                errors=(),
                abstention_reason="invalid_query",
                retrieval_ms=0.0,
                total_ms=elapsed,
            )

        routing = self.router.route(query)
        results_by_strategy: dict[str, list[Candidate]] = {}
        executed_order: list[str] = []
        executed_set: set[str] = set()
        assessments: list[tuple[str, EvidenceAssessment]] = []
        errors: list[str] = []
        notes: list[str] = [f"router_rules:{','.join(routing.triggered_rules)}"]
        retrieval_ops = 0
        retrieval_ms = 0.0
        escalated = False
        budget_exceeded = False
        stop_reason = "strategies_exhausted"

        def check_deadline(phase: str) -> bool:
            nonlocal budget_exceeded
            now = self.clock()
            if now >= deadline:
                if not budget_exceeded:
                    budget_exceeded = True
                    over_ms = (now - t_start) * 1000
                    notes.append(
                        f"budget_overrun:{phase}:elapsed_ms={over_ms:.2f}>budget_ms={budget.max_time_ms:.2f}"
                    )
                return True
            return False

        def execute_strategy(name: str) -> bool:
            nonlocal retrieval_ops, retrieval_ms, stop_reason
            if name in executed_set or name not in self.retrievers:
                return False
            if retrieval_ops >= budget.max_retrieval_ops:
                stop_reason = "max_retrieval_ops"
                return False
            if check_deadline(f"before_{name}"):
                stop_reason = "timed_out"
                return False

            executed_set.add(name)
            executed_order.append(name)
            retrieval_ops += 1
            op_t0 = self.clock()
            retriever = self.retrievers[name]
            saved_graph_cfg = None
            try:
                # Propagate remaining cooperative budget to GraphRetriever when applicable.
                if name == "graph" and hasattr(retriever, "config") and hasattr(retriever.config, "max_time_ms"):
                    remaining_ms = max(0.01, (deadline - op_t0) * 1000)
                    if remaining_ms < retriever.config.max_time_ms:
                        saved_graph_cfg = retriever.config
                        retriever.config = replace(saved_graph_cfg, max_time_ms=remaining_ms)
                fetch_k = (
                    max(effective_top_k, budget.max_bridge_chunks)
                    if name == "graph" and budget.preserve_graph_bridges
                    else effective_top_k
                )
                cands = retriever.retrieve(query, top_k=fetch_k)
                results_by_strategy[name] = list(cands)
            except Exception as exc:
                msg = f"retriever_error:{name}:{type(exc).__name__}:{exc}"
                errors.append(msg)
                notes.append(msg)
                results_by_strategy[name] = []
            finally:
                if saved_graph_cfg is not None:
                    retriever.config = saved_graph_cfg
                retrieval_ms += (self.clock() - op_t0) * 1000
                check_deadline(f"after_{name}")
            return True

        # Phase 1: Execute initial routed strategy (expanding hybrid_rrf cleanly to avoid duplicate work).
        initial_strategies = self._expand_strategy(routing.strategy)
        for strat in initial_strategies:
            if not execute_strategy(strat):
                break

        fused, bridge_ids = self._fuse_and_preserve_bridges(
            results_by_strategy, top_k=effective_top_k
        )
        assessment = self.evidence_checker.assess(
            query,
            fused,
            expected_bridge_chunk_ids=bridge_ids,
        )
        check_deadline("after_assessment")
        step_label = "+".join(executed_order) if executed_order else routing.strategy
        assessments.append((step_label, assessment))

        if assessment.sufficient:
            stop_reason = (
                "sufficient_evidence_after_deadline"
                if budget_exceeded
                else "sufficient_evidence"
            )
        elif not budget.allow_escalation:
            stop_reason = "fallback_disabled"
            notes.append("escalation:disabled")
        else:
            # Phase 2: Budget-aware escalation to unused complementary strategies.
            while not assessment.sufficient:
                if retrieval_ops >= budget.max_retrieval_ops:
                    stop_reason = "max_retrieval_ops"
                    break
                if check_deadline("before_escalation"):
                    stop_reason = "timed_out"
                    break
                next_strat = self._next_unused_strategy(executed_set)
                if next_strat is None:
                    stop_reason = "strategies_exhausted"
                    break
                escalated = True
                esc_reason = ",".join(assessment.reasons) or "insufficient_evidence"
                notes.append(f"escalate_to:{next_strat}:reason={esc_reason}")
                if not execute_strategy(next_strat):
                    break
                fused, bridge_ids = self._fuse_and_preserve_bridges(
                    results_by_strategy, top_k=effective_top_k
                )
                assessment = self.evidence_checker.assess(
                    query,
                    fused,
                    expected_bridge_chunk_ids=bridge_ids,
                )
                check_deadline("after_assessment")
                assessments.append(("+".join(executed_order), assessment))
                if assessment.sufficient:
                    stop_reason = (
                        "sufficient_evidence_after_deadline"
                        if budget_exceeded
                        else "sufficient_evidence"
                    )
                    break

        abstained = not assessment.sufficient
        abstention_reason = ""
        if abstained:
            reason_parts = list(assessment.reasons)
            if stop_reason in {"max_retrieval_ops", "timed_out", "strategies_exhausted"}:
                reason_parts.append(stop_reason)
            abstention_reason = ";".join(reason_parts) or "insufficient_evidence"
            notes.append(f"abstention:{abstention_reason}")

        if bridge_ids:
            notes.append(f"bridge_chunks:{','.join(bridge_ids)}")
        notes.append(f"retrieval_ops:{retrieval_ops}")

        total_ms = (self.clock() - t_start) * 1000
        citations = tuple(c.chunk.chunk_id for c in fused)
        trace = RetrievalTrace(
            initial_route=routing.strategy,
            strategies_used=tuple(executed_order),
            escalated=escalated,
            stop_reason=stop_reason,
            sufficiency_score=assessment.score,
            elapsed_ms=total_ms,
            notes=tuple(notes),
        )
        result = QueryResult(
            query=query,
            answer=None,  # M3 performs retrieval/routing only; generation is M4.
            citations=citations,
            candidates=tuple(fused),
            trace=trace,
            abstained=abstained,
        )
        return AdaptiveQueryRecord(
            result=result,
            routing=routing,
            assessments=tuple(assessments),
            retrieval_ops=retrieval_ops,
            errors=tuple(errors),
            abstention_reason=abstention_reason,
            retrieval_ms=retrieval_ms,
            total_ms=total_ms,
            budget_exceeded=budget_exceeded,
            deadline_ms=budget.max_time_ms,
        )
