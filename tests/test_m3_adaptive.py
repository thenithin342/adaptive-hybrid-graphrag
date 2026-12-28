"""Offline unit and integration tests for M3 routing, sufficiency, and escalation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from graphrag.config import EngineBudgetConfig, EngineConfig, EvidenceConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.evidence import EvidenceChecker
from graphrag.graph import GraphRetriever, KnowledgeGraph
from graphrag.indexes import NumPyVectorIndex, SQLiteChunkStore, index_documents, l2_normalize
from graphrag.ingestion import ParsedDocument, chunk_document, compute_doc_id, compute_text_hash
from graphrag.models import Candidate, Chunk
from graphrag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever
from graphrag.routing import RuleRouter, RoutingDecision


class UnseenMockEmbedder:
    """Deterministic offline embedder for unseen M3 fixture corpora."""

    model_name = "mock-m3-6d"
    model_revision = "rev-m3"
    dimension = 6
    max_seq_length = 256

    _CONCEPTS = (
        ("power", "unplugged", "portable", "battery", "charge", "adapter"),
        ("k-9042", "certificate", "rotation", "expired", "tls"),
        ("nora", "pulse", "beacon", "audit"),
        ("storage", "archive", "backup"),
        ("e-5501", "enabled", "disabled", "feature"),
        ("zephyr", "warranty"),
    )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            low = text.lower()
            for col, terms in enumerate(self._CONCEPTS):
                if any(t in low for t in terms):
                    out[row, col] = 1.0
        return l2_normalize(out)


class CountingRetriever:
    """Wrapper recording invocation count and optionally failing once/always."""

    def __init__(self, inner, *, fail_exc: Exception | None = None) -> None:
        self.inner = inner
        self.name = inner.name
        self.fail_exc = fail_exc
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        self.calls += 1
        if self.fail_exc is not None:
            raise self.fail_exc
        return self.inner.retrieve(query, top_k=top_k)


class StaticRetriever:
    def __init__(self, name: str, candidates: list[Candidate]) -> None:
        self.name = name
        self._candidates = candidates
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        self.calls += 1
        return self._candidates[:top_k]


class FixedRouter:
    def __init__(self, strategy: str) -> None:
        self.strategy = strategy

    def route(self, query: str) -> RoutingDecision:
        return RoutingDecision(strategy=self.strategy, triggered_rules=("forced_test_route",))


def _make_doc(source: str, text: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id=compute_doc_id(source),
        source=source,
        title=source,
        text=text,
        content_hash=compute_text_hash(text),
        sections=(("", text),),
        metadata={"file_type": "txt"},
    )


def _build_unseen_env():
    docs = [
        _make_doc("codes.txt", "Error K-9042 occurs when the TLS certificate rotation expires."),
        _make_doc("power.txt", "Check battery cells and adapter wattage to extend runtime when unplugged."),
        _make_doc("h1.txt", "Nora manages Team Pulse."),
        _make_doc("h2.txt", "Team Pulse developed Service Beacon."),
        _make_doc("h3.txt", "Service Beacon is owned by Audit Division."),
        _make_doc("other.txt", "Cold archive storage holds nightly backups."),
    ]
    embedder = UnseenMockEmbedder()
    store = SQLiteChunkStore(":memory:")
    vec_index = NumPyVectorIndex(
        embedder.dimension,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    index_documents(docs, store, vec_index, embedder)
    kg = KnowledgeGraph()
    kg.add_chunks(store.all_chunks())
    bm25 = CountingRetriever(BM25Retriever(store))
    dense = CountingRetriever(DenseRetriever(store, vec_index, embedder))
    graph = CountingRetriever(GraphRetriever(store, kg))
    hybrid = CountingRetriever(HybridRRFRetriever([bm25.inner, dense.inner], k=60))
    return store, kg, {"bm25": bm25, "dense": dense, "graph": graph, "hybrid_rrf": hybrid}


def test_rule_router_decisions_on_unseen_queries() -> None:
    store, kg, _ = _build_unseen_env()
    try:
        router = RuleRouter(knowledge_graph=kg)
        assert router.route("What causes error K-9042?").strategy == "bm25"
        assert router.route("How do I keep a portable device running unplugged?").strategy == "dense"
        assert router.route("Which division owns the service developed by Nora's team?").strategy == "graph"
        assert router.route("Which division owns service K-9042?").strategy == "hybrid_rrf"
        assert router.route("certificate rotation status overview and recent updates").strategy == "hybrid_rrf"

        # Ambiguous alias triggers hybrid_rrf.
        kg.add_entity("Team Delta", entity_type="TEAM", aliases=("Delta",))
        kg.add_entity("Service Delta", entity_type="PRODUCT", aliases=("Delta",))
        amb = router.route("Delta")
        assert amb.strategy == "hybrid_rrf"
        assert "ambiguous_entity_alias" in amb.triggered_rules
    finally:
        store.close()


def test_exact_paraphrase_and_multihop_adaptive_paths() -> None:
    store, kg, retrievers = _build_unseen_env()
    try:
        engine = AdaptiveRetrievalEngine(retrievers, knowledge_graph=kg)

        # Exact identifier: routed to BM25, stops without escalation (1 op).
        rec_exact = engine.run("What causes error K-9042?")
        assert rec_exact.result.trace.initial_route == "bm25"
        assert rec_exact.result.trace.strategies_used == ("bm25",)
        assert rec_exact.result.trace.escalated is False
        assert rec_exact.result.abstained is False
        assert rec_exact.retrieval_ops == 1
        assert rec_exact.result.candidates[0].chunk.source == "codes.txt"

        # Multi-hop: routed to graph, preserves all 3 bridge docs.
        rec_mh = engine.run("Which division owns the service developed by Nora's team?")
        assert rec_mh.result.trace.initial_route == "graph"
        assert {"h1.txt", "h2.txt", "h3.txt"} <= {c.chunk.source for c in rec_mh.result.candidates}
        assert rec_mh.result.abstained is False

        # Determinism: repeating exact query yields identical citations and trace.
        rec_exact_2 = engine.run("What causes error K-9042?")
        assert rec_exact_2.result.citations == rec_exact.result.citations
        assert rec_exact_2.result.trace.strategies_used == rec_exact.result.trace.strategies_used
    finally:
        store.close()


def test_wrong_initial_route_escalates_and_avoids_duplicates() -> None:
    store, kg, retrievers = _build_unseen_env()
    try:
        # Force wrong initial route ('graph') for an exact error-code query.
        engine = AdaptiveRetrievalEngine(
            retrievers,
            router=FixedRouter("graph"),
            knowledge_graph=kg,
            config=EngineConfig(budget=EngineBudgetConfig(max_retrieval_ops=3)),
        )
        rec = engine.run("What causes error K-9042?")
        assert rec.result.trace.initial_route == "graph"
        assert rec.result.trace.escalated is True
        assert "bm25" in rec.result.trace.strategies_used
        assert rec.result.abstained is False
        assert rec.result.candidates[0].chunk.source == "codes.txt"
        # No strategy executed more than once.
        assert retrievers["graph"].calls == 1
        assert retrievers["bm25"].calls == 1
        assert len(rec.result.trace.strategies_used) == len(set(rec.result.trace.strategies_used))
    finally:
        store.close()


def test_contradictory_evidence_causes_abstention() -> None:
    # 1. Graph functional relation conflict (OWNED_BY two distinct divisions).
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        c1 = Chunk("c1", "d1", "Service Echo is owned by Finance Division.", "d1.txt")
        c2 = Chunk("c2", "d2", "Service Echo is owned by Legal Division.", "d2.txt")
        kg.add_chunks([c1, c2])
        checker = EvidenceChecker(knowledge_graph=kg)
        assessment = checker.assess(
            "Which division owns Service Echo?",
            [
                Candidate(c1, 0.9, 1, "graph", ("Service Echo ->[OWNED_BY]-> Finance Division",)),
                Candidate(c2, 0.9, 2, "graph", ("Service Echo ->[OWNED_BY]-> Legal Division",)),
            ],
        )
        assert assessment.sufficient is False
        assert assessment.contradictions
        assert "contradictory_evidence" in assessment.reasons
    finally:
        store.close()

    # 2. Opposing status claim for the same exact identifier.
    c_on = Chunk("c_on", "d_on", "Feature flag E-5501 is enabled in production.", "on.txt")
    c_off = Chunk("c_off", "d_off", "Feature flag E-5501 is disabled in production.", "off.txt")
    assessment_id = EvidenceChecker().assess(
        "What is the status of E-5501?",
        [Candidate(c_on, 8.0, 1, "bm25"), Candidate(c_off, 8.0, 2, "bm25")],
    )
    assert assessment_id.sufficient is False
    assert any("enabled/disabled" in m for m in assessment_id.contradictions)


def test_budget_exhaustion_retriever_failure_and_empty_corpus() -> None:
    store, kg, retrievers = _build_unseen_env()
    try:
        # Budget exhaustion: max_retrieval_ops=1 stops escalation after wrong route.
        limited = AdaptiveRetrievalEngine(
            retrievers,
            router=FixedRouter("graph"),
            knowledge_graph=kg,
            config=EngineConfig(budget=EngineBudgetConfig(max_retrieval_ops=1)),
        )
        rec_lim = limited.run("What causes error K-9042?")
        assert rec_lim.retrieval_ops == 1
        assert rec_lim.result.abstained is True
        assert rec_lim.result.trace.stop_reason == "max_retrieval_ops"

        # Retriever failure: error recorded, gracefully falls back to unused strategy.
        broken_bm25 = CountingRetriever(retrievers["bm25"].inner, fail_exc=RuntimeError("boom"))
        resilient = AdaptiveRetrievalEngine(
            {"bm25": broken_bm25, "dense": retrievers["dense"], "graph": retrievers["graph"]},
            knowledge_graph=kg,
        )
        rec_err = resilient.run("What causes error K-9042?")
        assert any("retriever_error:bm25" in e for e in rec_err.errors)
        assert rec_err.result.trace.escalated is True
        assert "dense" in rec_err.result.trace.strategies_used

        # Unanswerable query abstains explicitly.
        normal = AdaptiveRetrievalEngine(retrievers, knowledge_graph=kg)
        rec_unans = normal.run("What is the warranty period for Product Zephyr?")
        assert rec_unans.result.abstained is True
        assert rec_unans.abstention_reason

        # Empty corpus & empty query abstain cleanly.
        empty_engine = AdaptiveRetrievalEngine({"bm25": StaticRetriever("bm25", [])})
        assert empty_engine.run("").result.abstained is True
        assert empty_engine.run("What causes error K-9042?").result.abstained is True
    finally:
        store.close()


def test_cooperative_time_budget_and_bridge_preservation() -> None:
    # Injectable clock hits deadline after first op.
    ticks = [0.0, 0.0, 0.0, 1.0, 1.0]
    pos = {"i": 0}

    def fake_clock() -> float:
        val = ticks[min(pos["i"], len(ticks) - 1)]
        pos["i"] += 1
        return val

    c1 = Chunk("b1", "d1", "A -> B", "b1.txt")
    c2 = Chunk("b2", "d2", "B -> C", "b2.txt")
    c3 = Chunk("other", "d3", "Other text", "d3.txt")
    engine = AdaptiveRetrievalEngine(
        {
            "bm25": StaticRetriever("bm25", [Candidate(c3, 1.0, 1, "bm25")]),
            "graph": StaticRetriever(
                "graph",
                [
                    Candidate(c1, 0.9, 1, "graph", ("A ->[MANAGES]-> B",)),
                    Candidate(c2, 0.85, 2, "graph", ("A ->[MANAGES]-> B ->[OWNED_BY]-> C",)),
                ],
            ),
        },
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_time_ms=5.0, max_retrieval_ops=2)),
        clock=fake_clock,
    )
    rec = engine.run("unrelated query")
    assert rec.result.trace.stop_reason == "timed_out"
    assert rec.result.abstained is True

    # Bridge preservation retains graph bridge chunks even with top_k=1.
    bridge_engine = AdaptiveRetrievalEngine(
        {
            "bm25": StaticRetriever("bm25", [Candidate(c3, 5.0, 1, "bm25")]),
            "graph": StaticRetriever(
                "graph",
                [
                    Candidate(c1, 0.9, 1, "graph", ("A ->[MANAGES]-> B",)),
                    Candidate(c2, 0.85, 2, "graph", ("A ->[MANAGES]-> B ->[OWNED_BY]-> C",)),
                ],
            ),
        },
        router=FixedRouter("bm25"),
        config=EngineConfig(
            budget=EngineBudgetConfig(top_k=1, preserve_graph_bridges=True, max_bridge_chunks=2)
        ),
    )
    rec_bridge = bridge_engine.run("Who manages B?")
    ids = {c.chunk.chunk_id for c in rec_bridge.result.candidates}
    assert {"b1", "b2"} <= ids
    assert any("bridge_chunks:" in n for n in rec_bridge.result.trace.notes)


def test_evidence_config_validation() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        EvidenceConfig(relevance_weight=0.5, coverage_weight=0.5, completeness_weight=0.5)
    with pytest.raises(ValueError, match="sufficiency_threshold"):
        EvidenceConfig(sufficiency_threshold=1.5)


def test_adaptive_rrf_preserves_original_relevance_and_fixes_fallback() -> None:
    bad_chunk = Chunk("bad", "d_bad", "Unrelated note about deployment retries.", "bad.txt")
    good_chunk = Chunk("good", "d_good", "Error E-1047 occurs when cache checksum fails.", "errors.md")
    engine = AdaptiveRetrievalEngine(
        {
            "bm25": StaticRetriever("bm25", [Candidate(bad_chunk, 2.0, 1, "bm25")]),
            "dense": StaticRetriever("dense", [Candidate(good_chunk, 0.78, 1, "dense")]),
            "graph": StaticRetriever(
                "graph",
                [Candidate(good_chunk, 0.85, 1, "graph", ("E-1047 ->[CAUSES]-> Checksum Failure",))],
            ),
        },
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_retrieval_ops=3)),
    )
    rec = engine.run("What causes error E-1047?")
    assert rec.result.trace.escalated is True
    assert rec.result.abstained is False
    assert rec.result.trace.sufficiency_score is not None
    assert rec.result.trace.sufficiency_score >= 0.62
    by_id = {c.chunk.chunk_id: c for c in rec.result.candidates}
    assert "good" in by_id
    # Engine stops as soon as dense fallback achieves sufficiency (saves graph op).
    assert rec.result.trace.strategies_used == ("bm25", "dense")
    # Verify original raw retriever signals are preserved in fused reasons.
    fused_reasons = " ".join(by_id["good"].reasons)
    assert "dense:rank=1:raw=0.780000" in fused_reasons

    # Genuinely insufficient fused evidence must still abstain.
    weak_chunk = Chunk("weak", "d_weak", "Mentions checksum vaguely.", "weak.txt")
    weak_engine = AdaptiveRetrievalEngine(
        {
            "bm25": StaticRetriever("bm25", [Candidate(weak_chunk, 0.5, 1, "bm25")]),
            "dense": StaticRetriever("dense", [Candidate(weak_chunk, 0.18, 1, "dense")]),
            "graph": StaticRetriever("graph", [Candidate(weak_chunk, 0.20, 1, "graph")]),
        },
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_retrieval_ops=3)),
    )
    rec_weak = weak_engine.run("What causes error E-1047?")
    assert rec_weak.result.abstained is True


def test_late_sufficient_late_insufficient_and_assessment_deadline() -> None:
    good_chunk = Chunk("good", "d_good", "Error E-1047 occurs when cache checksum fails.", "errors.md")
    bad_chunk = Chunk("bad", "d_bad", "Completely unrelated note.", "bad.txt")

    # 1. Late sufficient evidence (1,000 ms op under 250 ms budget).
    now = {"t": 0.0}

    class SlowClock:
        def __call__(self) -> float:
            return now["t"]

    class SlowRetriever:
        def __init__(self, name: str, cands: list[Candidate], delay_s: float) -> None:
            self.name = name
            self._cands = cands
            self._delay_s = delay_s
            self.calls = 0

        def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
            self.calls += 1
            now["t"] += self._delay_s
            return self._cands[:top_k]

    slow_bm25 = SlowRetriever("bm25", [Candidate(good_chunk, 9.0, 1, "bm25")], delay_s=1.0)
    dense_spy = StaticRetriever("dense", [Candidate(good_chunk, 0.9, 1, "dense")])
    eng_late_ok = AdaptiveRetrievalEngine(
        {"bm25": slow_bm25, "dense": dense_spy},
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_time_ms=250.0, max_retrieval_ops=2)),
        clock=SlowClock(),
    )
    rec_ok = eng_late_ok.run("What causes error E-1047?")
    assert rec_ok.result.abstained is False
    assert rec_ok.budget_exceeded is True
    assert rec_ok.result.trace.stop_reason == "sufficient_evidence_after_deadline"
    assert any("budget_overrun:" in n for n in rec_ok.result.trace.notes)
    assert dense_spy.calls == 0

    # 2. Late insufficient evidence: does not escalate, abstains with timed_out.
    now["t"] = 0.0
    slow_bad = SlowRetriever("bm25", [Candidate(bad_chunk, 1.0, 1, "bm25")], delay_s=1.0)
    eng_late_bad = AdaptiveRetrievalEngine(
        {"bm25": slow_bad, "dense": dense_spy},
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_time_ms=250.0, max_retrieval_ops=2)),
        clock=SlowClock(),
    )
    rec_bad = eng_late_bad.run("What causes error E-1047?")
    assert rec_bad.result.abstained is True
    assert rec_bad.budget_exceeded is True
    assert rec_bad.result.trace.stop_reason == "timed_out"
    assert dense_spy.calls == 0

    # 3. Deadline exhaustion detected during assessment phase.
    assess_ticks = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
    tick_idx = {"i": 0}

    def assess_clock() -> float:
        val = assess_ticks[min(tick_idx["i"], len(assess_ticks) - 1)]
        tick_idx["i"] += 1
        return val

    eng_assess = AdaptiveRetrievalEngine(
        {
            "bm25": StaticRetriever("bm25", [Candidate(bad_chunk, 1.0, 1, "bm25")]),
            "dense": dense_spy,
        },
        router=FixedRouter("bm25"),
        config=EngineConfig(budget=EngineBudgetConfig(max_time_ms=250.0, max_retrieval_ops=2)),
        clock=assess_clock,
    )
    rec_assess = eng_assess.run("What causes error E-1047?")
    assert rec_assess.budget_exceeded is True
    assert rec_assess.result.abstained is True
    assert dense_spy.calls == 0


def test_edges_for_chunks_avoids_full_graph_scan() -> None:
    kg = KnowledgeGraph()
    c1 = Chunk("c1", "d1", "Service Echo is owned by Finance Division.", "d1.txt")
    c2 = Chunk("c2", "d2", "Service Echo is owned by Legal Division.", "d2.txt")
    c_other = Chunk("c3", "d3", "Team Zeta built Product Omega.", "d3.txt")
    kg.add_chunks([c1, c2, c_other])

    subset_edges = kg.edges_for_chunks({"c1", "c2"})
    assert len(subset_edges) == 2
    assert all(e.relation == "OWNED_BY" for e in subset_edges)

    checker = EvidenceChecker(knowledge_graph=kg)
    assessment = checker.assess(
        "Which division owns Service Echo?",
        [Candidate(c1, 0.9, 1, "graph"), Candidate(c2, 0.9, 2, "graph")],
    )
    assert assessment.contradictions
    assert assessment.sufficient is False


def test_multihop_completeness_partial_disconnected_and_complete_chains() -> None:
    kg = KnowledgeGraph()
    f1 = Chunk("f1", "d1", "Nora manages Team Pulse.", "d1.txt")
    f2 = Chunk("f2", "d2", "Team Pulse developed Service Beacon.", "d2.txt")
    f3 = Chunk("f3", "d3", "Service Beacon is owned by Audit Division.", "d3.txt")
    # Disconnected distractor chunks covering DEVELOPED and OWNED_BY for unrelated entities.
    d_dev = Chunk("dd", "d4", "Team Orbit developed Service Comet.", "d4.txt")
    d_own = Chunk("do", "d5", "Service Comet is owned by Legal Division.", "d5.txt")
    kg.add_chunks([f1, f2, f3, d_dev, d_own])

    query = "Which division owns the service developed by Nora's team?"
    checker = EvidenceChecker(knowledge_graph=kg)

    # Missing intermediate + terminal facts (only fact 1).
    a_only1 = checker.assess(
        query,
        [Candidate(f1, 0.90, 1, "graph", ("Nora ->[MANAGES]-> Team Pulse",))],
    )
    assert a_only1.sufficient is False
    assert any("incomplete_multihop_chain" in r for r in a_only1.reasons)

    # Missing terminal fact (facts 1 + 2 only).
    a_12 = checker.assess(
        query,
        [
            Candidate(f1, 0.90, 1, "graph", ("Nora ->[MANAGES]-> Team Pulse",)),
            Candidate(f2, 0.88, 2, "graph", ("Nora ->[MANAGES]-> Team Pulse ->[DEVELOPED]-> Service Beacon",)),
        ],
    )
    assert a_12.sufficient is False
    assert "OWNED_BY" in a_12.details["missing_relations"]

    # Missing first fact (facts 2 + 3 only).
    a_23 = checker.assess(
        query,
        [
            Candidate(f2, 0.90, 1, "graph", ("Team Pulse ->[DEVELOPED]-> Service Beacon",)),
            Candidate(f3, 0.88, 2, "graph", ("Service Beacon ->[OWNED_BY]-> Audit Division",)),
        ],
    )
    assert a_23.sufficient is False
    assert "MANAGES" in a_23.details["missing_relations"]

    # Disconnected distractors covering all 3 relation labels must NOT pass.
    a_disc = checker.assess(
        query,
        [
            Candidate(f1, 0.90, 1, "graph", ("Nora ->[MANAGES]-> Team Pulse",)),
            Candidate(d_dev, 0.88, 2, "graph", ("Team Orbit ->[DEVELOPED]-> Service Comet",)),
            Candidate(d_own, 0.85, 3, "graph", ("Service Comet ->[OWNED_BY]-> Legal Division",)),
        ],
    )
    assert a_disc.sufficient is False
    assert a_disc.details["disconnected_chain"] is True

    # Complete connected chain passes.
    a_full = checker.assess(
        query,
        [
            Candidate(f1, 0.90, 1, "graph", ("Nora ->[MANAGES]-> Team Pulse",)),
            Candidate(f2, 0.88, 2, "graph", ("Nora ->[MANAGES]-> Team Pulse ->[DEVELOPED]-> Service Beacon",)),
            Candidate(f3, 0.85, 3, "graph", ("Nora ->[MANAGES]-> Team Pulse ->[DEVELOPED]-> Service Beacon ->[OWNED_BY]-> Audit Division",)),
        ],
    )
    assert a_full.sufficient is True

    # Valid supporting text evidence from lexical/dense retrieval also passes.
    a_text = checker.assess(
        query,
        [Candidate(f1, 8.0, 1, "bm25"), Candidate(f2, 8.0, 2, "bm25"), Candidate(f3, 8.0, 3, "bm25")],
    )
    assert a_text.sufficient is True

    # Fallback recovery: graph returns partial chain -> engine escalates to bm25/dense to complete.
    engine = AdaptiveRetrievalEngine(
        {
            "graph": StaticRetriever(
                "graph",
                [Candidate(f1, 0.90, 1, "graph", ("Nora ->[MANAGES]-> Team Pulse",))],
            ),
            "bm25": StaticRetriever(
                "bm25",
                [
                    Candidate(f2, 7.0, 1, "bm25"),
                    Candidate(f3, 7.0, 2, "bm25"),
                ],
            ),
        },
        router=FixedRouter("graph"),
        knowledge_graph=kg,
        config=EngineConfig(budget=EngineBudgetConfig(max_retrieval_ops=2)),
    )
    rec = engine.run(query)
    assert rec.result.trace.escalated is True
    assert rec.result.abstained is False
    assert {"f1", "f2", "f3"} <= {c.chunk.chunk_id for c in rec.result.candidates}


def test_rrf_fusion_preserves_graph_reasoning_paths() -> None:
    from graphrag.retrieval import reciprocal_rank_fusion

    c1 = Chunk("c1", "d1", "Nora manages Team Pulse.", "d1.txt")
    path_str = "Nora ->[MANAGES]-> Team Pulse"
    fused = reciprocal_rank_fusion(
        [
            [Candidate(c1, 0.80, 1, "graph", (path_str,))],
            [Candidate(c1, 5.0, 1, "bm25")],
        ],
        k=60,
        top_k=1,
        retriever_name="adaptive_rrf",
    )
    assert len(fused) == 1
    reasons = fused[0].reasons
    assert "graph:rank=1:raw=0.800000" in reasons
    assert "bm25:rank=1:raw=5.000000" in reasons
    assert path_str in reasons
    # EvidenceChecker still detects has_graph_path=True after fusion.
    assessment = EvidenceChecker().assess("Who manages Team Pulse?", fused)
    assert assessment.details["has_graph_path"] is True
