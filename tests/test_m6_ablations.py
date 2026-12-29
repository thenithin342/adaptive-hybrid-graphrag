"""Offline unit tests for M6 graph extractor modes, bootstrap CIs, and A0-A8 ablations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from benchmarks.datasets import load_technical_supplemental
from benchmarks.m6_ablations import ABLATION_IDS, paired_bootstrap_ci, run_ablations
from graphrag.graph import KnowledgeGraph
from graphrag.indexes import l2_normalize
from graphrag.models import Chunk


class _MockEmbedder:
    model_name = "mock-m6-6d"
    model_revision = "rev-m6"
    dimension = 6
    max_seq_length = 256

    _CONCEPTS = (
        ("e-4088", "tls", "certificate", "v3.12"),
        ("api/v2/health", "endpoint", "readiness", "queue"),
        ("laptop", "portable", "loud", "slow", "overheats", "airflow", "throttling", "fan"),
        ("kiran", "vector", "nimbus", "platform"),
        ("scheduler", "maintenance", "window"),
        ("hyperion", "sla", "uptime"),
    )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            low = text.lower()
            for col, terms in enumerate(self._CONCEPTS):
                if any(t in low for t in terms):
                    out[row, col] = 1.0
        return l2_normalize(out)


def test_strict_vs_extended_graph_extraction_distinguishes_edge_kinds() -> None:
    chunks = [
        Chunk("c1", "d1", "Intact p53 regulates self-renewal and inhibits apoptosis.", "1001", "DDR"),
        Chunk("c2", "d2", "Hans Orifice is a drummer of Gwar. Born Jim Thomson in Alexandria.", "Hans Orifice", "Hans Orifice"),
    ]

    kg_strict = KnowledgeGraph(extraction_mode="strict_rules", include_associative_mentions=False)
    kg_strict.add_chunks(chunks)
    assert kg_strict.edge_kind_counts()["associative"] == 0

    kg_ext = KnowledgeGraph(extraction_mode="extended_rules", include_associative_mentions=False)
    kg_ext.add_chunks(chunks)
    kinds_ext = kg_ext.edge_kind_counts()
    assert kinds_ext["explicit"] > kg_strict.edge_count
    assert kinds_ext["associative"] == 0
    rels = {e.relation for e in kg_ext.all_edges()}
    assert "INHIBITS" in rels or "REGULATES" in rels

    kg_assoc = KnowledgeGraph(extraction_mode="extended_rules", include_associative_mentions=True)
    kg_assoc.add_chunks(chunks)
    kinds_assoc = kg_assoc.edge_kind_counts()
    assert kinds_assoc["explicit"] == kinds_ext["explicit"]
    assert kinds_assoc["associative"] > 0


def test_paired_bootstrap_ci_behavior() -> None:
    same = paired_bootstrap_ci([0.5, 1.0, 0.0], [0.5, 1.0, 0.0], n_resamples=200, seed=1)
    assert same["mean_diff"] == 0.0
    assert same["ci_low"] == 0.0 and same["ci_high"] == 0.0

    better = paired_bootstrap_ci([0.0, 0.0, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0], n_resamples=200, seed=1)
    assert better["mean_diff"] == 0.75
    assert better["ci_low"] > 0.0


def test_run_ablations_a0_to_a8_smoke(tmp_path: Path) -> None:
    bundle = load_technical_supplemental(
        Path("tests/fixtures/tech_bench_corpus"),
        Path("tests/fixtures/tech_bench_queries.json"),
    )
    res = run_ablations(
        bundle,
        split="test",
        index_dir=tmp_path / "idx",
        out_dir=tmp_path / "out",
        embedder=_MockEmbedder(),
        top_k=3,
        graph_mode="extended_rules",
        include_mentions=True,
    )
    assert set(res["ablations"].keys()) == set(ABLATION_IDS)
    assert set(res["graph_extraction_comparison"].keys()) == {
        "strict_rules",
        "extended_explicit",
        "extended_with_mentions",
    }
    assert (tmp_path / "out" / "ablation_results.jsonl").is_file()
    assert (tmp_path / "out" / "ablation_summary.json").is_file()
    manifest_path = tmp_path / "out" / "ablation_manifest.json"
    assert manifest_path.is_file()
    import json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in (
        "commit_sha",
        "dirty_worktree",
        "corpus_fingerprint",
        "index_config_fingerprint",
        "query_ids",
        "ablation_descriptions",
        "bootstrap_settings",
    ):
        assert key in manifest


def test_a2_no_escalation_executes_both_hybrid_components_and_mentions_not_factual() -> None:
    from graphrag.config import EngineBudgetConfig, EngineConfig
    from graphrag.engine import AdaptiveRetrievalEngine
    from graphrag.evidence import EvidenceChecker
    from graphrag.models import Candidate
    from graphrag.routing import RoutingDecision

    class _HybridRouter:
        def route(self, query: str) -> RoutingDecision:
            return RoutingDecision(strategy="hybrid_rrf", triggered_rules=("test_hybrid",))

    class _SpyRetriever:
        def __init__(self, name: str, cands: list[Candidate]) -> None:
            self.name = name
            self._cands = cands
            self.calls = 0

        def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
            self.calls += 1
            return self._cands[:top_k]

    weak = Chunk("w1", "d1", "Unrelated note.", "w.txt")
    bm25 = _SpyRetriever("bm25", [Candidate(weak, 0.5, 1, "bm25")])
    dense = _SpyRetriever("dense", [Candidate(weak, 0.15, 1, "dense")])
    graph = _SpyRetriever("graph", [Candidate(weak, 0.9, 1, "graph")])

    engine = AdaptiveRetrievalEngine(
        {"bm25": bm25, "dense": dense, "graph": graph},
        router=_HybridRouter(),
        config=EngineConfig(
            budget=EngineBudgetConfig(max_retrieval_ops=3, allow_escalation=False)
        ),
    )
    rec = engine.run("Which division owns service E-9999?")
    # Both hybrid base strategies MUST execute even with fallback disabled.
    assert bm25.calls == 1
    assert dense.calls == 1
    assert graph.calls == 0
    assert rec.retrieval_ops == 2
    assert rec.result.trace.escalated is False
    assert rec.result.abstained is True
    assert rec.result.trace.stop_reason == "fallback_disabled"

    # Weak associative MENTIONS edges must NOT satisfy factual multi-hop chain completeness.
    kg = KnowledgeGraph(extraction_mode="extended_rules", include_associative_mentions=True)
    e_nora = kg.add_entity("Nora")
    e_team = kg.add_entity("Team Pulse")
    e_div = kg.add_entity("Audit Division")
    c1 = Chunk("c1", "d1", "Nora and Team Pulse met.", "d1.txt")
    c2 = Chunk("c2", "d2", "Team Pulse and Audit Division met.", "d2.txt")
    kg.add_edge(e_nora, "MENTIONS", e_team, ["c1"], edge_kind="associative", confidence=0.35)
    kg.add_edge(e_team, "MENTIONS", e_div, ["c2"], edge_kind="associative", confidence=0.35)
    assessment = EvidenceChecker(knowledge_graph=kg).assess(
        "Which division owns the service developed by Nora's team?",
        [
            Candidate(c1, 0.9, 1, "graph", ("Nora ->[MENTIONS]-> Team Pulse",)),
            Candidate(c2, 0.9, 2, "graph", ("Team Pulse ->[MENTIONS]-> Audit Division",)),
        ],
    )
    assert assessment.sufficient is False
