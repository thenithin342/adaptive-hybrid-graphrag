"""Stage A deterministic tests for M5 benchmark metrics, adapters, and B1-B6 runner."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from benchmarks.datasets import (
    load_beir_collection,
    load_hotpotqa_distractor,
    load_technical_supplemental,
)
from benchmarks.metrics import (
    all_evidence_recall,
    latency_summary,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    supporting_document_f1,
)
from benchmarks.run_eval import STRATEGIES, build_or_load_shared_indexes, run_benchmark
from graphrag.indexes import l2_normalize


class BenchmarkMockEmbedder:
    model_name = "mock-m5-6d"
    model_revision = "rev-m5"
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


def test_metrics_exact_values() -> None:
    assert recall_at_k(["d1", "d2", "d3"], ["d2", "d4"], k=2) == 0.5
    assert recall_at_k(["d1", "d1", "d2"], ["d2"], k=2) == 1.0  # deduped unique docs
    assert recall_at_k(["d1"], [], k=2) is None

    assert mrr_at_k(["d1", "d2", "d3"], ["d2"], k=3) == 0.5
    assert mrr_at_k(["d1", "d2"], ["d9"], k=2) == 0.0

    # Graded nDCG@2: ideal order [2, 1], retrieved order [1, 2].
    dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert math.isclose(ndcg_at_k(["a", "b"], {"a": 1, "b": 2}, k=2), dcg / idcg, rel_tol=1e-9)
    assert ndcg_at_k(["a"], {}, k=2) is None

    assert all_evidence_recall(["d1", "d2"], ["d1", "d2"], k=2) == 1.0
    assert all_evidence_recall(["d1", "d3"], ["d1", "d2"], k=2) == 0.0

    p, r, f1 = supporting_document_f1(["d1", "d2", "d3"], ["d1", "d4"], k=3)
    assert math.isclose(p, 1 / 3, rel_tol=1e-9)
    assert math.isclose(r, 0.5, rel_tol=1e-9)
    assert math.isclose(f1, 2 * p * r / (p + r), rel_tol=1e-9)

    assert math.isclose(percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0, rel_tol=1e-9)
    lat = latency_summary([1.0, 2.0, 3.0, 100.0])
    assert lat["p95_ms"] >= lat["median_ms"]


def test_beir_adapter_leakage_free_and_deterministic(tmp_path: Path) -> None:
    beir_dir = tmp_path / "beir"
    (beir_dir / "qrels").mkdir(parents=True)
    (beir_dir / "corpus.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "doc1", "title": "Title 1", "text": "Alpha beta fact."}),
                json.dumps({"_id": "doc2", "title": "Title 2", "text": "Gamma delta note."}),
                json.dumps({"_id": "doc3", "title": "Title 3", "text": "Unrelated distractor."}),
            ]
        ),
        encoding="utf-8",
    )
    (beir_dir / "queries.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "q1", "text": "What is alpha beta?"}),
                json.dumps({"_id": "q2", "text": "What is gamma delta?"}),
                json.dumps({"_id": "q3", "text": "Another gamma query?"}),
            ]
        ),
        encoding="utf-8",
    )
    (beir_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\tdoc1\t1\nq2\tdoc2\t2\nq3\tdoc2\t1\n",
        encoding="utf-8",
    )

    b1 = load_beir_collection(beir_dir, seed=7, val_fraction=0.33)
    b2 = load_beir_collection(beir_dir, seed=7, val_fraction=0.33)
    assert [q.query_id for q in b1.val_queries] == [q.query_id for q in b2.val_queries]
    assert [q.query_id for q in b1.test_queries] == [q.query_id for q in b2.test_queries]
    assert not ({q.query_id for q in b1.val_queries} & {q.query_id for q in b1.test_queries})
    # Zero qrels/labels leak into ParsedDocument metadata or text.
    for doc in b1.docs:
        assert "qrels" not in doc.metadata
        assert "score" not in doc.metadata


def test_hotpotqa_adapter_strips_gold_answers_and_marks_closed_context(tmp_path: Path) -> None:
    hp_path = tmp_path / "hotpot.json"
    hp_path.write_text(
        json.dumps(
            [
                {
                    "_id": "h1",
                    "question": "Which division owns the engine built by Team Alpha?",
                    "answer": "SECRET_GOLD_ANSWER_DO_NOT_INDEX",
                    "type": "bridge",
                    "supporting_facts": [["Team Alpha", 0], ["Engine Orion", 0]],
                    "context": [
                        ["Team Alpha", ["Team Alpha built Engine Orion."]],
                        ["Engine Orion", ["Engine Orion is owned by Core Division."]],
                        ["Distractor", ["Unrelated filler sentence."]],
                    ],
                },
                {
                    "_id": "h2",
                    "question": "Where is Auth Service located?",
                    "answer": "SECRET_GOLD_ANSWER_2",
                    "type": "bridge",
                    "supporting_facts": [["Auth Service", 0]],
                    "context": [["Auth Service", ["Auth Service is located in Berlin."]]],
                },
            ]
        ),
        encoding="utf-8",
    )
    bundle = load_hotpotqa_distractor(hp_path, seed=11, val_fraction=0.5)
    assert bundle.setting == "pooled_sampled_distractor_corpus"
    for doc in bundle.docs:
        assert "SECRET_GOLD_ANSWER" not in doc.text
        assert "supporting_facts" not in doc.metadata
    all_q = bundle.val_queries + bundle.test_queries
    q_h1 = next(q for q in all_q if q.query_id.endswith(":h1"))
    assert len(q_h1.gold_doc_ids) == 2


def test_smoke_b1_to_b6_runner_and_index_resume(tmp_path: Path) -> None:
    bundle = load_technical_supplemental(
        Path("tests/fixtures/tech_bench_corpus"),
        Path("tests/fixtures/tech_bench_queries.json"),
    )
    embedder = BenchmarkMockEmbedder()
    idx_dir = tmp_path / "index"
    out_dir = tmp_path / "out"

    summary = run_benchmark(
        bundle,
        split="test",
        out_dir=out_dir,
        index_dir=idx_dir,
        embedder=embedder,
        top_k=3,
        batch_size=2,
    )
    assert summary["overall_query_count"] == 6
    assert set(summary["by_strategy"].keys()) == set(STRATEGIES)
    assert (out_dir / "results.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "report.md").is_file()

    # Reusing persisted index must skip re-embedding all documents.
    store, vec_idx, kg, stats2 = build_or_load_shared_indexes(
        bundle.docs, idx_dir, embedder, batch_size=2
    )
    try:
        assert stats2["reused_vectors"] is True
        assert stats2["docs_indexed_now"] == 0
        assert len(vec_idx) == store.chunk_count()
        assert kg.edge_count > 0
    finally:
        store.close()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in (
        "commit_sha",
        "dirty_worktree",
        "command",
        "corpus_fingerprint",
        "index_config_fingerprint",
        "query_ids",
        "engine_config",
    ):
        assert key in manifest


def test_shared_index_prunes_smaller_corpus_rebuilds_on_config_and_batches_chunks(tmp_path: Path) -> None:
    from graphrag.ingestion import ParsedDocument, compute_doc_id, compute_text_hash

    class BatchSpyEmbedder(BenchmarkMockEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def embed(self, texts: Sequence[str]) -> np.ndarray:
            self.batch_sizes.append(len(texts))
            return super().embed(texts)

    def _doc(name: str, text: str) -> ParsedDocument:
        return ParsedDocument(
            doc_id=compute_doc_id(name),
            source=name,
            title=name,
            text=text,
            content_hash=compute_text_hash(text),
            sections=(("", text),),
        )

    doc_a = _doc("a.txt", "Kiran leads Team Vector. " * 25)
    doc_b = _doc("b.txt", "Elena leads Team Alpha.")
    idx_dir = tmp_path / "cache_idx"
    embedder = BatchSpyEmbedder()

    # Build with [A, B] using chunk batch_size=2; verify embed() never exceeds 2 chunks.
    store1, vec1, kg1, stats1 = build_or_load_shared_indexes(
        [doc_a, doc_b], idx_dir, embedder, batch_size=2, max_tokens=40, overlap_tokens=8
    )
    try:
        assert stats1["max_embed_batch_seen"] <= 2
        assert all(sz <= 2 for sz in embedder.batch_sizes)
        assert store1.document_count() == 2
        assert len(vec1) == store1.chunk_count()
        assert kg1.edge_count >= 2
    finally:
        store1.close()

    # Reuse same index_dir requesting ONLY [A] -> B must be pruned everywhere.
    store2, vec2, kg2, stats2 = build_or_load_shared_indexes(
        [doc_a], idx_dir, embedder, batch_size=2, max_tokens=40, overlap_tokens=8
    )
    try:
        assert stats2["pruned_docs"] == 1
        assert store2.document_count() == 1
        assert doc_b.doc_id not in store2.all_doc_ids()
        assert vec2.has_chunks(store2.get_doc_chunk_ids(doc_a.doc_id))
        assert len(vec2) == store2.chunk_count()
        assert all("Elena" not in kg2.get_entity(e.source_entity_id).name for e in kg2.all_edges())
    finally:
        store2.close()

    # Changed chunking config (max_tokens=180) must trigger clean rebuild.
    store3, vec3, _, stats3 = build_or_load_shared_indexes(
        [doc_a], idx_dir, embedder, batch_size=2, max_tokens=180, overlap_tokens=16
    )
    try:
        assert stats3["config_rebuilt"] is True
        assert stats3["docs_indexed_now"] == 1
        assert len(vec3) == store3.chunk_count()
    finally:
        store3.close()

    # Changed document content must re-index updated doc.
    doc_a_mod = _doc("a.txt", "Kiran leads Team Pulse.")
    store4, vec4, kg4, stats4 = build_or_load_shared_indexes(
        [doc_a_mod], idx_dir, embedder, batch_size=2, max_tokens=180, overlap_tokens=16
    )
    try:
        assert stats4["docs_indexed_now"] == 1
        assert len(vec4) == store4.chunk_count()
        assert any("Pulse" in kg4.get_entity(e.target_entity_id).name for e in kg4.all_edges())
    finally:
        store4.close()
