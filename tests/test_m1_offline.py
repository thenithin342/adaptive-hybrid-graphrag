"""Offline unit and regression tests for hardened M1 ingestion, indexes, and RRF."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from graphrag.indexes import (
    DEFAULT_EMBEDDING_REVISION,
    NumPyVectorIndex,
    SentenceTransformerEmbedder,
    SQLiteChunkStore,
    build_fts5_query,
    index_documents,
    l2_normalize,
    reconcile_vector_index,
)
from graphrag.ingestion import (
    ParsedDocument,
    chunk_document,
    compute_doc_id,
    compute_text_hash,
    estimate_tokens,
    load_corpus_documents,
    parse_file,
)
from graphrag.models import Candidate, Chunk
from graphrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
    reciprocal_rank_fusion,
)

CORPUS_DIR = Path(__file__).parent / "fixtures" / "corpus"


class DeterministicMockEmbedder:
    """Offline bag-of-concepts embedder for repeatable semantic tests."""

    def __init__(
        self,
        *,
        model_name: str = "mock-semantic-8d",
        model_revision: str = "mock-rev-1",
        dimension: int = 8,
        max_seq_length: int = 256,
        fail_on_call: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_revision = model_revision
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.fail_on_call = fail_on_call
        self.calls = 0

    _CONCEPTS = (
        ("battery", "charge", "recharge", "power", "notebook", "laptop", "unplugging", "cells"),
        ("error", "e-1047", "checksum", "cache", "manifest", "firmware"),
        ("e-2091", "audit", "logs", "timeout", "spooling"),
        ("e-3302", "gateway", "worker", "queue", "shutdown"),
        ("rahul", "alpha", "orion", "robotics"),
        ("priya", "beta", "nova", "logistics"),
        ("finance", "transferring"),
        ("zephyr", "warranty"),
    )

    def count_tokens(self, text: str) -> int:
        # Simple deterministic tokenizer simulating special tokens ([CLS], [SEP]).
        return len(text) // 4 + (1 if text else 0) + 2

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated embedding backend failure")
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            low = text.lower()
            for col, terms in enumerate(self._CONCEPTS[: self.dimension]):
                if any(term in low for term in terms):
                    out[row, col] = 1.0
        return l2_normalize(out)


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


def test_exact_error_code_boundaries_and_distractor_recall() -> None:
    with SQLiteChunkStore(":memory:") as store:
        c_exact = Chunk("c_exact", "d_exact", "Cause of error E-1047 is checksum.", "exact.txt")
        c_suffix = Chunk("c_suffix", "d_suffix", "Cause of error E-1047-B is timeout.", "suffix.txt")
        c_under = Chunk("c_under", "d_under", "Cause of error E-1047_B is memory.", "under.txt")
        c_prefix = Chunk("c_prefix", "d_prefix", "Cause of error X-E-1047 is auth.", "prefix.txt")
        c_space = Chunk("c_space", "d_space", "Reference code E 1047 in notes.", "space.txt")
        store.upsert_document("d_exact", "exact.txt", "h1", [c_exact])
        store.upsert_document("d_suffix", "suffix.txt", "h2", [c_suffix])
        store.upsert_document("d_under", "under.txt", "h3", [c_under])
        store.upsert_document("d_prefix", "prefix.txt", "h4", [c_prefix])
        store.upsert_document("d_space", "space.txt", "h5", [c_space])

        hits = store.search_bm25("E-1047", top_k=5)
        by_id = {h.chunk.chunk_id: h for h in hits}
        assert hits[0].chunk.chunk_id == "c_exact"
        assert "exact_id:E-1047" in by_id["c_exact"].reasons
        for non_exact_id in ("c_suffix", "c_under", "c_prefix", "c_space"):
            if non_exact_id in by_id:
                assert "exact_id:E-1047" not in by_id[non_exact_id].reasons

    # Regression: 40 distractors with "error" and "1047" must not crowd out E-1047.
    with SQLiteChunkStore(":memory:") as store:
        for i in range(40):
            cid = f"dist_{i:02d}"
            text = f"error error error 1047 1047 distractor report number {i}"
            store.upsert_document(cid, f"{cid}.txt", f"h{i}", [Chunk(cid, cid, text, f"{cid}.txt")])
        target = Chunk("target", "target", "checksum failure triggers E-1047", "target.txt")
        store.upsert_document("target", "target.txt", "ht", [target])

        hits = store.search_bm25("What causes error E-1047?", top_k=3)
        assert hits[0].chunk.chunk_id == "target"
        assert "exact_id:E-1047" in hits[0].reasons


def test_embedding_failure_is_atomic_and_retry_succeeds() -> None:
    embedder = DeterministicMockEmbedder()
    vec_index = NumPyVectorIndex(
        embedder.dimension,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
    )
    doc_v1 = _make_doc("a.txt", "Initial error E-1047 details.")
    doc_v2 = _make_doc("a.txt", "Updated error E-2091 details.")

    with SQLiteChunkStore(":memory:") as store:
        index_documents([doc_v1], store, vec_index, embedder)
        old_hash = store.get_document_hash(doc_v1.doc_id)
        old_chunk_ids = store.get_doc_chunk_ids(doc_v1.doc_id)
        assert len(vec_index) == len(old_chunk_ids)

        # Fail embedding on the next update call.
        embedder.fail_on_call = embedder.calls + 1
        with pytest.raises(RuntimeError, match="Simulated embedding backend failure"):
            index_documents([doc_v2], store, vec_index, embedder)

        # Both SQLite and vector index must still reflect v1 consistently.
        assert store.get_document_hash(doc_v1.doc_id) == old_hash
        assert store.get_doc_chunk_ids(doc_v1.doc_id) == old_chunk_ids
        assert vec_index.has_chunks(old_chunk_ids)
        assert store.search_bm25("E-1047", top_k=1)

        # Retry succeeds and MUST NOT skip doc_v2.
        embedder.fail_on_call = None
        stats = index_documents([doc_v2], store, vec_index, embedder)
        assert stats["updated"] == 1
        assert store.search_bm25("E-1047", top_k=5) == []
        assert store.search_bm25("E-2091", top_k=1)
        assert vec_index.has_chunks(store.get_doc_chunk_ids(doc_v2.doc_id))


def test_index_invalidation_recovery_and_orphan_cleanup() -> None:
    embedder_v1 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r1")
    vec_index = NumPyVectorIndex(
        embedder_v1.dimension,
        model_name=embedder_v1.model_name,
        model_revision=embedder_v1.model_revision,
    )
    doc = _make_doc("doc.txt", "Battery charge maintenance and error E-1047.")

    with SQLiteChunkStore(":memory:") as store:
        index_documents([doc], store, vec_index, embedder_v1, max_tokens=100, overlap_tokens=16)
        chunk_ids = store.get_doc_chunk_ids(doc.doc_id)
        assert vec_index.has_chunks(chunk_ids)

        # Simulate lost vector index (e.g., deleted vector files after restart).
        vec_index.clear()
        assert len(vec_index) == 0
        repaired = index_documents([doc], store, vec_index, embedder_v1, max_tokens=100, overlap_tokens=16)
        assert repaired["repaired"] == len(chunk_ids)
        assert vec_index.has_chunks(chunk_ids)

        # Add a stale orphan vector and verify reconcile removes it.
        vec_index.upsert([Chunk("orphan:0", "orphan", "stale", "stale.txt")], np.ones((1, 8), dtype=np.float32))
        rec = reconcile_vector_index(store, vec_index, embedder_v1)
        assert rec["removed_stale"] == 1
        assert "orphan:0" not in vec_index.chunk_ids

        # Changed chunking config must trigger rebuild even when doc hash matches.
        rebuilt_cfg = index_documents([doc], store, vec_index, embedder_v1, max_tokens=20, overlap_tokens=4)
        assert rebuilt_cfg["rebuilt"] == 1
        assert rebuilt_cfg["updated"] == 1

        # Changed model revision must trigger rebuild even when doc hash matches.
        embedder_v2 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r2")
        rebuilt_rev = index_documents([doc], store, vec_index, embedder_v2, max_tokens=20, overlap_tokens=4)
        assert rebuilt_rev["rebuilt"] == 1
        assert vec_index.model_revision == "r2"


def test_strict_token_budget_oversized_atoms_and_unicode() -> None:
    long_identifier = "ID-" + ("ABCD1234-" * 20)
    unicode_dense = "電池🔋メンテナンス" * 15
    doc = _make_doc("dense.txt", f"{long_identifier} {unicode_dense} normal text")

    counter = DeterministicMockEmbedder().count_tokens
    chunks = chunk_document(doc, max_tokens=20, overlap_tokens=4, token_counter=counter)
    assert len(chunks) > 1
    assert all(counter(c.text) <= 20 for c in chunks)
    # No content silently dropped: every chunk reports exact token_count within budget.
    assert all(c.metadata["token_count"] <= 20 for c in chunks)

    # Embedder refuses silent truncation by default.
    lazy = SentenceTransformerEmbedder()
    assert lazy.allow_truncation is False
    assert lazy.model_revision == DEFAULT_EMBEDDING_REVISION


def test_content_aware_chunk_ids_and_versioning() -> None:
    doc_v1 = _make_doc("policy.txt", "Rahul manages Team Alpha.")
    doc_v2 = _make_doc("policy.txt", "Rahul manages Team Omega.")
    assert doc_v1.doc_id == doc_v2.doc_id

    chunks_v1 = chunk_document(doc_v1)
    chunks_v2 = chunk_document(doc_v2)
    assert chunks_v1[0].chunk_id != chunks_v2[0].chunk_id

    with SQLiteChunkStore(":memory:") as store:
        changed1, removed1 = store.upsert_document(doc_v1.doc_id, doc_v1.source, doc_v1.content_hash, chunks_v1)
        assert changed1 is True and removed1 == []
        assert store.get_document_version(doc_v1.doc_id) == 1

        changed2, removed2 = store.upsert_document(doc_v2.doc_id, doc_v2.source, doc_v2.content_hash, chunks_v2)
        assert changed2 is True
        assert removed2 == [chunks_v1[0].chunk_id]
        assert store.get_document_version(doc_v1.doc_id) == 2


def test_secure_vector_persistence_and_corruption_rejection(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec"
    index = NumPyVectorIndex(dimension=4, model_name="m", model_revision="rev1", max_seq_length=256)
    c1 = Chunk("c1", "d1", "one", "a.txt")
    index.upsert([c1], np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    index.save(vec_dir)

    # Verify vectors.npz contains numeric embeddings only (no object arrays).
    with np.load(vec_dir / "vectors.npz", allow_pickle=False) as data:
        assert data.files == ["embeddings"]
        assert data["embeddings"].dtype == np.float32

    reloaded = NumPyVectorIndex.load(
        vec_dir,
        expected_model_name="m",
        expected_model_revision="rev1",
        expected_dimension=4,
    )
    assert len(reloaded) == 1

    # Model mismatch rejected.
    with pytest.raises(ValueError, match="Model mismatch"):
        NumPyVectorIndex.load(vec_dir, expected_model_name="other")

    # Duplicate chunk_id rejected in metadata.
    meta_path = vec_dir / "vectors_meta.json"
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["count"] = 2
    bad_meta["chunk_ids"] = ["c1", "c1"]
    bad_meta["doc_ids"] = ["d1", "d1"]
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate chunk_ids"):
        NumPyVectorIndex.load(vec_dir)

    # Restore valid metadata, corrupt embeddings bytes, verify checksum failure.
    index.save(vec_dir)
    with open(vec_dir / "vectors.npz", "wb") as fh:
        np.savez(fh, embeddings=np.array([[9.0, 9.0, 9.0, 9.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="checksum mismatch"):
        NumPyVectorIndex.load(vec_dir)

    # Non-finite vectors rejected everywhere.
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize(np.array([[1.0, float("nan"), 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        index.upsert([Chunk("c2", "d2", "bad", "b.txt")], np.array([[float("inf"), 0.0, 0.0, 0.0]], dtype=np.float32))

    # Duplicate chunk_ids rejected in upsert and SQLite.
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        index.upsert([c1, c1], np.ones((2, 4), dtype=np.float32))
    with SQLiteChunkStore(":memory:") as store:
        with pytest.raises(ValueError, match="Duplicate chunk_id"):
            store.upsert_document("d1", "a.txt", "h1", [c1, c1])


def test_rrf_formula_semantic_html_and_invalid_queries() -> None:
    c1 = Chunk("D1", "d1", "one", "d1.txt")
    c2 = Chunk("D2", "d2", "two", "d2.txt")
    c3 = Chunk("D3", "d3", "three", "d3.txt")
    fused = reciprocal_rank_fusion(
        [
            [Candidate(c1, 5.0, 1, "bm25"), Candidate(c3, 4.0, 2, "bm25"), Candidate(c2, 3.0, 3, "bm25"), Candidate(c1, 2.0, 4, "bm25")],
            [Candidate(c2, 0.9, 1, "dense"), Candidate(c3, 0.8, 2, "dense"), Candidate(c1, 0.7, 3, "dense")],
        ],
        k=60,
        top_k=3,
    )
    assert [c.chunk.chunk_id for c in fused] == ["D1", "D2", "D3"]
    assert math.isclose(fused[0].score, (1 / 61) + (1 / 63), rel_tol=1e-9)

    docs = load_corpus_documents(CORPUS_DIR)
    embedder = DeterministicMockEmbedder()
    vec_index = NumPyVectorIndex(embedder.dimension, model_name=embedder.model_name, model_revision=embedder.model_revision)
    with SQLiteChunkStore(":memory:") as store:
        index_documents(docs, store, vec_index, embedder)
        dense = DenseRetriever(store, vec_index, embedder)
        bm25 = BM25Retriever(store)
        hybrid = HybridRRFRetriever([bm25, dense], k=60)
        assert dense.retrieve("Why will my notebook not hold a charge?", top_k=1)[0].chunk.source == "doc_battery.txt"
        assert hybrid.retrieve("Why will my notebook not hold a charge?", top_k=1)[0].chunk.source == "doc_battery.txt"

    html_doc = parse_file(CORPUS_DIR / "doc_html_sample.html", root_dir=CORPUS_DIR)
    assert html_doc.title == "Service Release Notes"
    assert "E-3302" in html_doc.text
    assert "SYSTEM_OVERRIDE" in html_doc.text

    with SQLiteChunkStore(":memory:") as store:
        empty_idx = NumPyVectorIndex(embedder.dimension)
        for bad_q in ("", "   ", "!!!", 'NOT NEAR "unclosed (foo:bar'):
            assert BM25Retriever(store).retrieve(bad_q, top_k=5) == []
            assert DenseRetriever(store, empty_idx, embedder).retrieve(bad_q, top_k=5) == []
            assert HybridRRFRetriever([BM25Retriever(store), DenseRetriever(store, empty_idx, embedder)]).retrieve(bad_q, top_k=5) == []
        expr, _ = build_fts5_query('E-1047 NOT "bad')
        assert '"E-1047"' in expr
        assert compute_doc_id("a\\b.md") == compute_doc_id("a/b.md")
        assert estimate_tokens("hello world") >= 2


def test_partial_rebuild_rejected_and_failed_rebuild_preserves_index() -> None:
    embedder_v1 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r1")
    vec_index = NumPyVectorIndex(
        embedder_v1.dimension,
        model_name=embedder_v1.model_name,
        model_revision=embedder_v1.model_revision,
    )
    doc_a = _make_doc("a.txt", "Error E-1047 in service alpha.")
    doc_b = _make_doc("b.txt", "Battery charge guide for laptop.")

    with SQLiteChunkStore(":memory:") as store:
        index_documents([doc_a, doc_b], store, vec_index, embedder_v1)
        prev_chunks = store.get_doc_chunk_ids(doc_a.doc_id) + store.get_doc_chunk_ids(doc_b.doc_id)
        prev_meta = store.get_all_meta()

        # Partial request on model/revision change MUST fail before mutating anything.
        embedder_v2 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r2")
        with pytest.raises(ValueError, match="omits 1 indexed document"):
            index_documents([doc_a], store, vec_index, embedder_v2)

        assert vec_index.model_revision == "r1"
        assert vec_index.has_chunks(prev_chunks)
        assert store.get_all_meta() == prev_meta
        assert store.document_count() == 2

        # Failed full-corpus rebuild (fails on doc #2) MUST preserve previous usable index.
        embedder_v2.fail_on_call = 2
        with pytest.raises(RuntimeError, match="Simulated embedding backend failure"):
            index_documents([doc_a, doc_b], store, vec_index, embedder_v2)

        assert vec_index.model_revision == "r1"
        assert vec_index.has_chunks(prev_chunks)
        assert store.get_all_meta() == prev_meta
        # Previous usable DenseRetriever with v1 still works cleanly.
        assert DenseRetriever(store, vec_index, embedder_v1).retrieve("E-1047", top_k=1)


def test_reconcile_model_mismatch_and_dense_retriever_guard() -> None:
    embedder_v1 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r1")
    embedder_v2 = DeterministicMockEmbedder(model_name="mock-v1", model_revision="r2")
    vec_index = NumPyVectorIndex(
        embedder_v1.dimension,
        model_name=embedder_v1.model_name,
        model_revision=embedder_v1.model_revision,
    )
    doc = _make_doc("a.txt", "Error E-1047 in service alpha.")

    with SQLiteChunkStore(":memory:") as store:
        index_documents([doc], store, vec_index, embedder_v1)
        all_ids = store.get_doc_chunk_ids(doc.doc_id)
        assert vec_index.has_chunks(all_ids)

        # DenseRetriever must refuse incompatible model/revision even when chunk IDs exist.
        with pytest.raises(ValueError, match="Incompatible embedding model"):
            DenseRetriever(store, vec_index, embedder_v2).retrieve("E-1047", top_k=1)

        # Failed reconcile on model mismatch keeps old v1 index intact.
        embedder_v2.fail_on_call = 1
        with pytest.raises(RuntimeError, match="Simulated embedding backend failure"):
            reconcile_vector_index(store, vec_index, embedder_v2)
        assert vec_index.model_revision == "r1"
        assert vec_index.has_chunks(all_ids)

        # Successful reconcile rebuilds even though all chunk IDs are already present.
        embedder_v2.fail_on_call = None
        rec = reconcile_vector_index(store, vec_index, embedder_v2)
        assert rec["rebuilt_model"] == 1
        assert rec["rebuilt_missing"] == len(all_ids)
        assert vec_index.model_revision == "r2"
        assert store.get_meta("model_revision") == "r2"
        assert DenseRetriever(store, vec_index, embedder_v2).retrieve("E-1047", top_k=1)


def test_dotted_and_slash_identifier_boundaries() -> None:
    with SQLiteChunkStore(":memory:") as store:
        cases = [
            ("v_exact", "Upgraded gateway to v2.4. Restart required."),
            ("v_longer", "Upgraded gateway to v2.4.1 today."),
            ("v_prefix", "Legacy branch 1.v2.4 archived."),
            ("s_exact", "Call endpoint api/v1. Returns JSON."),
            ("s_longer", "Call endpoint api/v1/users for profile."),
            ("s_prefix", "Deprecated old/api/v1 removed."),
        ]
        for cid, text in cases:
            store.upsert_document(cid, f"{cid}.txt", f"h_{cid}", [Chunk(cid, cid, text, f"{cid}.txt")])

        v_hits = {h.chunk.chunk_id: h for h in store.search_bm25("v2.4", top_k=10)}
        assert "exact_id:v2.4" in v_hits["v_exact"].reasons
        for bad in ("v_longer", "v_prefix"):
            if bad in v_hits:
                assert "exact_id:v2.4" not in v_hits[bad].reasons

        s_hits = {h.chunk.chunk_id: h for h in store.search_bm25("api/v1", top_k=10)}
        assert "exact_id:api/v1" in s_hits["s_exact"].reasons
        for bad in ("s_longer", "s_prefix"):
            if bad in s_hits:
                assert "exact_id:api/v1" not in s_hits[bad].reasons


def test_vector_manifest_integrity_swapped_ids_and_schema_v2(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec_v3"
    index = NumPyVectorIndex(dimension=4, model_name="m", model_revision="rev1", max_seq_length=256)
    c1 = Chunk("c1", "d1", "first", "a.txt")
    c2 = Chunk("c2", "d2", "second", "b.txt")
    index.upsert(
        [c1, c2],
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    index.save(vec_dir)

    meta_path = vec_dir / "vectors_meta.json"
    valid_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert valid_meta["schema_version"] == 3

    # Swapping ordered chunk_ids while leaving vectors.npz unchanged must fail.
    swapped = {**valid_meta, "chunk_ids": ["c2", "c1"]}
    meta_path.write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest integrity mismatch"):
        NumPyVectorIndex.load(vec_dir)

    # Altering doc_ids must fail.
    altered_docs = {**valid_meta, "doc_ids": ["d1", "d_other"]}
    meta_path.write_text(json.dumps(altered_docs), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest integrity mismatch"):
        NumPyVectorIndex.load(vec_dir)

    # Schema v2 explicitly reports rebuild requirement.
    legacy = {k: v for k, v in valid_meta.items() if k != "manifest_sha256"}
    legacy["schema_version"] = 2
    meta_path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version=2"):
        NumPyVectorIndex.load(vec_dir)
