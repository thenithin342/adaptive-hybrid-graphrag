"""Offline unit and regression tests for M2 knowledge graph and bounded traversal."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphrag.graph import (
    GraphRetriever,
    GraphTraversalConfig,
    KnowledgeGraph,
)
from graphrag.indexes import SQLiteChunkStore
from graphrag.ingestion import (
    ParsedDocument,
    chunk_document,
    compute_doc_id,
    compute_text_hash,
    load_corpus_documents,
)
from graphrag.models import Chunk

MULTIHOP_CORPUS = Path(__file__).parent / "fixtures" / "multihop_corpus"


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


def _load_into_store_and_graph(docs: list[ParsedDocument]) -> tuple[SQLiteChunkStore, KnowledgeGraph]:
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    for doc in docs:
        chunks = chunk_document(doc)
        store.upsert_document(doc.doc_id, doc.source, doc.content_hash, chunks, doc.metadata)
        kg.add_chunks(store.get_chunks_by_ids([c.chunk_id for c in chunks]).values())
    return store, kg


def test_cross_document_three_hop_and_bridge_preservation() -> None:
    docs = load_corpus_documents(MULTIHOP_CORPUS)
    store, kg = _load_into_store_and_graph(docs)
    try:
        retriever = GraphRetriever(store, kg, config=GraphTraversalConfig(max_hops=3, max_expanded_nodes=20))
        hits = retriever.retrieve("Which division owns the system developed by Elena's team?", top_k=5)
        sources = {h.chunk.source for h in hits}
        assert {"hop1_leaders.md", "hop2_products.md", "hop3_owners.md"} <= sources
        assert retriever.last_stats.max_hop_reached == 3
        assert retriever.last_stats.timed_out is False
        # Verify deterministic ranking across repeated runs.
        hits_2 = retriever.retrieve("Which division owns the system developed by Elena's team?", top_k=5)
        assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in hits_2]
    finally:
        store.close()


def test_unseen_entities_and_relationships() -> None:
    docs = [
        _make_doc("d1.txt", "Zara manages Team Quasar."),
        _make_doc("d2.txt", "Team Quasar built Platform Atlas."),
        _make_doc("d3.txt", "Platform Atlas is owned by Ocean Division."),
    ]
    store, kg = _load_into_store_and_graph(docs)
    try:
        retriever = GraphRetriever(store, kg)
        hits = retriever.retrieve("Which division owns the platform built by Zara's team?", top_k=5)
        assert {h.chunk.source for h in hits} == {"d1.txt", "d2.txt", "d3.txt"}
        assert any("MANAGES" in " ".join(h.reasons) for h in hits)
        assert any("DEVELOPED" in " ".join(h.reasons) for h in hits)
        assert any("OWNED_BY" in " ".join(h.reasons) for h in hits)
    finally:
        store.close()


def test_cycles_disconnected_and_ambiguous_aliases() -> None:
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        c1 = Chunk("c1", "d1", "Node A depends on Node B.", "d1.txt")
        c2 = Chunk("c2", "d2", "Node B depends on Node C.", "d2.txt")
        c3 = Chunk("c3", "d3", "Node C depends on Node A.", "d3.txt")
        c4 = Chunk("c4", "d4", "Node X depends on Node Y.", "d4.txt")
        for c in (c1, c2, c3, c4):
            store.upsert_document(c.doc_id, c.source, f"h_{c.chunk_id}", [c])
        kg.add_chunks([c1, c2, c3, c4])

        retriever = GraphRetriever(store, kg, config=GraphTraversalConfig(max_hops=5, max_expanded_nodes=20))
        hits = retriever.retrieve("What does Node A depend on?", top_k=10)
        hit_ids = {h.chunk.chunk_id for h in hits}
        assert {"c1", "c2", "c3"} <= hit_ids
        assert "c4" not in hit_ids  # Disconnected component must stay unreachable.

        # Ambiguous alias must NOT merge distinct entities or silently guess one.
        e1 = kg.add_entity("Team Alpha", entity_type="TEAM", aliases=("Alpha",))
        e2 = kg.add_entity("Project Alpha", entity_type="PRODUCT", aliases=("Alpha",))
        assert e1 != e2
        seeds, ambiguous, _ = kg.link_query_entities("Tell me about Alpha")
        assert seeds == []
        assert "alpha" in ambiguous

        # Longest-first exact match still resolves unambiguous full name.
        seeds2, amb2, _ = kg.link_query_entities("Tell me about Team Alpha")
        assert seeds2 == [e1]
        assert amb2 == []
    finally:
        store.close()


def test_missing_entities_empty_graph_and_budgets() -> None:
    store = SQLiteChunkStore(":memory:")
    empty_kg = KnowledgeGraph()
    try:
        assert GraphRetriever(store, empty_kg).retrieve("Elena", top_k=5) == []

        docs = load_corpus_documents(MULTIHOP_CORPUS)
        store2, kg = _load_into_store_and_graph(docs)
        try:
            # Missing entity returns empty list.
            assert GraphRetriever(store2, kg).retrieve("Which division owns Product Zephyr?", top_k=5) == []

            # Hop budget: max_hops=1 must NOT reach hop3_owners.md.
            hop1 = GraphRetriever(store2, kg, config=GraphTraversalConfig(max_hops=1, max_expanded_nodes=20))
            hits_hop1 = hop1.retrieve("Which division owns the system developed by Elena's team?", top_k=5)
            assert hop1.last_stats.max_hop_reached <= 1
            assert "hop3_owners.md" not in {h.chunk.source for h in hits_hop1}

            # Node budget: max_expanded_nodes=1 expands only seed node.
            node_limited = GraphRetriever(store2, kg, config=GraphTraversalConfig(max_hops=3, max_expanded_nodes=1))
            node_limited.retrieve("Which division owns the system developed by Elena's team?", top_k=5)
            assert node_limited.last_stats.expanded_nodes <= 1
            assert node_limited.last_stats.hit_node_budget is True

            # Time budget: tiny deadline triggers clean timeout without crashing.
            time_limited = GraphRetriever(store2, kg, config=GraphTraversalConfig(max_hops=3, max_time_ms=0.0001))
            time_limited.retrieve("Which division owns the system developed by Elena's team?", top_k=5)
            assert time_limited.last_stats.timed_out is True
        finally:
            store2.close()
    finally:
        store.close()


def test_multisource_provenance_update_and_invalidation() -> None:
    doc1 = _make_doc("s1.txt", "Priya manages Team Orion.")
    doc2 = _make_doc("s2.txt", "Priya manages Team Orion.")
    doc1_updated = _make_doc("s1.txt", "Priya manages Team Nova.")

    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        c1 = chunk_document(doc1)
        c2 = chunk_document(doc2)
        store.upsert_document(doc1.doc_id, doc1.source, doc1.content_hash, c1)
        store.upsert_document(doc2.doc_id, doc2.source, doc2.content_hash, c2)
        kg.add_chunks(c1 + c2)
        assert kg.edge_count == 1
        assert len(kg.all_edges()[0].source_chunk_ids) == 2

        # Update doc1: old edge remains because doc2 still supports it; new edge added.
        c1_new = chunk_document(doc1_updated)
        _, removed_ids = store.upsert_document(
            doc1_updated.doc_id, doc1_updated.source, doc1_updated.content_hash, c1_new
        )
        kg.remove_chunks(removed_ids)
        kg.add_chunks(c1_new)
        assert kg.edge_count == 2
        edges = kg.all_edges()
        assert all(c1[0].chunk_id not in e.source_chunk_ids for e in edges)

        # Delete doc2: Team Orion edge loses its last source and must be removed.
        kg.remove_document(doc2.doc_id)
        store.delete_document(doc2.doc_id)
        assert kg.edge_count == 1
        assert "Team Nova" in kg.get_entity(kg.all_edges()[0].target_entity_id).name
    finally:
        store.close()


def test_safe_json_persistence_and_corruption_rejection(tmp_path: Path) -> None:
    docs = load_corpus_documents(MULTIHOP_CORPUS)
    store, kg = _load_into_store_and_graph(docs)
    try:
        graph_path = tmp_path / "graph.json"
        kg.save(graph_path)

        loaded = KnowledgeGraph.load(graph_path)
        assert loaded.node_count == kg.node_count
        assert loaded.edge_count == kg.edge_count
        assert loaded.all_edges() == kg.all_edges()

        # Tamper checksum and verify load rejects corruption.
        data = json.loads(graph_path.read_text(encoding="utf-8"))
        data["checksum_sha256"] = "0" * 64
        graph_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="checksum mismatch"):
            KnowledgeGraph.load(graph_path)
    finally:
        store.close()


def test_high_degree_hub_edge_and_heap_budgets_end_to_end() -> None:
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        hub = kg.add_entity("Central Hub", entity_type="PRODUCT")
        c = Chunk("c_hub", "d_hub", "Central Hub connects leaves.", "hub.txt")
        store.upsert_document("d_hub", "hub.txt", "h0", [c])
        for i in range(5000):
            leaf = kg.add_entity(f"Leaf {i}", entity_type="PRODUCT")
            kg.add_edge(hub, "DEPENDS_ON", leaf, ["c_hub"], doc_ids={"c_hub": "d_hub"})

        # With O(query n-grams) entity linking, linking finishes well inside budget
        # and traversal stops strictly at max_edges / max_heap_size.
        cfg = GraphTraversalConfig(
            max_hops=2, max_expanded_nodes=10, max_edges=50, max_heap_size=25, max_time_ms=500.0
        )
        retriever = GraphRetriever(store, kg, config=cfg)
        hits = retriever.retrieve("What does Central Hub depend on?", top_k=5)
        assert hits
        assert retriever.last_stats.timed_out is False
        assert retriever.last_stats.traversed_edges == 50
        assert retriever.last_stats.hit_edge_budget is True
        assert retriever.last_stats.hit_heap_budget is True
        assert retriever.last_stats.stop_reason == "max_edges"
        assert retriever.last_stats.traversal_ms <= retriever.last_stats.elapsed_ms
    finally:
        store.close()


def test_deterministic_cooperative_timeout_with_injectable_clock() -> None:
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        hub = kg.add_entity("Central Hub", entity_type="PRODUCT")
        c = Chunk("c_hub", "d_hub", "Central Hub connects leaves.", "hub.txt")
        store.upsert_document("d_hub", "hub.txt", "h0", [c])
        for i in range(20):
            leaf = kg.add_entity(f"Leaf {i}", entity_type="PRODUCT")
            kg.add_edge(hub, "DEPENDS_ON", leaf, ["c_hub"], doc_ids={"c_hub": "d_hub"})

        # Advance clock past deadline during traversal deterministically (no wall-clock flakiness).
        call_count = {"n": 0}

        def fake_clock() -> float:
            call_count["n"] += 1
            return 0.0 if call_count["n"] <= 35 else 0.010

        t_cfg = GraphTraversalConfig(max_hops=2, max_expanded_nodes=10, max_edges=100, max_time_ms=5.0)
        t_retriever = GraphRetriever(store, kg, config=t_cfg, clock=fake_clock)
        t_retriever.retrieve("What does Central Hub depend on?", top_k=5)
        assert t_retriever.last_stats.timed_out is True
        assert t_retriever.last_stats.stop_reason == "timed_out"
        assert t_retriever.last_stats.traversed_edges < 20
    finally:
        store.close()


def test_stale_graph_reload_reconciliation_preserves_multisource(tmp_path: Path) -> None:
    doc1 = _make_doc("s1.txt", "Priya manages Team Orion.")
    doc2 = _make_doc("s2.txt", "Priya manages Team Orion.")
    doc3 = _make_doc("s3.txt", "Marcus leads Team Cobalt.")

    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        c1 = chunk_document(doc1)
        c2 = chunk_document(doc2)
        c3 = chunk_document(doc3)
        store.upsert_document(doc1.doc_id, doc1.source, doc1.content_hash, c1)
        store.upsert_document(doc2.doc_id, doc2.source, doc2.content_hash, c2)
        store.upsert_document(doc3.doc_id, doc3.source, doc3.content_hash, c3)
        kg.add_chunks(
            list(store.get_chunks_by_ids([c1[0].chunk_id, c2[0].chunk_id, c3[0].chunk_id]).values())
        )
        assert kg.edge_count == 2

        graph_path = tmp_path / "stale_graph.json"
        kg.save(graph_path)

        # Delete doc1 (shared edge) and doc3 (single-source edge) from SQLite only.
        store.delete_document(doc1.doc_id)
        store.delete_document(doc3.doc_id)

        reloaded = KnowledgeGraph.load(graph_path)
        stale = reloaded.find_stale_chunk_ids(store)
        assert set(stale) == {c1[0].chunk_id, c3[0].chunk_id}

        rec = reloaded.reconcile_with_store(store)
        assert rec["stale_chunks_removed"] == 2
        assert rec["edges_removed"] == 1
        assert rec["edges_updated"] == 1
        # Shared edge survives backed solely by c2.
        assert reloaded.edge_count == 1
        assert reloaded.all_edges()[0].source_chunk_ids == (c2[0].chunk_id,)
    finally:
        store.close()


def test_shorter_alternate_path_not_suppressed_by_longer_path() -> None:
    store = SQLiteChunkStore(":memory:")
    kg = KnowledgeGraph()
    try:
        seed = kg.add_entity("Seed", entity_type="TEAM")
        relay = kg.add_entity("Relay", entity_type="TEAM")
        target = kg.add_entity("Target", entity_type="PRODUCT")

        c_short = Chunk("c_short", "d1", "Seed developed Target.", "short.txt")
        c_r1 = Chunk("c_r1", "d2", "Seed manages Relay.", "r1.txt")
        c_r2 = Chunk("c_r2", "d3", "Relay developed Target.", "r2.txt")
        for c in (c_short, c_r1, c_r2):
            store.upsert_document(c.doc_id, c.source, f"h_{c.chunk_id}", [c])

        # Short 1-hop edge has lower confidence than 2-hop relay edges.
        kg.add_edge(seed, "DEVELOPED", target, ["c_short"], confidence=0.2, doc_ids={"c_short": "d1"})
        kg.add_edge(seed, "MANAGES", relay, ["c_r1"], confidence=1.0, doc_ids={"c_r1": "d2"})
        kg.add_edge(relay, "DEVELOPED", target, ["c_r2"], confidence=1.0, doc_ids={"c_r2": "d3"})

        retriever = GraphRetriever(
            store, kg, config=GraphTraversalConfig(max_hops=3, max_expanded_nodes=10, bidirectional=False)
        )
        hits = retriever.retrieve("What product did Seed manage and develop?", top_k=5)
        hit_ids = {h.chunk.chunk_id for h in hits}
        assert {"c_short", "c_r1", "c_r2"} <= hit_ids
        assert any("Seed ->[DEVELOPED]-> Target" in p for p in retriever.last_stats.paths)
    finally:
        store.close()
