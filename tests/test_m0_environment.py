"""M0 verification tests: environment, typed interfaces, and deterministic fixtures."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from graphrag import __version__
from graphrag.models import (
    Candidate,
    Chunk,
    Edge,
    Entity,
    QueryResult,
    RetrievalTrace,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
CORPUS_DIR = FIXTURES_DIR / "corpus"
QUERIES_FILE = FIXTURES_DIR / "queries.json"


def test_python_version_and_package_import() -> None:
    assert sys.version_info[:2] == (3, 12)
    assert __version__ == "0.1.0"


def test_sqlite_fts5_available() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(chunk_id, text)")
        conn.execute(
            "INSERT INTO docs (chunk_id, text) VALUES (?, ?)",
            ("c1", "Error E-1047 checksum failure"),
        )
        # Quote hyphenated identifiers in FTS5 MATCH syntax so '-' is not parsed as an operator.
        rows = conn.execute(
            "SELECT chunk_id FROM docs WHERE docs MATCH ?", ('"E-1047"',)
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("c1",)]


def test_core_models_round_trip() -> None:
    chunk = Chunk(
        chunk_id="doc_errors:0",
        doc_id="doc_errors",
        text="Error E-1047 occurs when checksum validation fails.",
        source="doc_errors.md",
        section="Error E-1047",
    )
    entity = Entity(entity_id="rahul", name="Rahul", entity_type="PERSON")
    edge = Edge(
        source_entity_id="rahul",
        relation="MANAGES",
        target_entity_id="team_alpha",
        source_chunk_ids=("doc_org_graph:0",),
    )
    candidate = Candidate(
        chunk=chunk,
        score=1.0,
        rank=1,
        retriever="bm25",
        reasons=("exact_term:E-1047",),
    )
    trace = RetrievalTrace(
        initial_route="bm25",
        strategies_used=("bm25",),
        stop_reason="sufficient_evidence",
        sufficiency_score=0.9,
        elapsed_ms=1.2,
    )
    result = QueryResult(
        query="What causes error E-1047?",
        answer="Checksum validation failure.",
        citations=(chunk.chunk_id,),
        candidates=(candidate,),
        trace=trace,
        abstained=False,
    )
    assert entity.entity_id == "rahul"
    assert edge.source_chunk_ids == ("doc_org_graph:0",)
    assert result.citations == ("doc_errors:0",)
    assert result.abstained is False


def test_deterministic_corpus_and_queries_integrity() -> None:
    corpus_files = sorted(p.name for p in CORPUS_DIR.iterdir() if p.is_file())
    assert corpus_files == [
        "doc_battery.txt",
        "doc_errors.md",
        "doc_html_sample.html",
        "doc_org_graph.md",
    ]
    for name in corpus_files:
        text = (CORPUS_DIR / name).read_text(encoding="utf-8")
        assert len(text.strip()) > 0

    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    assert len(queries) == 4
    query_ids = [q["query_id"] for q in queries]
    assert len(query_ids) == len(set(query_ids))
    assert {q["query_type"] for q in queries} == {
        "exact",
        "semantic",
        "multi_hop",
        "unanswerable",
    }

    corpus_set = set(corpus_files)
    for q in queries:
        for src in q["expected_sources"]:
            assert src in corpus_set, f"Unknown source {src!r} in {q['query_id']}"
    # Queries metadata must live outside the corpus directory to prevent leakage.
    assert QUERIES_FILE.parent != CORPUS_DIR
