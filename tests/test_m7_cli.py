"""Offline smoke tests for the M7 zero-dependency CLI demo."""

from __future__ import annotations

import json
from pathlib import Path

from graphrag.cli import _cmd_demo, _cmd_index, _cmd_query


def test_cli_index_query_and_abstention(tmp_path: Path) -> None:
    corpus = Path("tests/fixtures/multihop_corpus")
    idx_dir = tmp_path / "idx"
    stats = _cmd_index(corpus, idx_dir, embedder_kind="mock", prune_missing=False)
    assert stats["docs"] >= 3
    assert stats["graph_edges"] >= 3

    answered = json.loads(
        _cmd_query(
            idx_dir,
            "Which division owns the system developed by Elena's team?",
            embedder_kind="mock",
            provider="mock",
            as_json=True,
        )
    )
    assert answered["abstained"] is False
    assert answered["is_mock_testing_only"] is True
    assert len(answered["citations"]) >= 3
    assert answered["graph_paths"]

    abstained = json.loads(
        _cmd_query(
            idx_dir,
            "What is the secret launch code for Mars Mission 2099?",
            embedder_kind="mock",
            provider="mock",
            as_json=True,
        )
    )
    assert abstained["abstained"] is True
    assert abstained["citations"] == []


def test_cli_demo_text_output() -> None:
    out = _cmd_demo(Path("tests/fixtures/multihop_corpus"), embedder_kind="mock", as_json=False)
    assert "MOCK — testing only" in out
    assert "ABSTAINED" in out
