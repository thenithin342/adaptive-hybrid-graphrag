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


def test_cli_demo_text_and_valid_json_array() -> None:
    corpus = Path("tests/fixtures/multihop_corpus")
    out = _cmd_demo(corpus, embedder_kind="mock", as_json=False)
    assert "MOCK — testing only" in out
    assert "ABSTAINED" in out

    raw_json = _cmd_demo(corpus, embedder_kind="mock", as_json=True)
    parsed = json.loads(raw_json)
    assert isinstance(parsed, list)
    assert len(parsed) == 2
    assert parsed[0]["abstained"] is False
    assert parsed[1]["abstained"] is True


def test_cli_query_gemini_wires_explicit_api_budget(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import patch

    idx_dir = tmp_path / "idx"
    _cmd_index(Path("tests/fixtures/multihop_corpus"), idx_dir, embedder_kind="mock", prune_missing=False)
    captured: dict = {}

    class _FakeGemini:
        provider = "gemini"
        model = "fake"

        def __init__(self, *, model: str, budget=None, **kwargs):
            captured["model"] = model
            captured["budget"] = budget

        def generate(self, req):
            from graphrag.generation import GenerationResponse

            return GenerationResponse("gemini", "fake", None, (), insufficient_evidence=True)

    with patch("graphrag.cli.GeminiGenerator", _FakeGemini):
        _cmd_query(
            idx_dir,
            "Which division owns the system developed by Elena's team?",
            embedder_kind="mock",
            provider="gemini",
            max_calls=3,
            max_tokens=4096,
            as_json=True,
        )
    assert captured["budget"] is not None
    assert captured["budget"].max_calls == 3
    assert captured["budget"].max_total_tokens == 4096
