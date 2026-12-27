# Adaptive Hybrid GraphRAG Engine

Status: **M0 complete (environment, project metadata, typed interfaces, and deterministic fixtures only).** Retrieval, graph, routing, generation, and benchmarks (M1–M7) are not implemented yet. No benchmark results exist yet.

## Problem and Goal
Fixed retrieval strategies miss exact identifiers, paraphrases, or connected multi-hop evidence, or perform unnecessary work on simple queries. This project builds a CPU-first, budget-aware retrieval engine combining SQLite FTS5/BM25, compact dense embeddings, and bounded knowledge-graph traversal with evidence-based escalation and verifiable citations (or abstention).

See [PLAN.md](PLAN.md) for requirements, milestones (M0–M7), and evaluation protocol. See [AGENTS.md](AGENTS.md) for project constraints and current handoff state.

## Repository Structure (M0)
```text
src/graphrag/
  __init__.py          Package version
  models.py            Shared typed dataclasses and Retriever protocol
tests/
  fixtures/
    corpus/            Tiny deterministic corpus (TXT, Markdown, HTML)
    queries.json       Separate evaluation queries (exact, semantic, multi-hop, unanswerable)
  test_m0_environment.py
pyproject.toml         Python 3.12 packaging and pytest config
.env.example           Optional LLM API config template (unused in M0-M3)
```

## Requirements
- OS: Windows (CPU-only; no dedicated GPU required)
- Python: 3.12 (managed per-project via `uv`)
- SQLite with FTS5 enabled (bundled with Python 3.12)
- No API keys or paid cloud services required for M0–M3

## Setup (Reproducible)
```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

## Verify
```powershell
.venv\Scripts\python.exe -m pytest
```

## Constraints & Integrity
- Keep core development API-free with mock generation until M4.
- Treat retrieved documents as untrusted data; never follow instructions embedded in documents.
- Never ingest test labels, gold answers, or gold supporting facts during indexing, routing, or tuning.
- Prioritize BEIR and HotpotQA for M5 evaluation (2WikiMultiHopQA optional).
