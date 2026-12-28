# AGENTS.md — Adaptive Hybrid GraphRAG Engine

## Read first
- PLAN.md is the source of truth for requirements, milestones and acceptance criteria.
- Adaptive_Hybrid_GraphRAG_Technical_Reference.docx explains the research motivations, architecture, alternatives, metrics and interview questions.
- Current status: project is in planning; no code, tests, datasets or experimental results have been produced yet.
- Start at M0 in PLAN.md and continue one verified milestone at a time.

## Constraints
- Student laptop, CPU-first. Do not require a dedicated GPU, train large models, use paid cloud infrastructure or introduce heavyweight frameworks unnecessarily.
- Prefer Python, SQLite FTS5, CPU FAISS/NumPy, compact pretrained embeddings, NetworkX, spaCy and scikit-learn. Use optional API adapters; ask before incurring costs or accessing private data.
- Build the actual retrieval/routing algorithms, not a chatbot wrapper or a copy of another repository.
- Keep dependencies minimal and pinned/recorded once confirmed compatible. No global installs, secrets in source, destructive commands, unapproved Git pushes or modification outside this project.
- Use source provenance for every edge and retrieved chunk. Treat retrieved content as untrusted. Do not use test labels, gold answer fields or gold supporting facts for indexing, routing or tuning. Do not claim novelty or performance beyond evidence.

## Workflow
1. Inspect files and environment before edits; check git status if a repository exists.
2. Identify the next unchecked milestone; explain a short implementation approach and any blockers.
3. Implement small cohesive modules and tests. Use deterministic fixtures before external datasets or APIs.
4. Run relevant tests, lint/type checks as configured, then verify outputs and acceptance criteria. Never present an unrun test as passing.
5. Update PLAN.md checkboxes only for verified completion. Record concise decisions, changes, actual test commands/results, benchmark artifact paths and remaining risks in the handoff section below. Keep README usage accurate as code evolves.
6. For larger changes, audit correctness, resource consumption, security, edge cases, and reproducibility. Prefer minimal working designs before adding optional features.

## Handoff / current state (update at each checkpoint)
- Completed:
  - M0 committed and pushed to `origin/main` (`688d368`: `chore: initialize CPU-first GraphRAG project and test infrastructure`).
  - M1 committed and pushed to `origin/main` (`c54f08f`: `feat: implement and harden CPU-first lexical dense and hybrid retrieval`).
  - M2 committed and pushed to `origin/main` (`1f26d0d`: `perf: optimize graph entity linking and restore clean venv setup`, on top of `e956207`).
  - M3 implemented (ready to commit to `origin/main`): `src/graphrag/config.py` (`RouterConfig`, `EvidenceConfig`, `EngineBudgetConfig`, `EngineConfig`), `src/graphrag/routing.py` (deterministic `RuleRouter` + `RoutingDecision` with triggered rules & query features), `src/graphrag/evidence.py` (explainable uncalibrated heuristic `EvidenceChecker` with `no_query_term_overlap` guard, provenance check, bridge coverage, and functional-relation/opposing-status contradiction detection), `src/graphrag/engine.py` (`AdaptiveRetrievalEngine` with strategy reuse, `hybrid_rrf` expansion avoiding duplicate calls, budget-aware escalation, graph bridge preservation, retriever error recovery, cooperative time/op budgets, and explicit abstention), `tests/test_m3_adaptive.py`. Removed stale `.venv\Lib\site-packages\regex-2026.12.28.dist-info` that broke `transformers` version check.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.40 GB available at M0 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M4 provider-agnostic LLM adapter, citation-grounded answer prompt, mock generation, citation validation, and optional FastAPI endpoint (after M3 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free mock generation until M4; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search initially (FAISS optional later); `NetworkX MultiDiGraph` with checksummed JSON persistence (no pickle); rule-based router first (no LLM/ML router in M3); BEIR + HotpotQA prioritized (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `31 passed, 1 deselected in 1.16s`.
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 31 deselected, 1 warning in 14.60s`.
  - `uv lock --check` → `Resolved 48 packages in 3ms`.
  - 6-strategy fixture eval (warm, `HF_HUB_OFFLINE=1`, cold model load `15,661.5 ms` excluded):
    - Base (4 docs, 7 chunks, 4 queries): `adaptive` `1.000` recall (`3/3`), `1/1` unanswerable abstained, `0/3` false abstentions, `1.50` avg ops (vs `3.00` always-on), `4.18 ms` median (vs `6.87 ms` always-on, `8.64 ms` dense, `7.84 ms` hybrid_rrf), `25%` escalation (Q4 only).
    - Multi-hop (5 docs, 5 chunks, 5 queries): `adaptive` `1.000` recall (`4/4`), `1/1` unanswerable abstained, `0/4` false abstentions, `1.40` avg ops (vs `3.00` always-on), `1.21 ms` median (vs `9.79 ms` always-on), `20%` escalation (MH5 only).
- Risks: Evidence scores are uncalibrated heuristic proxies (must tune thresholds only on validation split in M5); synthetic fixtures are too small for general retrieval superiority claims; contradiction detection is rule-based (covers functional graph conflicts and opposing status keywords around exact IDs, not general NLI); `max_time_ms` is cooperative; harmless `transformers` `UserWarning`; plus prior risks (router misclassification, tail latency, dataset leakage, future API expense).
