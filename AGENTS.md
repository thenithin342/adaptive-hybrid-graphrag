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
  - M2 finalized (committed & pushed after targeted entity-linking optimization): `src/graphrag/graph.py` (`KnowledgeGraph` backed by `networkx.MultiDiGraph`, 12 domain-general relation patterns, zero hardcoded fixture names, conservative entity/type resolution & ambiguous alias tracking, `O(query n-grams)` longest-first entity linking via `_surface_index` with possessive support and cooperative deadline checks, multi-source provenance & `doc_version` tracking, `find_stale_chunk_ids()`/`reconcile_with_store()` syncing against `SQLiteChunkStore`, atomic checksummed pickle-free JSON persistence, `GraphTraversalConfig` with `max_hops`/`max_expanded_nodes`/`max_edges`/`max_heap_size`/cooperative `max_time_ms`, lazy edge iteration, injectable `clock`, per-path cycle prevention with `best_hop` allowing strictly shorter alternate paths, `traversal_ms` vs `elapsed_ms` stats), `tests/fixtures/multihop_corpus/`, `tests/fixtures/multihop_queries.json`, `tests/test_m2_graph.py`. `networkx==3.7` pinned in `pyproject.toml` and locked in `uv.lock`.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.40 GB available at M0 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv` restored via `uv sync --frozen --extra dev --extra embeddings`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M3 configurable rule router, evidence sufficiency checker, escalation, and abstention (after final M2 approval).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check` & isolated `uv sync --frozen`); API-free mock generation until M4; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search initially (FAISS optional later); `NetworkX MultiDiGraph` with checksummed JSON persistence (no pickle); BEIR + HotpotQA prioritized (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `24 passed, 1 deselected in 3.26s`.
  - `uv lock --check` → `Resolved 48 packages in 11ms`.
  - 5,000-entity end-to-end hub benchmark (`max_time_ms=500.0`, `max_edges=50`, `max_heap_size=25`): before n-gram lookup `~500.2 ms` (`traversed_edges=0`, `hits=0`, timed out in linking) → after `traversal_ms=1.04 ms`, `elapsed_ms=1.26 ms` (`expanded_nodes=1`, `traversed_edges=50`, `hits=1`, `timed_out=False`, `hit_edge_budget=True`, `hit_heap_budget=True`, `stop_reason='max_edges'`).
  - 5,000-entity cooperative timeout (`max_time_ms=5.0`, `max_edges=250`): `traversal_ms=5.24 ms`, `elapsed_ms=5.25 ms`, `timed_out=True`, `stop_reason='timed_out'`.
  - Prior clean venv `uv sync --frozen --extra dev --extra embeddings` (`scratch/m2_clean_venv`): `23 passed, 1 deselected in 2.91s`; prior real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 23 deselected, 1 warning in 66.17s`.
  - Multi-hop synthetic fixture eval (5 docs, 5 chunks, 17 graph nodes, 13 edges, `top_k=5`, `HF_HUB_OFFLINE=1`): Graph build `6.21 ms` (`RSS 454.1 -> 463.1 MiB`, peak `463.6 MiB`). All 4 retrievers reached `1.000` supporting & all-evidence recall on 4/4 answerable queries (corpus too small for recall claims); median latencies: Graph `0.34 ms`, BM25 `0.37 ms`, Hybrid RRF `9.98 ms`, Dense `10.77 ms`.
- Risks: `max_time_ms` is cooperative (not hard real-time); synthetic 5-doc corpus is too small to claim retrieval superiority (needs M5 HotpotQA/BEIR); rule-based extraction misses lowercase entities, coreference, and paraphrased predicates; `GraphRetriever` can still expand unrelated neighbor edges up to `max_hops` on 1-hop queries; harmless `transformers` `UserWarning`; leftover `.venv` warning for `regex-2026.12.28.dist-info` missing `RECORD` from earlier aborted sync; plus prior risks (router misclassification, tail latency, dataset leakage, future API expense).
