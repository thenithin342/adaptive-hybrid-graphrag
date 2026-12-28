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
  - M1 implemented & hardened (ready to commit to `origin/main`): `src/graphrag/ingestion.py` (TXT/MD/HTML parsing, normalization, content-aware chunk IDs `<doc_id>:<index>:<hash8>`, strict token-budget splitting incl. oversized atoms & Unicode), `src/graphrag/indexes.py` (persistent SQLite FTS5/BM25 with `index_meta`, `doc_version`, safe phrase-quoting, hyphen/underscore/dot/slash-strict identifier matching allowing trailing sentence punctuation & unbounded identifier recall pool; pickle-free atomic `NumPyVectorIndex` schema v2 with SHA-256 checksum & strict validation; staged failure-safe `index_documents()` rejecting partial config/model rebuilds unless `prune_missing=True` + `reconcile_vector_index()` rebuilding on model/revision mismatch; lazy CPU `SentenceTransformerEmbedder` via `transformers` mean pooling at pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `allow_truncation=False`), `src/graphrag/retrieval.py` (`BM25Retriever`, `DenseRetriever` with model-compatibility guard, `HybridRRFRetriever`, `reciprocal_rank_fusion`), `tests/test_m1_offline.py`, and `tests/test_m1_cpu_embedding_integration.py`.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.40 GB available at M0 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`. `sentence-transformers` removed.
- Next: M2 knowledge graph extraction with source provenance (`NetworkX MultiDiGraph`), cautious alias resolution, entity linking, and bounded best-first 3-hop traversal (after final M1 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free mock generation until M4; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search initially (FAISS optional later); BEIR + HotpotQA prioritized (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`): `.venv\Scripts\python.exe -m pytest -v` → `14 passed, 1 deselected in 1.02s`.
  - `uv lock --check` → `Resolved 48 packages in 5ms`.
  - Clean venv install + offline suite prior to final targeted patch (`scratch/clean_venv`): `11 passed, 1 deselected in 7.17s`.
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 14 deselected, 1 warning in 22.22s` (incl. oversized 80× identifier & Unicode doc, `dim=384`, `max_seq_length=256`, `truncated_count=0`, pickle-free save/load).
  - Fixture corpus (4 docs, 7 chunks, cached `all-MiniLM-L6-v2` on CPU): RSS `33.0 MiB` before load → cold load `17,871.4 ms` (`442.4 MiB`) → warm-model indexing `802.8 ms` (`453.0 MiB`) → warm 5-run median query latency: BM25 `0.36–0.66 ms`, Dense `36.79–63.41 ms`, Hybrid RRF `32.72–54.11 ms` (Q2 hybrid outlier `183.81 ms` overlapped concurrent clean-venv install); final RSS `452.3 MiB` (peak `453.4 MiB`).
- Risks: `transformers` emits a harmless `UserWarning` about `max_length` ignored when `allow_truncation=False` and `padding=True`; `Q4` unanswerable query still returns generic-word matches (`Product`, dense cosine `0.1893`) confirming M3 abstention is essential; cold CPU model load takes ~18s and ~410 MiB extra RAM; GitHub MCP credentials invalid (`gh` CLI works); plus prior risks (graph extraction errors, missed bridge passages, router misclassification, tail latency, dataset leakage, future API expense).
