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
- Completed: M0 environment inventory, local Git repo initialized on `main` with `origin` set to `https://github.com/thenithin342/adaptive-hybrid-graphrag.git` (empty remote verified via `git ls-remote`; no commits pushed), Python 3.12.13 `.venv` via `uv` (no global Python modified), `pyproject.toml`, `.env.example`, `README.md`, `src/graphrag/__init__.py`, `src/graphrag/models.py` (typed interfaces + `Retriever` protocol), deterministic fixture corpus (`tests/fixtures/corpus/`), separate `tests/fixtures/queries.json`, and `tests/test_m0_environment.py`.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.40 GB available during check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 with FTS5, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M1 parsing, chunking, metadata, SQLite FTS5/BM25 (with safe query escaping for hyphenated identifiers like `E-1047`), CPU dense embeddings (`all-MiniLM-L6-v2` + NumPy/FAISS CPU), and fixed hybrid RRF.
- Decisions locked: Python 3.12 via `uv`; API-free mock generation until M4; CPU-only; BEIR + HotpotQA prioritized (2WikiMultiHopQA optional).
- Tests/benchmarks: `.venv\Scripts\python.exe -m pytest -v` → `4 passed in 0.11s`. No benchmarks yet.
- Risks: SQLite FTS5 treats `-` as an operator unless phrase-quoted (`"E-1047"`), so M1 must sanitize/quote user queries; available RAM (~4.4 GB free at check time) warrants keeping dense/reranker models compact and lazy-loaded; Windows CPU wheel compatibility for `faiss-cpu`/`sentence-transformers`/`spacy` not yet installed/tested; GitHub MCP credentials invalid (`gh` CLI keyring auth works); plus prior risks (graph extraction errors, missed bridge passages, router misclassification, tail latency, dataset leakage, future API expense).
