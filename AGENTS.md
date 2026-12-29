# AGENTS.md — Adaptive Hybrid GraphRAG Engine

## Read first
- PLAN.md is the source of truth for requirements, milestones and acceptance criteria.
- Adaptive_Hybrid_GraphRAG_Technical_Reference.docx explains the research motivations, architecture, alternatives, metrics and interview questions.
- Current status: M0–M5 implemented and verified; next milestone is M6 (systematic ablations, failure analysis, and optional ML router comparison).
- Continue one verified milestone at a time starting from the next unchecked milestone in PLAN.md.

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
  - M3 pre-M4 integrity fixes committed and pushed to `origin/main` (`d0c4b48`: `fix: validate multi-hop evidence completeness and retrieval provenance integrity`).
  - M4 implemented & hardened, committed and pushed to `origin/main` (`01c8b7b`: `fix: enforce grounded context integrity and generation response validation`, on top of `cb46486`).
  - M5 implemented (ready to commit to `origin/main`): `benchmarks/metrics.py` (Recall@K, MRR@K, binary/graded nDCG@K, all-evidence recall, supporting-fact F1, p95 latency, strict top-k vs expanded-context aggregation, abstention/ops/overrun tracking), `benchmarks/datasets.py` (leakage-free BEIR, closed-context HotpotQA distractor, and supplemental technical adapters with deterministic seeded val/test splits), `benchmarks/prepare_data.py` (downloads SciFact + pinned HotpotQA via OS `truststore` into ignored `data/` with SHA-256 manifest), `benchmarks/run_eval.py` (B1–B6 runner with bounded batch indexing & resume, persisted index reuse, cold/warm separation, order rotation, JSONL/JSON/manifest/MD artifacts), `tests/fixtures/tech_bench_corpus/`, `tests/fixtures/tech_bench_queries.json`, `tests/test_m5_benchmarks.py`.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.76 GB available at M5 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M6 ablations (router, fallback, graph, BM25, pruning, context budget), error analysis, and optional CPU ML router comparison (after M5 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free `MockGroundedGenerator` default; FastAPI deferred; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search (no FAISS yet); `NetworkX MultiDiGraph` checksummed JSON persistence; BEIR SciFact + HotpotQA `dev_distractor` evaluated (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `52 passed, 1 deselected in 2.72s`.
  - `uv lock --check` → `Resolved 48 packages in 6ms`.
  - M5 Retrieval-only Benchmarks (ignored `artifacts/`, `HF_HUB_OFFLINE=1`, cold model load excluded from warm query latency):
    - `artifacts/m5_tech_supplemental` (4 docs, 6 test q, `top_k=3`, `synthetic_supplemental`, peak RSS `443.1 MiB`): `adaptive` Recall@3 `1.000`, All-Ev `1.000`, median `3.88 ms`, ops `1.33`, False Abs `0.000`, False Acc `0.500` (`T5` partial slipped through; `T6` unanswerable abstained).
    - `artifacts/m5_scifact_pilot` (600 docs, 50 test q, `sampled_corpus_with_distractors`, build `65.2 s`, peak RSS `856.7 MiB`): `adaptive` Recall@5 `0.857`, MRR `0.800`, nDCG `0.812`, All-Ev `0.820`, median `13.04 ms`, P95 `25.73 ms`, ops `1.92` (vs `always_on` `0.857`/`0.773`/`0.792`/`0.820`, `13.57 ms`, ops `3.00`), Esc `0.04`, False Abs `0.040`.
    - `artifacts/m5_scifact_stagec` (900 docs, 210 test q, `sampled_corpus_with_distractors`, build `96.1 s`, peak RSS `872.9 MiB`): `hybrid_rrf` slightly led (`0.883`/`0.819`/`0.827`/`0.867`, `18.12 ms`, ops `2.00`); `adaptive` matched `always_on` (`0.879`/`0.813`/`0.821`/`0.857`, `17.23 ms`, ops `1.98` vs `0.879`/`0.811`/`0.819`/`0.857`, `16.86 ms`, ops `3.00`), Esc `0.05`, False Abs `0.043`. Graph extracted only `12 nodes / 6 edges` (`0.000` recall).
    - `artifacts/m5_hotpot_pilot` (~800 docs, 56 test q, `closed_context_distractor`, build `171.5 s`, peak RSS `684.1 MiB`): `adaptive` Recall@5 `0.821`, MRR `0.879`, nDCG `0.774`, All-Ev `0.679`, median `31.77 ms`, ops `1.14` (vs `always_on` `0.812`/`0.906`/`0.778`/`0.643`, `37.44 ms`, ops `3.00`; 5 wins, 3 losses vs `always_on`), Esc `0.02`, False Abs `0.000`. Graph extracted only `6 nodes / 3 edges` (`0.000` recall).
- Risks: Rule-based graph extractor yields near-zero coverage on scientific abstracts (SciFact) and general Wikipedia paragraphs (HotpotQA), leaving `graph` at `0.000` recall outside structured org/technical corpora; CPU embedding indexing (~100–200 ms/doc) is the primary scaling bottleneck; heuristic sufficiency failed to catch partial-negation query `T5` (`"not yet assigned"`) and triggered 2–9 false abstentions on SciFact; `hybrid_rrf` slightly outperformed `adaptive` on SciFact Stage C (210 q); plus prior risks.
