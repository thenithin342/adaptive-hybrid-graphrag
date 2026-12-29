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
  - M5 implemented & methodologically hardened (ready to commit to `origin/main`, on top of `c7388bd`): `benchmarks/run_eval.py` (corpus/config fingerprinting via `index_manifest.json`, stale doc/vector/graph pruning on smaller corpora, chunk-level bounded embedding batching, unified `EvidenceChecker` abstention policy across all 6 strategies, `retrieved_chunk_count`/`unique_doc_count` tracking, full provenance in `manifest.json` incl. `dirty_worktree`/`command`/`query_ids`/`dataset_file_hashes`/`engine_config`), `benchmarks/metrics.py` (`supporting_document_f1` rename, `accepted_missing_evidence` diagnostic), `benchmarks/datasets.py` (`gold_conditioned_sampled_corpus`, `pooled_sampled_distractor_corpus`), `tests/test_m5_benchmarks.py` (regression tests for smaller-corpus pruning, config rebuild, doc edits, chunk batch caps, and manifest provenance).
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.76 GB available at M5 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M6 ablations (router, fallback, graph, BM25, pruning, context budget), error analysis, graph extraction coverage study, and optional CPU ML router comparison (after M5 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free `MockGroundedGenerator` default; FastAPI deferred; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search (no FAISS yet); `NetworkX MultiDiGraph` checksummed JSON persistence; BEIR SciFact + HotpotQA `dev_distractor` evaluated (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `53 passed, 1 deselected in 3.61s`.
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 53 deselected, 1 warning in 13.80s`.
  - `uv lock --check` → `Resolved 48 packages in 7ms`.
  - Historical `artifacts/m5_*` preserved untouched; note `m5_scifact_pilot` (50 q) and `m5_scifact_stagec` (210 q) overlap by **43 queries** (do not aggregate as independent evaluations).
  - Corrected unified-policy M5v2 Benchmarks (reused persisted indexes, `0.0 ms` re-embedding, `HF_HUB_OFFLINE=1`, cold load excluded):
    - `artifacts/m5v2_tech_supplemental` (`synthetic_supplemental`, 4 docs, 6 test q, `top_k=3`, peak RSS `433.7 MiB`): `adaptive` R@3 `1.000`, Supp-Doc-F1 `0.708`, med `12.31 ms`, ops `1.33`, Esc `0.17`, F-Abs `0.000`, F-Acc `0.500` (`T5`), Acc-Miss-Ev `0.000`.
    - `artifacts/m5v2_scifact_stagec` (`gold_conditioned_sampled_corpus`, 900 docs, 210 test q, `top_k=5`, peak RSS `460.1 MiB`): `hybrid_rrf` led (`0.883`/`0.819`/`0.827`/`0.867`, F-Abs `0.043`, Acc-Miss-Ev `0.114`); `adaptive` matched `always_on` (`0.879`/`0.813`/`0.821`/`0.857`, med `27.74 ms`, ops `1.98`, F-Abs `0.043`, Acc-Miss-Ev `0.119` vs `always_on` `32.53 ms`, ops `3.00`, F-Abs `0.043`, Acc-Miss-Ev `0.119`). **`graph` recall `0.000`** (`12 nodes / 6 edges`).
    - `artifacts/m5v2_hotpot_pilot` (`pooled_sampled_distractor_corpus`, ~800 docs, 56 test q, `top_k=5`, peak RSS `446.9 MiB`): `adaptive` R@5 `0.821`, MRR `0.879`, nDCG `0.774`, All-Ev `0.679`, med `10.29 ms`, ops `1.14`, F-Abs `0.000`, Acc-Miss-Ev `0.321` (vs `always_on` `0.812`/`0.906`/`0.778`/`0.643`, `14.23 ms`, ops `3.00`, Acc-Miss-Ev `0.357`). **`graph` recall `0.000`** (`6 nodes / 3 edges`).
- Risks: **`graph` achieved `0.000` recall on both sampled public datasets** (rule-based extractor does not cover scientific abstracts or general Wikipedia text); full 5,183-doc SciFact corpus not yet indexed (~9.5 min extrapolated CPU time); `hybrid_rrf` slightly outperformed `adaptive` on SciFact Stage C (210 q); partial-negation query `T5` slipped through; plus prior risks.
