# AGENTS.md — Adaptive Hybrid GraphRAG Engine

## Read first
- PLAN.md is the source of truth for requirements, milestones and acceptance criteria.
- Adaptive_Hybrid_GraphRAG_Technical_Reference.docx explains the research motivations, architecture, alternatives, metrics and interview questions.
- Current status: M0–M4 implemented and verified; next milestone is M5 (reproducible benchmark splits and 6-strategy evaluation on BEIR/HotpotQA).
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
  - M4 implemented & hardened (ready to commit to `origin/main`, on top of `cb46486`): `src/graphrag/generation.py` (shared `GROUNDED_SYSTEM_INSTRUCTIONS`, full prompt-token accounting incl. query/delimiters/separators/reserved output, explicit `token_count_source` so only `"model_tokenizer"` sets `is_exact_token_count=True`, missing/dropped required bridge verification, delimiter escaping defense-in-depth, strict JSON type validation in `OpenAICompatibleGenerator` with secret-safe errors, `validate_generation_response()`), `src/graphrag/pipeline.py` (post-prune evidence revalidation against surviving context chunks only, response type validation before field access, skips generator on retrieval/context/post-prune abstention), `tests/test_m4_generation.py` (added regressions for post-prune unrelated-chunk abstention, long-query budget rejection, missing bridge integrity, `None` generator response, mocked HTTP malformed/timeout/transport errors, and delimiter escaping). Optional FastAPI deferred; zero new dependencies.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.40 GB available at M0 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M5 reproducible shared corpus and benchmark splits (BEIR + HotpotQA prioritized; pilot ~50–100 then ~500–1,000 questions) comparing B1–B6 (after M4 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free `MockGroundedGenerator` default (optional remote adapter requires explicit env config & approval); FastAPI deferred; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search initially; `NetworkX MultiDiGraph` with checksummed JSON persistence (no pickle); BEIR + HotpotQA prioritized (2WikiMultiHopQA optional).
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `48 passed, 1 deselected in 1.69s`.
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 48 deselected, 1 warning in 12.78s`.
  - `uv lock --check` → `Resolved 48 packages in 5ms`.
  - End-to-end M4 pipeline check (cached MiniLM + mock generator, `HF_HUB_OFFLINE=1`):
    - `exact` (`bm25`): `ret_ms=2.87`, `gen_ms=0.14`, `cit=3`, `abstained=False`.
    - `semantic` (`dense`): `ret_ms=18.00`, `gen_ms=0.19`, `cit=5`, `abstained=False`.
    - `multi_hop` (`graph`): `ret_ms=1.83`, `gen_ms=0.08`, `cit=3`, `abstained=False`.
    - `unanswerable` (`dense->bm25->graph`): `ret_ms=19.09`, `gen_ms=0.00`, `gen_invoked=False`, `abstained=True`.
  - 6-strategy fixture eval (warm, `HF_HUB_OFFLINE=1`, cold model load `8,664.8 ms` excluded):
    - Base (4 docs, 7 chunks, 4 queries): `adaptive` `1.000` recall (`3/3`), `3/3` initial-route success, `0/3` false abstentions, `1/1` unanswerable abstained (`Q4` escalated `dense->bm25->graph`, score `0.531`), `0` budget overruns, `1.50` avg ops (vs `3.00` always-on), `5.96 ms` median (vs `7.21 ms` always-on, `9.89 ms` dense, `7.42 ms` hybrid_rrf).
    - Multi-hop (5 docs, 5 chunks, 5 queries): `adaptive` `1.000` recall (`4/4`), `4/4` initial-route success, `0/4` false abstentions, `1/1` unanswerable abstained (`MH5` escalated `graph->bm25->dense`, score `0.550`), `0` budget overruns, `1.40` avg ops (vs `3.00` always-on), `1.37 ms` median (vs `12.27 ms` always-on).
- Risks: Evidence scores are uncalibrated heuristic proxies (must tune thresholds only on validation split in M5); synthetic fixtures are too small for general retrieval superiority claims; contradiction detection is rule-based (covers functional graph conflicts and opposing status keywords around exact IDs, not general NLI); `max_time_ms` is cooperative; harmless `transformers` `UserWarning`; plus prior risks (router misclassification, tail latency, dataset leakage, future API expense).
