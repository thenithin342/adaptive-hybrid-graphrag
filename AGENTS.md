# AGENTS.md — Adaptive Hybrid GraphRAG Engine

## Read first
- PLAN.md is the source of truth for requirements, milestones and acceptance criteria.
- Adaptive_Hybrid_GraphRAG_Technical_Reference.docx explains the research motivations, architecture, alternatives, metrics and interview questions.
- Current status: M0–M6 implemented and verified; next milestone is M7 (final docs, clean-install verification, optional UI, resume claims from measured results).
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
  - M5 implemented & methodologically hardened, committed and pushed to `origin/main` (`f65dac1`: `fix: ensure fair benchmark evaluation and corpus cache reproducibility`).
  - M6 implemented & audited (`1f075a8`, plus pure-fallback `A2` & manifest fix `9a67344`): `src/graphrag/config.py` (`allow_escalation: bool = True`), `src/graphrag/engine.py` (clean `fallback_disabled` stop without truncating initial `hybrid_rrf`), `src/graphrag/evidence.py` (associative `MENTIONS` edges excluded from proving factual multi-hop chain connectivity), `src/graphrag/graph.py` (`strict_rules` default; `extended_rules` + optional `include_associative_mentions` explicitly experimental), `benchmarks/m6_ablations.py` (clarified A0–A8 descriptions + `ablation_manifest.json`), `tests/test_m6_ablations.py`.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.76 GB available at M5 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M7 final documentation, clean-install verification from scratch, and evidence-backed resume bullets (after final M6 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free `MockGroundedGenerator` default; FastAPI deferred; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search; `NetworkX MultiDiGraph` checksummed JSON persistence; `strict_rules` default (`extended_with_mentions` experimental only); explicit vs associative edges strictly separated.
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `57 passed, 1 deselected in 4.66s`.
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 57 deselected, 1 warning in 18.68s`.
  - `uv lock --check` → `Resolved 48 packages in 5ms`.
  - Clean-state M6v2 Ablations (commit `9a67344`, `dirty_worktree=False`; historical `artifacts/m6_*` preserved as one-op-limit A2 artifacts; prior M5 splits were already inspected, not blind):
    - `artifacts/m6v2_scifact_ablation_strict` (`n=210`, `strict_rules`): `A0` R@5 `0.8794`/ops `1.98`; pure `A2` (`allow_escalation=False`) R@5 `0.8737` (`ΔR@5 = -0.0057 [-0.0219, +0.0095]`, ops `1.88`, `ΔOps = -0.0952 [-0.1524, -0.0429]`, F-Abs `0.0524`); `A5` no dense (`0.8178`, `-0.0617` sig. loss); `A4` no BM25 (`0.8449`, `-0.0345`); `A3` no graph retriever (`0.8794`, ops `1.92`); `A1` fixed `hybrid_rrf` w/ fallback (`0.8794`, ops `2.04`); `A6` abstention off (`0.8794`, F-Abs `0.0000`, Acc-Miss `0.1429`). Note: historical `m6_*` A2 (`0.8083`, `-0.0712`) was a 1-op-limit artifact truncating `hybrid_rrf`.
    - `artifacts/m6v2_hotpot_ablation_ext` (`n=56`, `extended_with_mentions`): `A0` R@5 `0.8036`/ops `1.05`; pure `A2` R@5 `0.8036` (`ΔR@5 = 0.0000 [0.0, 0.0]`, ops `1.04`, F-Abs `0.0179`); `A5` no dense (`0.6964`, `-0.1071` sig. loss); `A1` fixed `hybrid_rrf` w/ fallback (`0.8125`, ops `2.00`); `A3` no graph retriever slightly higher (`0.8214`, All-Ev `0.6786`).
- Risks: Sampled corpora (not full 5,183-doc SciFact or standard leaderboard splits); splits were already inspected in M5 (not blind); associative `MENTIONS` edges are NOT factual semantic relations and can satisfy sufficiency prematurely on HotpotQA (`A3` vs `A0`); optional ML router/reranker deferred.
