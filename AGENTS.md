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
  - M6 implemented (ready to commit to `origin/main`): `src/graphrag/graph.py` (configurable `extraction_mode` keeping `"strict_rules"` default unchanged; `"extended_rules"` adds scientific & encyclopedic explicit patterns; optional `include_associative_mentions` adds weak title->entity `MENTIONS` links tagged `edge_kind="associative"` distinct from `edge_kind="explicit"`), `benchmarks/m6_ablations.py` (graph extraction comparison + A0–A8 ablations + paired 2,000-resample bootstrap 95% CIs), `tests/test_m6_ablations.py`. Optional reranker and ML router deferred per failure analysis.
- Environment: Windows AMD64, 16 logical CPUs, 15.69 GB total RAM (~4.76 GB available at M5 check), `C:` ~244.6 GB free, `D:` ~254.9 GB free, Python 3.12.13 (`.venv`), SQLite 3.50.4 (FTS5), `networkx==3.7`, `numpy==2.5.5`, `beautifulsoup4==4.15.0`, `torch==2.16.0+cpu` (`pytorch-cpu` index in `pyproject.toml`), `transformers==5.27.1`, `pytest==8.4.2`, Git 2.49.0.windows.1, `uv`, `gh` logged in as `thenithin342`.
- Next: M7 final documentation, clean-install verification from scratch, and evidence-backed resume bullets (after M6 review).
- Decisions locked: Python 3.12 via `uv` (`uv.lock` verified via `uv lock --check`); API-free `MockGroundedGenerator` default; FastAPI deferred; CPU-only (`torch==2.16.0+cpu`); `transformers` mean-pooling embedder pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; NumPy exact vector search; `NetworkX MultiDiGraph` checksummed JSON persistence; explicit vs associative graph edges strictly separated.
- Tests/benchmarks:
  - Offline suite (`.venv`, no `PYTHONPATH`): `.venv\Scripts\python.exe -m pytest -v` → `56 passed, 1 deselected in 12.96s` (concurrent with ablations).
  - Real CPU integration test (`HF_HUB_OFFLINE=1`): `1 passed, 56 deselected, 1 warning in 22.11s`.
  - `uv lock --check` → `Resolved 48 packages in 20ms`.
  - M6 Graph Extraction Comparison (prior M5 splits were already inspected; not blind):
    - SciFact (900 docs, 210 q): `strict_rules` `12n/6e` (`0.5%` link, R@5 `0.000`) → `extended_explicit` `1,151n/608e` (`55.7%` link, R@5 `0.029`, `9.9 s`) → `extended_with_mentions` `1,582n/1,069e` (`608` explicit + `461` assoc, `71.9%` link, R@5 `0.029`).
    - HotpotQA (~800 docs, 56 q): `strict_rules` `6n/3e` (`1.8%` link, R@5 `0.000`) → `extended_explicit` `61n/31e` (`7.1%` link, R@5 `0.000`) → `extended_with_mentions` `4,696n/6,222e` (`31` explicit + `6,191` assoc, `100.0%` link, R@5 **`0.473`**, `3.4 s`, `466.0 MiB` RSS).
  - M6 A0–A8 Ablations (`artifacts/m6_scifact_ablation_strict`, `artifacts/m6_hotpot_ablation_ext`, paired bootstrap 95% CIs vs `A0`):
    - SciFact (`n=210`, `strict_rules`): removing fallback `A2` (`ΔR@5 = -0.0712 [-0.1152, -0.0281]`) and dense `A5` (`ΔR@5 = -0.0617 [-0.1043, -0.0202]`) significantly hurt recall; removing BM25 `A4` (`ΔR@5 = -0.0345 [-0.0714, +0.0024]`) trended negative; removing graph `A3` tied recall (`0.0000`) with significantly fewer ops (`ΔOps = -0.0524 [-0.0857, -0.0238]`); `A1` fixed `hybrid_rrf` tied recall (`0.0000`) with slightly more ops (`+0.0667 [+0.0333, +0.1000]`).
    - HotpotQA (`n=56`, `extended_with_mentions`): removing dense `A5` significantly hurt recall (`ΔR@5 = -0.1071 [-0.1875, -0.0268]`); `A1` fixed `hybrid_rrf` had no significant recall gain (`+0.0089 [-0.0536, +0.0804]`) at nearly 2× ops (`ΔOps = +0.9464 [+0.8750, +1.0000]`); removing graph `A3` slightly (inconclusively) raised recall (`+0.0179 [-0.0179, +0.0536]`) because associative `MENTIONS` links sometimes caused premature sufficiency stop before dense escalation.
- Risks: Associative `MENTIONS` edges are NOT factual semantic relations and can satisfy sufficiency prematurely on HotpotQA (`A3` vs `A0`); rule-based scientific extraction improved link rate (`0.5% -> 55.7%`) but standalone SciFact recall remained low (`0.029`); SciFact/HotpotQA splits were already inspected in M5 (not blind); full 5,183-doc SciFact corpus and optional ML router remain deferred.
