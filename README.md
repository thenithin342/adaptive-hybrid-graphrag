# Adaptive Hybrid GraphRAG Engine

Status: **M0–M7 implemented and verified** (CPU-first, API-free mock default, zero GPU or paid-billing requirements). Optional 30-query M6.5v3 re-judging run remains explicitly **pending** Groq free-tier `100 RPD` quota reset (`2` rows completed, resumable with zero extra Gemini calls).

## Problem & Motivation
Fixed RAG retrieval strategies fail on different query types or do unnecessary work:
- **BM25** excels on exact identifiers (`E-1047`, `v2.4`, `api/v1`) but misses semantic paraphrases.
- **Dense embeddings** capture paraphrases but can miss rare codes and exact terms.
- **Knowledge graphs** bridge multi-hop facts across separate documents, but rule extraction can be sparse on open-domain prose.
- **Always-on retrieval** runs every strategy on every query, increasing CPU work and latency.

This project implements a **CPU-first, budget-aware Adaptive Hybrid GraphRAG engine** that routes queries across SQLite FTS5/BM25, exact NumPy dense search (`all-MiniLM-L6-v2` on CPU), and bounded `NetworkX MultiDiGraph` traversal—escalating only when explainable evidence checks indicate insufficiency, revalidating evidence after context-token pruning, and returning validated citations or explicit abstention. The contribution is evaluated resource-aware routing, provenance integrity, and honest measurement—not a claim of inventing GraphRAG.

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Mermaid system architecture, routing/escalation flow, module map, and consistency/security contracts.
- [docs/EXPERIMENTAL_REPORT.md](docs/EXPERIMENTAL_REPORT.md) — M5v2 B1–B6 baselines, M6v2 A0–A8 ablations + paired bootstrap 95% CIs, graph coverage comparison, M6.5 end-to-end eval, and negative findings.
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — Technical deep-dive Q&A with code references and verified ATS-friendly resume bullets.
- [docs/results/](docs/results/) — Compact sanitized benchmark summaries and manifests (`15` JSON files, zero secrets, no raw datasets or large indexes).
- [PLAN.md](PLAN.md) — Requirements, milestones (M0–M7), and evaluation protocol.
- [AGENTS.md](AGENTS.md) — Engineering constraints and checkpoint handoff history.

## Repository Structure
```text
src/graphrag/
  models.py          Shared typed dataclasses and Retriever protocol
  config.py          Router, evidence, budget, context, and generation configs
  ingestion.py       TXT/MD/HTML parsing, normalization, content-aware chunk IDs
  indexes.py         SQLite FTS5/BM25 store, checksummed NumPy vectors, lazy CPU embedder
  retrieval.py       BM25Retriever, DenseRetriever, HybridRRFRetriever, RRF fusion
  graph.py           NetworkX MultiDiGraph, rule extractors, bounded GraphRetriever
  routing.py         Configurable deterministic RuleRouter
  evidence.py        Explainable EvidenceChecker & contradiction checks
  engine.py          AdaptiveRetrievalEngine (reuse, escalation, bridges, abstention)
  generation.py      Full-budget context builder, grounded/short-span prompts, citation validator
  pipeline.py        GraphRAGPipeline, shared execute_grounded_stage(), index reconciliation
  env.py             Local .env loader (names only) and secret redaction
  eval_metrics.py    EM/F1 (cond & uncond), grounded_answer_coverage, cache-separated latency
  providers.py       Gemini 3.5 Flash-Lite, blinded GroqJudge v2, thread-safe APIBudget, disk cache
  observability.py   Opt-in LangSmith REST spans (timing_mode) & OnlineEvaluator
  cli.py             Zero-dependency CLI (index, query, demo) — API-free mock default
benchmarks/
  prepare_data.py    Downloads BEIR SciFact & HotpotQA dev_distractor into ignored data/
  datasets.py        Leak-free dataset adapters
  metrics.py         Recall@K, MRR@K, nDCG@K, All-Ev, Supp-Doc-F1, latency stats
  run_eval.py        M5 B1-B6 retrieval benchmark runner
  m6_ablations.py    M6 A0-A8 ablations + paired bootstrap 95% CIs
  rag_eval.py        M6.5 resumable E2E eval (strict experiment fingerprint)
  calibrate_judge.py 14-case controlled synthetic GroqJudge calibration
  online_demo.py     Opt-in simulated demo for OnlineEvaluator + LangSmith
docs/                Architecture, experimental report, interview guide, sanitized results/
tests/               68 offline unit/regression tests + 1 real CPU MiniLM integration test
```

## Setup (Reproducible, CPU-Only)
```powershell
uv python install 3.12
uv sync --frozen --extra dev --extra embeddings
uv lock --check
```
No GPU, CUDA, API key, or paid service is required for installation, tests, or the default CLI demo. Optional API evaluation uses rotated keys loaded from a gitignored local `.env` (see [.env.example](.env.example)).

## Quickstart & CLI Demo (API-Free Default)
```powershell
# Zero-config 3-hop + unanswerable abstention demo (mock generator, no API keys)
.venv\Scripts\python.exe -m graphrag.cli demo

# Index a local TXT/Markdown/HTML corpus and query it
.venv\Scripts\python.exe -m graphrag.cli index --corpus tests/fixtures/multihop_corpus --index-dir artifacts/demo_idx
.venv\Scripts\python.exe -m graphrag.cli query --index-dir artifacts/demo_idx --question "Which division owns the system developed by Elena's team?"

# Use cached real CPU MiniLM embeddings instead of mock hash embeddings
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m graphrag.cli demo --embedder minilm

# Opt-in online observability demo (simulated_demo; defaults to offline mock unless --live)
.venv\Scripts\python.exe -m benchmarks.online_demo
```

## Tests & Benchmarks
```powershell
# Full offline suite (68 tests; no network or model download)
.venv\Scripts\python.exe -m pytest -v

# Real CPU all-MiniLM-L6-v2 integration test (pinned rev 1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m pytest -m integration -v

# Download BEIR SciFact & HotpotQA dev_distractor into ignored data/
.venv\Scripts\python.exe -m benchmarks.prepare_data --data-dir data

# M5v2 retrieval baselines (B1-B6)
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m benchmarks.run_eval --dataset beir_scifact --data-path data/scifact --split test --sample-size 300 --max-corpus-docs 900 --seed 42 --val-fraction 0.3 --top-k 5 --batch-size 32 --index-dir artifacts/indexes/scifact_stagec_900 --out-dir artifacts/m5v2_scifact_stagec
.venv\Scripts\python.exe -m benchmarks.run_eval --dataset hotpotqa --data-path data/hotpot_dev_distractor_v1.json --split test --sample-size 80 --seed 42 --val-fraction 0.3 --top-k 5 --batch-size 32 --index-dir artifacts/indexes/hotpot_pilot_80 --out-dir artifacts/m5v2_hotpot_pilot

# M6v2 ablations (A0-A8, pure allow_escalation=False A2, paired bootstrap 95% CIs)
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m benchmarks.m6_ablations --dataset beir_scifact --data-path data/scifact --split test --sample-size 300 --max-corpus-docs 900 --seed 42 --val-fraction 0.3 --top-k 5 --index-dir artifacts/indexes/scifact_stagec_900 --out-dir artifacts/m6v2_scifact_ablation_strict
.venv\Scripts\python.exe -m benchmarks.m6_ablations --dataset hotpotqa --data-path data/hotpot_dev_distractor_v1.json --split test --sample-size 80 --seed 42 --val-fraction 0.3 --top-k 5 --graph-mode extended_rules --include-mentions --index-dir artifacts/indexes/hotpot_pilot_80 --out-dir artifacts/m6v2_hotpot_ablation_ext

# M6.5 judge calibration & resumable M6.5v3 (requires local .env; reuses Gemini disk cache)
.venv\Scripts\python.exe -m benchmarks.calibrate_judge
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m benchmarks.rag_eval --predetermined-manifest artifacts/m6_5v2_hotpot_shortspan_30/manifest.json --top-k 5 --answer-style short_span --generator gemini --judge groq --judge-max-tokens 1024 --judge-reasoning-effort low --judge-reasoning-format parsed --eval-context-relevance --cr-sample-size 6 --judge-pace-s 6.5 --langsmith --max-calls 150 --max-tokens 250000 --index-dir artifacts/indexes/hotpot_m6_5v2_fresh_30 --out-dir artifacts/m6_5v3_hotpot_shortspan_30
```

## Key Measured Results (Summary)
Full tables, confidence intervals, and failure analyses live in [docs/EXPERIMENTAL_REPORT.md](docs/EXPERIMENTAL_REPORT.md).

- **SciFact retrieval (`m5v2_scifact_stagec`, `n=210`, `gold_conditioned_sampled_corpus`):** `hybrid_rrf` Recall@5 `0.883` (`2.00` ops), `adaptive` `0.879` (`1.98` ops, `27.7 ms` med), `always_on` `0.879` (`3.00` ops), `dense` `0.845`, `bm25` `0.818`, `graph` (`strict_rules`) **`0.000`**.
- **HotpotQA retrieval (`m5v2_hotpot_pilot`, `n=56`, `pooled_sampled_distractor_corpus`):** `adaptive` Recall@5 `0.821` (`1.14` ops, `10.3 ms` med), `dense` `0.812` (`1.00` ops), `always_on` `0.812` (`3.00` ops), `hybrid_rrf` `0.804` (`2.00` ops), `bm25` `0.714`, `graph` (`strict_rules`) **`0.000`**.
- **M6v2 ablations (`9a67344`, 2,000 bootstrap resamples):** Dense removal (`A5`) caused the largest significant Recall@5 drop (`-0.062` SciFact, `-0.107` HotpotQA). Pure fallback removal (`A2`, `allow_escalation=False`) cost `-0.006` SciFact (`0.000` HotpotQA). Experimental `extended_with_mentions` raised standalone HotpotQA graph recall to `0.473`, **but slightly lowered end-to-end adaptive recall** (`0.804` vs `0.821` without graph retriever).
- **M6.5v2 balanced 17-q end-to-end HotpotQA (`b5e122b`, `short_span`, Gemini + Groq):** `hybrid_rrf` uncond EM/F1 **`0.588/0.700`** > `adaptive` = `always_on` (`0.529/0.647`) > `bm25` (`0.471/0.578`) > `dense` (`0.471/0.549`) > `graph` (`0.000/0.000`). Judge calibration: `35/40` (`87.5%`) agreement on author-defined synthetic bands.
- **M6.5v3 (`01749c1`, status: `PENDING` quota reset):** Groq config fix (`max_completion_tokens=1024`, `reasoning_effort="low"`, `reasoning_format="parsed"`, `v2` rubric) passed live smoke test (`faith=0.0, ans_rel=1.0, cite=0.0`). Resumed run completed `2` rows (`bm25` judged `ok`, `indep_cr=1.0` on `bm25`/`dense`, `0` Gemini calls via cache) before hitting Groq's rolling **`100 RPD`** free-tier cap.

## Known Limitations
- **Sampled corpora & inspected splits:** SciFact runs use `900` abstracts (`gold_conditioned_sampled_corpus`, not full 5,183 docs); HotpotQA uses `pooled_sampled_distractor_corpus` (not question-specific distractors). Splits inspected in M5 were reused in M6v2.
- **Rule-based graph extraction:** `strict_rules` produces `0.000` recall on both public datasets; associative `MENTIONS` edges are co-occurrences, not factual semantic relations.
- **Heuristic sufficiency & structural citations:** `EvidenceChecker` scores are uncalibrated proxies (`11.9%–35.7%` accepted-missing-evidence). Structural citation validation does not guarantee semantic factual entailment. Prompt delimiters do not completely eliminate prompt injection.
- **Cache-separated latency & billing:** Never compare cached API latency (e.g., `adaptive` `17.3 ms` in M6.5v2) against uncached baselines. Estimated `$0.00` cost uses zero configured rates—actual billing must be verified on provider dashboards (`billing_status="unverified_check_provider_dashboard"`).
- **M6.5v3 pending:** Full 30-query re-judging awaits Groq `100 RPD` free-tier reset.
- **Optional future work:** Full-corpus SciFact run, question-specific HotpotQA mode, lightweight NER/open-IE extraction, compact CPU cross-encoder reranker, and trained router (only if larger labeled data warrants it).
