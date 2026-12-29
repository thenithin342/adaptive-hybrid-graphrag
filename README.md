# Adaptive Hybrid GraphRAG Engine

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![CPU-Only](https://img.shields.io/badge/compute-CPU--only-2ea44f)
![Tests](https://img.shields.io/badge/tests-69%20offline%20%2B%201%20CPU%20integration-brightgreen)
![SQLite FTS5](https://img.shields.io/badge/lexical-SQLite%20FTS5-003B57?logo=sqlite&logoColor=white)
![NetworkX](https://img.shields.io/badge/graph-NetworkX-1f77b4)
![Packaging](https://img.shields.io/badge/deps-uv%20locked-6E56CF)

A **CPU-first, budget-aware retrieval and grounded generation engine** that routes queries across lexical (SQLite FTS5/BM25), dense vector (`all-MiniLM-L6-v2` + exact NumPy), and bounded knowledge-graph (`NetworkX MultiDiGraph`) retrieval—escalating only when evidence checks indicate insufficiency, revalidating evidence after context-token pruning, and returning validated citations or explicit abstention.

> Runs end-to-end without a GPU, CUDA, API keys, or paid cloud services using the built-in mock generator. Optional evaluation integrates Gemini (`gemini-3.5-flash-lite`), blinded Groq RAG Triad judging (`openai/gpt-oss-20b`), and opt-in LangSmith REST tracing.

---

## Problem Statement

Fixed RAG pipelines make a brittle single-strategy trade-off:
- **Lexical (BM25)** nails exact identifiers (`E-1047`, `v2.4`, `api/v1`) but misses semantic paraphrases.
- **Dense embeddings** capture paraphrases but can miss rare codes and literal terms.
- **Knowledge graphs** bridge multi-hop facts across separate documents, but rule extraction can be sparse on open-domain prose.
- **Always-on fusion** executes every retriever on every query, wasting CPU work and latency.

## Core Contributions

- **Resource-aware adaptive retrieval:** Deterministic rule router, explainable uncalibrated evidence checker, result reuse, cooperative hop/node/edge/heap/time budgets, and dedicated `allow_escalation=False` ablation support.
- **Integrity-hardened local persistence:** Content-aware chunk IDs, `schema_version=3` checksummed numeric-only NumPy vectors (`allow_pickle=False`), SQLite FTS5/BM25, and checksummed `NetworkX MultiDiGraph` JSON reconciled against the source store.
- **Grounded generation safeguards:** Full serialized prompt token accounting, post-prune evidence revalidation before calling the generator, untrusted delimiter escaping, and structural citation validation (distinct from semantic entailment).
- **Reproducible, honest benchmarking:** Leak-free dataset loaders, six-strategy baselines, A0–A8 ablations with 2,000 paired bootstrap 95% CIs, separate conditional vs unconditional EM/F1, cache-separated latency, thread-safe retry-counting API budgets, and published negative findings.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Ingest["Ingestion & Shared Persistence"]
        DOCS["TXT / Markdown / HTML"] --> PARSE["ingestion.py<br/>Normalize, content-aware IDs,<br/>token-aware chunking"]
        PARSE --> SQL["SQLite FTS5 / BM25<br/>store.sqlite"]
        PARSE --> VEC["NumPy Exact Vectors<br/>schema_version=3, allow_pickle=False"]
        PARSE --> KG["NetworkX MultiDiGraph<br/>checksummed JSON (strict_rules)"]
    end

    subgraph Engine["Adaptive Retrieval Engine"]
        Q["User Query"] --> ROUTER["RuleRouter"]
        ROUTER --> BM25["BM25Retriever"] & DENSE["DenseRetriever"] & HYB["HybridRRFRetriever"] & GRAPH["GraphRetriever"]
        SQL -.-> BM25 & HYB
        VEC -.-> DENSE & HYB
        KG -.-> GRAPH
        BM25 & DENSE & HYB & GRAPH --> EV["EvidenceChecker<br/>Raw signals + chain completeness"]
        EV -- "Sufficient" --> FUSE["RRF Fusion<br/>Preserves raw scores & bridges"]
        EV -- "Insufficient" --> ROUTER
        EV -- "Exhausted / timed out" --> ABS["Explicit Abstention"]
    end

    subgraph Gen["Grounded Generation Pipeline"]
        FUSE --> CTX["Context Builder<br/>Full prompt token budget"]
        CTX --> PP["Post-Prune Evidence Check"]
        PP -- "Fail" --> ABS
        PP -- "Pass" --> LLM["MockGroundedGenerator (default)<br/>or Gemini 3.5 Flash-Lite (opt-in)"]
        LLM --> VAL["Response & Citation Validator"]
        VAL -- "Invalid" --> ABS
        VAL -- "Valid" --> OUT["QueryResult<br/>Answer + Citations + Trace"]
    end

    subgraph Eval["Evaluation & Observability (M6.5)"]
        OUT --> MET["eval_metrics.py<br/>Cond & Uncond EM/F1, Coverage"]
        OUT --> JDG["GroqJudge v2 (blinded)<br/>openai/gpt-oss-20b"]
        OUT --> LS["LangSmithTracer (REST opt-in)<br/>Parent + 6 child spans"]
    end
```

## Adaptive Routing & Fallback Flow

```mermaid
flowchart LR
    Q["Query"] --> ID{"Exact code /<br/>identifier?"}
    ID -- Yes --> B["BM25 (1 op)"]
    ID -- No --> MH{"Multi-hop /<br/>relation cues?"}
    MH -- Yes --> G["Graph (1 op)"]
    MH -- No --> P{"Paraphrase /<br/>question form?"}
    P -- Yes --> D["Dense (1 op)"]
    P -- No --> H["Hybrid RRF (2 ops)"]

    B & G & D & H --> CHK["EvidenceChecker<br/>(uncalibrated 0–1 heuristic)"]
    CHK -- "Sufficient" --> OK["Return Evidence + Trace"]
    CHK -- "Insufficient" --> ESC{"allow_escalation<br/>& budget left?"}
    ESC -- No --> STOP["Abstain<br/>(fallback_disabled /<br/>max_retrieval_ops / timed_out)"]
    ESC -- Yes --> NEXT["Run next unused strategy<br/>& fuse with RRF"]
    NEXT --> CHK
```

---

## Measured Benchmark Results

All numbers come from sanitized summaries in [docs/results/](docs/results/). See [docs/EXPERIMENTAL_REPORT.md](docs/EXPERIMENTAL_REPORT.md) for full methodology, bootstrap CIs, and failure analysis.

### 1. Retrieval Baselines (`top_k=5`, `strict_rules`)

| Strategy | SciFact R@5 (`n=210`) | SciFact Ops | SciFact Med ms | HotpotQA R@5 (`n=56`) | HotpotQA Ops | HotpotQA Med ms |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.818 | 1.00 | 8.38 | 0.714 | 1.00 | 3.97 |
| `dense` | 0.845 | 1.00 | 20.77 | 0.812 | 1.00 | 9.68 |
| `hybrid_rrf` | **0.883** | 2.00 | 32.69 | 0.804 | 2.00 | 14.62 |
| `graph` (`strict_rules`) | 0.000 | 1.00 | 0.18 | 0.000 | 1.00 | 0.31 |
| `always_on` | 0.879 | 3.00 | 32.53 | 0.812 | 3.00 | 14.23 |
| `adaptive` | 0.879 | **1.98** | **27.74** | **0.821** | **1.14** | **10.29** |

*Dataset settings:* SciFact uses `gold_conditioned_sampled_corpus` (900 abstracts, not full 5,183 docs). HotpotQA uses `pooled_sampled_distractor_corpus` (800 paragraphs, not question-specific distractors).

```mermaid
xychart-beta
    title "Retrieval Recall@5 (Sampled Public Corpora)"
    x-axis ["BM25", "Dense", "Hybrid RRF", "Graph", "Always-On", "Adaptive"]
    y-axis "Recall@5" 0 --> 1
    bar [0.818, 0.845, 0.883, 0.000, 0.879, 0.879]
    bar [0.714, 0.812, 0.804, 0.000, 0.812, 0.821]
```
*Series 1: BEIR SciFact (`n=210`). Series 2: HotpotQA (`n=56`).*

### 2. M6v2 Ablations & Graph Coverage (`2,000` paired bootstrap resamples)

- **Dense retrieval (`A5`)** drove the largest significant Recall@5 contribution: removing it dropped SciFact by **`-0.0617 [-0.1043, -0.0202]`** and HotpotQA by **`-0.1071 [-0.1875, -0.0268]`**.
- **Pure fallback removal (`A2`, `allow_escalation=False`)** caused `-0.0057 [-0.0219, +0.0095]` on SciFact and `0.0000` on HotpotQA.
- **Graph extraction trade-off (negative finding):** Switching HotpotQA from `strict_rules` to experimental `extended_with_mentions` raised standalone graph Recall@5 from `0.000` to `0.473`, **but slightly lowered end-to-end adaptive Recall@5** (`0.8036` vs `0.8214` without graph retriever, `A3`), because co-occurrence `MENTIONS` links could satisfy sufficiency prematurely.

### 3. End-to-End RAG Evaluation (M6.5 — Gemini + Blinded Groq Judge)

Completed benchmark records and successfully judged records are tracked separately:

| Run | Mode | Completed Records | Judged `ok` | Abstained | Judge Failed | Status |
|---|---|---:|---:|---:|---:|---|
| `m6_5_hotpot_pilot_10` | `grounded` (10 q) | 60 | 34 | 26 | 0 | Historical pilot |
| `m6_5v2_hotpot_shortspan_30` | `short_span` (30 q req.) | 107 | 58 | 34 | 15* | Stopped cleanly (429) |
| `m6_5v3_hotpot_shortspan_30` | `short_span` + v2 judge | 2 | 1 | 0 | 1 | **Pending** Groq 100 RPD |

*\*M6.5v2 judge failures: `14` Groq HTTP 400 JSON truncations (`max_tokens=512`) + `1` HTTP 429. Resolved in `01749c1` (`max_completion_tokens=1024`, `reasoning_effort="low"`, `reasoning_format="parsed"`, `v2` rubric; verified live: `faith=0.0, ans_rel=1.0, cite=0.0`).*

**Balanced 17-query common subset (`m6_5v2_hotpot_shortspan_30`, shared by all 6 strategies):**

| Strategy | Uncond EM | Uncond F1 | Cond EM | Cond F1 | Coverage | Grounded Cov | Doc R@5 | Judge Fail Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_rrf` | **0.588** | **0.700** | 0.667 | 0.794 | 0.882 | 0.765 | 0.794 | 0.118 |
| `adaptive` | 0.529 | 0.647 | 0.643 | 0.786 | 0.824 | 0.647 | 0.824 | 0.177 |
| `always_on` | 0.529 | 0.647 | 0.643 | 0.786 | 0.824 | 0.647 | 0.824 | 0.177 |
| `bm25` | 0.471 | 0.578 | 0.571 | 0.702 | 0.824 | 0.588 | 0.794 | 0.177 |
| `dense` | 0.471 | 0.549 | 0.667 | 0.778 | 0.706 | 0.529 | 0.882 | 0.177 |
| `graph` (`strict_rules`) | 0.000 | 0.000 | n/a | n/a | 0.000 | n/a | 0.000 | 0.000 |

- **Negative finding:** On this 17-query balanced end-to-end subset, fixed `hybrid_rrf` outperformed both `adaptive` and `always_on` on unconditional EM/F1 (`0.588/0.700` vs `0.529/0.647`).
- **Cache-separation note:** `adaptive` hit `DiskResponseCache` on `17/17` generation calls (`17.3 ms` cached latency is **not** comparable to uncached baselines).
- **Judge calibration:** `35/40` (`87.5%`) band agreement on author-defined synthetic rubric bands (`m6_5_judge_calibration`), not independent crowd annotations.

---

## Technology Stack

- **Runtime:** Python 3.12 (`uv` + locked `uv.lock`, CPU-only `torch==2.16.0+cpu`)
- **Retrieval:** SQLite FTS5/BM25, `transformers` (`sentence-transformers/all-MiniLM-L6-v2` pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), exact NumPy search, `NetworkX`
- **Parsing & Testing:** BeautifulSoup4, `pytest` (69 offline tests + 1 real CPU integration test)
- **Optional Free-Tier Eval/Tracing:** Google AI Studio Gemini, Groq (`api.groq.com`), LangSmith REST API (no LangChain rewrite; disabled by default)

---

## Setup & CLI Demo

### Reproducible Installation (CPU-Only)
```powershell
uv python install 3.12
uv sync --frozen --extra dev --extra embeddings
uv lock --check
```

### API-Free CLI Demonstrations
```powershell
# Zero-config 3-hop + unanswerable abstention demo (human-readable)
.venv\Scripts\python.exe -m graphrag.cli demo

# Same demo returning a valid JSON array
.venv\Scripts\python.exe -m graphrag.cli demo --json

# Index a local TXT/Markdown/HTML corpus and ask a question
.venv\Scripts\python.exe -m graphrag.cli index --corpus tests/fixtures/multihop_corpus --index-dir artifacts/demo_idx
.venv\Scripts\python.exe -m graphrag.cli query --index-dir artifacts/demo_idx --question "Which division owns the system developed by Elena's team?"

# Optional live Gemini query with explicit API budget (reads GEMINI_API_KEY from local .env)
.venv\Scripts\python.exe -m graphrag.cli query --index-dir artifacts/demo_idx --question "Which division owns the system developed by Elena's team?" --provider gemini --max-calls 3 --max-tokens 4096
```

### Tests & Benchmark Reproduction
```powershell
# Offline suite (69 tests; no network or model downloads)
.venv\Scripts\python.exe -m pytest -v

# Real CPU MiniLM integration test (offline once cached)
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m pytest -m integration -v

# Download datasets into ignored data/ and run M5v2 / M6v2
.venv\Scripts\python.exe -m benchmarks.prepare_data --data-dir data
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m benchmarks.run_eval --dataset beir_scifact --data-path data/scifact --split test --sample-size 300 --max-corpus-docs 900 --seed 42 --val-fraction 0.3 --top-k 5 --batch-size 32 --index-dir artifacts/indexes/scifact_stagec_900 --out-dir artifacts/m5v2_scifact_stagec
.venv\Scripts\python.exe -m benchmarks.m6_ablations --dataset beir_scifact --data-path data/scifact --split test --sample-size 300 --max-corpus-docs 900 --seed 42 --val-fraction 0.3 --top-k 5 --index-dir artifacts/indexes/scifact_stagec_900 --out-dir artifacts/m6v2_scifact_ablation_strict

# Resume M6.5v3 once Groq 100 RPD quota resets (reuses Gemini disk cache; 0 extra gen calls)
$env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m benchmarks.rag_eval --predetermined-manifest artifacts/m6_5v2_hotpot_shortspan_30/manifest.json --top-k 5 --answer-style short_span --generator gemini --judge groq --judge-max-tokens 1024 --judge-reasoning-effort low --judge-reasoning-format parsed --eval-context-relevance --cr-sample-size 6 --judge-pace-s 6.5 --langsmith --max-calls 150 --max-tokens 250000 --index-dir artifacts/indexes/hotpot_m6_5v2_fresh_30 --out-dir artifacts/m6_5v3_hotpot_shortspan_30
```

---

## Repository Structure

```text
src/graphrag/        Core engine: ingestion, indexes, graph, routing, evidence,
                     generation, pipeline, providers, observability, cli
benchmarks/          Leak-free dataset adapters, M5/M6/M6.5 runners, calibration, online demo
docs/
  ARCHITECTURE.md    Full system & pipeline design, module map, contracts
  EXPERIMENTAL_REPORT.md  Complete baseline, ablation, and M6.5 experimental report
  INTERVIEW_GUIDE.md Deep-dive technical Q&A & verified resume bullets
  results/           15 sanitized JSON summaries & manifests (zero secrets)
tests/               69 offline unit/regression tests + 1 CPU integration test
PLAN.md              PRD, milestones (M0–M7), evaluation protocol
AGENTS.md            Constraints & verified checkpoint handoff log
```

---

## Limitations

- **Sampled corpora & reused splits:** Benchmarks use sampled SciFact (900 docs) and pooled HotpotQA (800 paragraphs), not full leaderboard settings; splits inspected in M5 were reused in M6v2.
- **Rule-based graph extraction:** `strict_rules` achieved `0.000` recall on both sampled public datasets; associative `MENTIONS` links are co-occurrences, not factual relations.
- **Heuristic sufficiency & structural citations:** `EvidenceChecker` scores are uncalibrated proxies (`11.9%–35.7%` accepted-missing-evidence). Structural citation validation does not guarantee semantic factual entailment. Delimiter escaping does not eliminate prompt injection.
- **Billing & quotas:** Estimated `$0.00` cost uses zero configured rates (`billing_status="unverified_check_provider_dashboard"`); verify actual charges on provider dashboards. Full 30-query M6.5v3 re-judging awaits Groq `100 RPD` free-tier reset.
- **Deferred extensions:** Full-corpus SciFact, question-specific HotpotQA distractor mode, lightweight NER/open-IE extraction, compact CPU reranker, and trained routing.
