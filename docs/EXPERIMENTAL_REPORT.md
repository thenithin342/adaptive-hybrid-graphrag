# Experimental Report — Adaptive Hybrid GraphRAG Engine

All numbers below come directly from verified, committed experiment runs summarized under [docs/results/](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/docs/results/). Historical confounded runs (`m5_*`, `m6_*` one-op-limit A2) are excluded from primary conclusions and preserved only in ignored `artifacts/`.

## 1. Evaluation Methodology & Dataset Settings

- **Hardware:** Windows 11 AMD64, 16 logical CPUs, 15.69 GB RAM, CPU-only PyTorch (`2.16.0+cpu`), pinned `sentence-transformers/all-MiniLM-L6-v2` (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`).
- **Datasets & honest setting labels:**
  - **BEIR SciFact (`m5v2_scifact_stagec`, `m6v2_scifact_ablation_strict`):** `210` test queries over `900` abstracts (`2,210` chunks). Setting: **`gold_conditioned_sampled_corpus`** (NOT the full 5,183-doc SciFact leaderboard). Note: historical `m5_scifact_pilot` (50 q) and `m5_scifact_stagec` (210 q) overlap by 43 queries.
  - **HotpotQA `dev_distractor` (`m5v2_hotpot_pilot`, `m6v2_hotpot_ablation_ext`):** `80` sampled examples (`56` test queries, `800` paragraphs, `969` chunks). Setting: **`pooled_sampled_distractor_corpus`** (NOT question-specific distractor evaluation or full-Wikipedia open-domain retrieval).
  - **Technical supplemental (`m5v2_tech_supplemental`):** `6` synthetic queries (exact IDs, paraphrase, multi-hop, partial, unanswerable).
  - **End-to-end RAG (M6.5):** Fresh held-out HotpotQA queries excluding all M5/M6 pilot IDs.
- **Fairness & leakage controls:** Gold answers, supporting facts, and qrels are never ingested into corpus indexes, routing, or generation prompts. All 6 strategies share identical `EvidenceChecker` policies for abstention comparisons, strict `top_k` before expanded-context reporting, and corpus/config SHA-256 fingerprints. Splits inspected in M5 were reused in M6v2 and are therefore **not** blind evaluations.

## 2. M5v2 Retrieval Baselines (B1–B6)

### BEIR SciFact (`n=210`, `top_k=5`, `strict_rules`, peak RSS `460.1 MiB`, disk `9.53 MiB`)

| Strategy | Recall@5 | MRR@5 | nDCG@5 | All-Ev | Supp-Doc-F1 | Med ms | P95 ms | Avg Ops | Esc | F-Abs | Acc-Miss-Ev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.818 | 0.755 | 0.762 | 0.790 | 0.411 | 8.38 | 39.22 | 1.00 | 0.00 | 0.043 | 0.191 |
| `dense` | 0.845 | 0.787 | 0.793 | 0.819 | 0.420 | 20.77 | 35.70 | 1.00 | 0.00 | 0.076 | 0.143 |
| `hybrid_rrf` | **0.883** | **0.819** | **0.827** | **0.867** | **0.436** | 32.69 | 75.16 | 2.00 | 0.00 | 0.043 | 0.114 |
| `graph` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.18 | 0.46 | 1.00 | 0.00 | 1.000 | 0.000 |
| `always_on` | 0.879 | 0.811 | 0.819 | 0.857 | 0.429 | 32.53 | 72.95 | 3.00 | 0.00 | 0.043 | 0.119 |
| `adaptive` | 0.879 | 0.813 | 0.821 | 0.857 | 0.431 | 27.74 | 69.12 | 1.98 | 0.05 | 0.043 | 0.119 |

### HotpotQA `dev_distractor` (`n=56`, `top_k=5`, `strict_rules`, peak RSS `446.9 MiB`, disk `3.78 MiB`)

| Strategy | Recall@5 | MRR@5 | nDCG@5 | All-Ev | Supp-Doc-F1 | Med ms | P95 ms | Avg Ops | Esc | F-Abs | Acc-Miss-Ev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.714 | 0.884 | 0.701 | 0.429 | 0.409 | 3.97 | 8.17 | 1.00 | 0.00 | 0.000 | 0.571 |
| `dense` | 0.812 | 0.887 | 0.774 | 0.661 | 0.473 | 9.68 | 14.56 | 1.00 | 0.00 | 0.000 | 0.339 |
| `hybrid_rrf` | 0.804 | **0.908** | 0.776 | 0.625 | 0.463 | 14.62 | 20.40 | 2.00 | 0.00 | 0.000 | 0.375 |
| `graph` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.31 | 0.73 | 1.00 | 0.00 | 1.000 | 0.000 |
| `always_on` | 0.812 | 0.906 | **0.778** | 0.643 | 0.471 | 14.23 | 24.76 | 3.00 | 0.00 | 0.000 | 0.357 |
| `adaptive` | **0.821** | 0.879 | 0.774 | **0.679** | **0.477** | 10.29 | 18.97 | **1.14** | 0.02 | 0.000 | **0.321** |

*Takeaway:* On SciFact, fixed `hybrid_rrf` slightly leads `adaptive` (R@5 `0.883` vs `0.879`). On HotpotQA retrieval, `adaptive` used `1.14` avg ops vs `3.00` (`always_on`) and `2.00` (`hybrid_rrf`), lowering median latency (`10.29 ms` vs `14.62 ms`). Standalone `strict_rules` graph achieved **`0.000` recall** on both public datasets.

### Technical Supplemental (`n=6`, `top_k=3`, synthetic)

`bm25`, `dense`, `hybrid_rrf`, `always_on`, and `adaptive` all achieved `Recall@3 = 1.000`; `adaptive` achieved lower `avg_ops` (`1.33`) and higher `Supp-Doc-F1` (`0.708`) than `dense`/`hybrid_rrf`/`always_on` (`0.583`). All strategies showed `F-Acc = 0.500` on unanswerable/partial cases (heuristic sufficiency limit).

## 3. M6v2 Graph Extraction Comparison & A0–A8 Ablations

Clean-state commit `9a67344` (`dirty_worktree=False`), `2,000` paired bootstrap resamples (`seed=42`, `alpha=0.05`). Note: historical `m6_*` A2 was confounded by `max_retrieval_ops=1` (truncating initial `hybrid_rrf`); **M6v2 A2 uses dedicated `allow_escalation=False`.**

### Graph Extraction Coverage (Explicit vs Associative Edges)

| Dataset | Mode | Nodes | Explicit Edges | Associative `MENTIONS` | Query Link Rate | Standalone Graph R@5 |
|---|---|---:|---:|---:|---:|---:|
| SciFact (900 docs) | `strict_rules` (default) | 12 | 6 | 0 | 0.005 | 0.000 |
| SciFact (900 docs) | `extended_explicit` | 1,151 | 608 | 0 | 0.557 | 0.029 |
| SciFact (900 docs) | `extended_with_mentions` | 1,582 | 608 | 461 | 0.719 | 0.029 |
| HotpotQA (800 docs) | `strict_rules` (default) | 6 | 3 | 0 | 0.018 | 0.000 |
| HotpotQA (800 docs) | `extended_explicit` | 61 | 31 | 0 | 0.071 | 0.000 |
| HotpotQA (800 docs) | `extended_with_mentions` | 4,696 | 31 | 6,191 | 1.000 | **0.473** |

*Critical caveat:* Associative `MENTIONS` edges are entity co-occurrences, **not** factual semantic relations. They are excluded from proving multi-hop chain completeness in `EvidenceChecker`.

### Key Ablations vs A0 (`Δ` with 95% Bootstrap CI)

**SciFact (`n=210`, `strict_rules`):**
- `A0` (full adaptive): R@5 `0.8794`, ops `1.98`, med `28.39 ms`, F-Abs `0.0429`.
- `A1` (fixed initial `hybrid_rrf`, fallback on): `ΔR@5 = 0.0000 [-0.0143, +0.0143]`, `ΔOps = +0.0667 [+0.0333, +0.1000]`.
- `A2` (pure fallback off, `allow_escalation=False`): `ΔR@5 = -0.0057 [-0.0219, +0.0095]`, `ΔOps = -0.0952 [-0.1524, -0.0429]`, F-Abs `0.0524`.
- `A3` (no graph retriever): `ΔR@5 = 0.0000 [0.0, 0.0]`, `ΔOps = -0.0524 [-0.0857, -0.0238]`.
- `A4` (no BM25): `ΔR@5 = -0.0345 [-0.0714, +0.0024]`, F-Abs `0.0762`.
- `A5` (no dense — **largest significant drop**): `ΔR@5 = -0.0617 [-0.1043, -0.0202]`, `ΔAll-Ev = -0.0667`.
- `A6` (abstention disabled): `ΔR@5 = 0.0000`, F-Abs `0.0000`, Acc-Miss-Ev `0.1429` (vs `0.1190`).

**HotpotQA (`n=56`, experimental `extended_with_mentions`):**
- `A0` (full adaptive): R@5 `0.8036`, ops `1.05`, med `73.10 ms`.
- `A1` (fixed initial `hybrid_rrf`, fallback on): R@5 `0.8125` (`Δ = +0.0089 [-0.0536, +0.0804]`), `ΔOps = +0.9464 [+0.8750, +1.0000]`.
- `A2` (pure fallback off): `ΔR@5 = 0.0000 [0.0, 0.0]`, F-Abs `0.0179`, `1` cooperative deadline overrun.
- `A3` (no graph retriever — **slightly higher recall**): R@5 `0.8214` (`Δ = +0.0179 [-0.0179, +0.0536]`), All-Ev `0.6786` (`+0.0357`).
- `A5` (no dense — **significant drop**): `ΔR@5 = -0.1071 [-0.1875, -0.0268]`, `ΔAll-Ev = -0.2500`.

*Negative finding:* Despite raising standalone HotpotQA graph recall from `0.000` to `0.473`, experimental `extended_with_mentions` slightly **reduced** end-to-end adaptive HotpotQA recall (`0.8036` vs `0.8214` without graph retriever) because weak `MENTIONS` links could satisfy sufficiency prematurely.

## 4. M6.5 End-to-End RAG Evaluation (Gemini + Groq + LangSmith)

- **Models:** Generation `gemini-3.5-flash-lite` (Google AI Studio; `gemini-2.5-flash` returned HTTP 404 for new keys); blinded judge `openai/gpt-oss-20b` (Groq `api.groq.com`, custom `User-Agent` to avoid Cloudflare 1010); opt-in LangSmith REST base tracing (no LangChain rewrite).
- **Billing:** `billing_status = "unverified_check_provider_dashboard"` (estimated `$0.00` from zero configured rates; never claimed as verified zero billing).
- **Historical 10-q `grounded` pilot (`m6_5_hotpot_pilot_10`):** Sentence-style answers vs short-span HotpotQA gold gave EM `0.125–0.286` / F1 `0.336–0.456`, faithfulness `0.988–1.000`, `0` API errors.
- **M6.5v2 `short_span` (`b5e122b`, `107` rows, graceful HTTP 429 stop; balanced `17` queries shared by all 6 strategies):**

| Strategy | n | Uncond EM/F1 | Cond EM/F1 | Cov | Grounded Cov | Doc R@5 | Judge Fail Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_rrf` | 17 | **0.588 / 0.700** | 0.667 / 0.794 | 0.882 | 0.765 | 0.794 | 0.118 |
| `adaptive` | 17 | 0.529 / 0.647 | 0.643 / 0.786 | 0.824 | 0.647 | 0.824 | 0.177 |
| `always_on` | 17 | 0.529 / 0.647 | 0.643 / 0.786 | 0.824 | 0.647 | 0.824 | 0.177 |
| `bm25` | 17 | 0.471 / 0.578 | 0.571 / 0.702 | 0.824 | 0.588 | 0.794 | 0.177 |
| `dense` | 17 | 0.471 / 0.549 | 0.667 / 0.778 | 0.706 | 0.529 | 0.882 | 0.177 |
| `graph` (`strict_rules`) | 17 | 0.000 / 0.000 | n/a | 0.000 | n/a | 0.000 | 0.000 |

- **Negative result:** On the balanced 17-query end-to-end subset, fixed `hybrid_rrf` outperformed `adaptive` and `always_on` on unconditional EM/F1 (`0.588/0.700` vs `0.529/0.647`). Also, `adaptive` had `17/17` generator cache hits (`17.3 ms` cached latency is **not** comparable to uncached baselines).
- **Judge failures in M6.5v2 (`15` total):** `14` Groq HTTP 400 JSON validation errors caused by `max_tokens=512` truncating reasoning output + `1` HTTP 429 triggering graceful stop.
- **Judge calibration (`m6_5_judge_calibration`):** `35/40` (`87.5%`) band agreement against author-defined synthetic rubric bands (NOT independent crowd labels). Caught `misleading_citation` and both `prompt_injection` cases; 5 disagreements logged (3 conflating false answers with `answer_relevance=0.0`, 2 stricter `partial_support` scoring).
- **Actual response inspection ([actual_response_review.json](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/tests/fixtures/actual_response_review.json)):** 6 real M6.5v2 responses reviewed manually (not independent crowd labels).
- **M6.5v3 (`01749c1`, `PENDING`):** Fixed Groq config (`max_completion_tokens=1024`, `reasoning_effort="low"`, `reasoning_format="parsed"`, `prompt_version="v2"` separating factual correctness from topical `answer_relevance`). Live smoke test passed (`faith=0.0, ans_rel=1.0, cite=0.0`). Resuming the predetermined 30-q evaluation completed `2` rows (`bm25` judged `ok` w/ `1.0` across metrics, `indep_cr=1.0` on `bm25` & `dense`, `0` Gemini calls via cache) before hitting Groq's rolling **`100 RPD`** free-tier cap again. Full 30-q M6.5v3 remains explicitly **PENDING** quota reset.

## 5. Summary of Negative & Inconclusive Findings

1. **Strict rule-based graph extraction yielded `0.000` recall** on both sampled public datasets (SciFact and HotpotQA).
2. **Adding associative `MENTIONS` edges improved standalone graph recall (`0.473`) but slightly hurt end-to-end adaptive HotpotQA recall** (`0.804` vs `0.821` without graph retriever).
3. **Adaptive routing did not beat fixed `hybrid_rrf`** on SciFact retrieval (`0.879` vs `0.883`) or on the balanced 17-query HotpotQA end-to-end subset (`0.529/0.647` vs `0.588/0.700`); its primary measured advantage was lower retrieval operations on HotpotQA (`1.14` vs `2.00–3.00`).
4. **Heuristic sufficiency (`EvidenceChecker`) is uncalibrated** and produces `accepted_missing_evidence` rates of `11.9%` (SciFact) to `35.7%` (HotpotQA) and `0.500` false acceptance on tiny technical partial/unanswerable fixtures.
5. **Groq free-tier `100 RPD` cap** prevents completing the full 30-q M6.5v3 re-judging run in one window.
