# Interview Preparation Guide & Resume Bullets

Grounded directly in repository code and measured artifacts. Every claim links to an actual module or verified summary in [docs/results/](results/).

## 1. Core Narrative (60-Second Pitch)
- **Problem:** Fixed RAG retrieval fails on one of three query classes: BM25 misses paraphrases, dense embeddings miss exact error codes, and both miss multi-hop evidence across documents—while running all retrievers on every query wastes CPU work.
- **Approach:** Built a CPU-first, budget-aware Adaptive Hybrid GraphRAG engine in Python 3.12 combining SQLite FTS5/BM25, exact NumPy dense search (`all-MiniLM-L6-v2` on CPU), and bounded `NetworkX MultiDiGraph` traversal behind a deterministic rule router, explainable evidence checker, escalation loop, post-prune revalidation, citation validation, and optional Gemini/Groq/LangSmith evaluation.
- **Honest result:** On controlled multi-hop fixtures it retrieves all 3 hops with provenance and abstains cleanly; on sampled public benchmarks (`SciFact`, `HotpotQA`), dense retrieval is the single strongest component (removing it drops Recall@5 by `-0.062` / `-0.107` significantly), adaptive routing cuts HotpotQA retrieval ops (`1.14` vs `2.00–3.00`), strict rule-based graph extraction gets `0.000` recall, and fixed `hybrid_rrf` slightly edges adaptive on balanced 17-q end-to-end HotpotQA EM/F1 (`0.588/0.700` vs `0.529/0.647`).

## 2. Technical Deep-Dive Questions & Code References

1. **Why not just run hybrid retrieval or always-on every time?**
   - Compare `avg_ops` & latency: on HotpotQA retrieval (`m5v2_hotpot_pilot`), `adaptive` used `1.14` ops (`10.29 ms` median) vs `2.00` (`hybrid_rrf`, `14.62 ms`) and `3.00` (`always_on`, `14.23 ms`) with comparable recall (`0.821` vs `0.804`/`0.812`). On SciFact (`m5v2_scifact_stagec`), most queries routed to `hybrid_rrf`, narrowing the savings (`1.98` vs `2.00`). Ref: [routing.py](../src/graphrag/routing.py), [engine.py](../src/graphrag/engine.py).
2. **What bug did you find with RRF scores in evidence checking?**
   - With `k=60`, even a rank-1 consensus across 3 retrievers has max RRF score `3/61 ≈ 0.049`, far below a `0.62` sufficiency threshold. Fixed by keeping RRF strictly for *ranking* while preserving original raw scores (`<name>:rank=<r>:raw=<score>`) and graph reasoning paths (`->[` / `<-[`) through fusion for `EvidenceChecker`. Ref: [retrieval.py](../src/graphrag/retrieval.py), [evidence.py](../src/graphrag/evidence.py).
3. **How do you prevent runaway graph traversal or slow entity linking?**
   - Replaced linear regex surface-form scans with query-driven token/surface lookup (reducing 5,000-entity end-to-end latency from `500 ms` timeout to `0.91 ms` median). Traversal uses cooperative hop, expanded-node, edge, heap, and deadline checks (reduced 5,000-edge central-node traversal from `91.42 ms` / `5,000` edges to `3.27 ms` / `250` edges under a `5 ms` budget). Documented as cooperative, not hard real-time. Ref: [graph.py](../src/graphrag/graph.py).
4. **How do you guarantee SQLite, vector index, and graph stay consistent?**
   - Content-aware chunk IDs (`<doc_id>:<index>:<hash8>`) + `doc_version` tracking. Vector index uses `schema_version=3`: numeric-only `vectors.npz` (`allow_pickle=False`) plus `manifest_sha256` binding ordered `chunk_ids`, `doc_ids`, model/revision/dim, and `embeddings_sha256`. Updates stage & validate embeddings before mutating either store. `KnowledgeGraph.reconcile_with_store()` drops missing/version-mismatched provenance while keeping valid multi-source edges. Ref: [indexes.py](../src/graphrag/indexes.py), [pipeline.py](../src/graphrag/pipeline.py).
5. **What prevents context truncation bugs and hallucinated citations?**
   - `build_context_package()` accounts for the *entire* serialized prompt (system instructions, query, delimiters, chunk headers, reserved output tokens). `execute_grounded_stage()` **revalidates evidence sufficiency against only the surviving post-prune chunks** before invoking the generator. `validate_citations()` checks structural existence and provenance mapping—explicitly distinguished from semantic factual entailment. Ref: [generation.py](../src/graphrag/generation.py), [pipeline.py](../src/graphrag/pipeline.py).
6. **Why did you separate conditional vs unconditional EM/F1 and rename `overall_task_success_rate`?**
   - Counting abstained/failed calls as `0.0` in RAG Triad means penalizes safe abstention and hides judge outages; dropping them from EM/F1 hides coverage loss. So we report `conditional_quality` (excluding `abstained`/`failed`/`unjudged`), `unconditional_quality` (counting unanswered as `0.0`), and `grounded_answer_coverage` (answered + valid citations + `faithfulness >= 0.7`, NOT gold correctness). Ref: [eval_metrics.py](../src/graphrag/eval_metrics.py).
7. **What real-world LLM API pitfalls did you hit and fix?**
   - `gemini-2.5-flash` returned HTTP 404 for new keys → switched to `gemini-3.5-flash-lite`.
   - Groq `urllib` hit Cloudflare HTTP 403 `error code: 1010` → added non-default `User-Agent`.
   - Groq `openai/gpt-oss-20b` truncated reasoning JSON at `max_tokens=512` (14 HTTP 400 errors) → switched to `max_completion_tokens=1024`, `reasoning_effort="low"`, `reasoning_format="parsed"`.
   - v1 judge rubric conflated false factual answers with `answer_relevance=0.0` → clarified in `v2` rubric (verified live: `faith=0.0, ans_rel=1.0, cite=0.0`). Ref: [providers.py](../src/graphrag/providers.py).
8. **Why wasn't M6 A2 originally valid, and how did you fix it?**
   - Initially A2 set `max_retrieval_ops=1`, which truncated `hybrid_rrf` (2 ops) on 185/210 SciFact queries. Fixed by adding `allow_escalation=False` so the full initial strategy executes while only subsequent escalation is disabled. Ref: [config.py](../src/graphrag/config.py), [engine.py](../src/graphrag/engine.py).
9. **Complexity & alternatives:**
   - BM25: SQLite FTS5 inverted index (fast lexical, sub-10 ms median).
   - Dense: exact NumPy dot product (`O(N·d)`, ~10–21 ms on 1k–2.2k chunks × 384-d) — avoids FAISS C++ complexity on Windows until corpus scale justifies ANN.
   - Graph: priority-queue best-first search bounded by `max_hops`, `max_expanded_nodes`, `max_edges`, `max_heap_size`, `max_time_ms`.
   - Alternatives deferred: trained ML router, cross-encoder reranker, LLM-based KG extraction, FastAPI/web frontend, full-corpus SciFact (5,183 docs) and question-specific HotpotQA distractor mode.
10. **What are the biggest honest weaknesses & next steps?**
    - Rule-based KG extraction doesn't generalize well to Wikipedia/scientific prose (`0.000` recall under `strict_rules`); associative `MENTIONS` edges risk premature sufficiency.
    - Benchmarks use sampled corpora and previously inspected splits (not untouched blind leaderboards).
    - M6.5v3 30-q evaluation is paused on Groq's `100 RPD` free-tier cap; next step is resuming after quota reset, then testing lightweight NER/open-IE or cross-encoder reranking on validation splits.

## 3. Verified Resume Bullets (ATS-Friendly, Evidence-Backed)

- **Built a CPU-first Adaptive Hybrid GraphRAG engine in Python 3.12** combining SQLite FTS5/BM25, exact NumPy dense search (`all-MiniLM-L6-v2`, pinned revision), and bounded `NetworkX MultiDiGraph` traversal with checksummed persistence (`allow_pickle=False`), post-prune evidence revalidation, and structural citation checks; achieved `1.000` Recall@3 on deterministic exact/semantic/3-hop fixtures with explicit abstention and zero GPU or paid API requirements.
- **Evaluated 6 retrieval baselines and 9 ablations (A0–A8, 2,000 paired bootstrap resamples)** on sampled BEIR SciFact (`n=210`) and HotpotQA (`n=56`) corpora; dense retrieval drove the largest significant Recall@5 gains (`-0.062` / `-0.107` when ablated), adaptive routing cut HotpotQA retrieval ops (`1.14` vs `2.00–3.00`, `10.3 ms` vs `14.6 ms` median), and documented honest negative findings for strict rule-based graph recall (`0.000`) and associative `MENTIONS` edges (`-0.018` end-to-end vs A3).
- **Implemented an end-to-end RAG evaluation and observability harness** using Gemini `gemini-3.5-flash-lite`, blinded Groq `openai/gpt-oss-20b` RAG Triad judging (`87.5%` agreement across 40 author-defined synthetic calibration checks), thread-safe retry-counting API budgets, SHA-256 disk caching, experiment-fingerprinted resumability, and opt-in LangSmith REST parent/child span tracing with zero secret leakage (`69` offline tests + `1` CPU integration test passing).
