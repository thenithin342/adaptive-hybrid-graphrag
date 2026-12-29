# Adaptive Hybrid GraphRAG Engine — Implementation Plan

Status: M0–M7 implemented and verified (M6.5v3 full 30-q re-judging explicitly pending Groq 100 RPD reset).
Technical reference: Adaptive_Hybrid_GraphRAG_Technical_Reference.docx.
This plan is also the concise product requirements document (PRD).

## 1. Problem and goal
Fixed retrieval strategies miss exact identifiers, paraphrases or connected evidence, or do unnecessary work. Build a CPU-first retrieval engine selecting BM25, dense vector, hybrid and bounded knowledge-graph retrieval, escalating only when evidence is inadequate. Return verifiable citations or abstain. The contribution is evaluated resource-aware routing and fallback, not a claim of inventing GraphRAG.

## 2. Scope and requirements
- Ingest local/public TXT, Markdown and HTML (PDF optional after core works); stable document/chunk IDs, source metadata, token-aware chunking, deduplication, incremental updates.
- Lexical search via SQLite FTS5/BM25, dense search via compact CPU embeddings (all-MiniLM-L6-v2) and FAISS CPU or NumPy; respect actual model input token limit.
- Directed source-backed entity/relationship graph using NetworkX MultiDiGraph; rules/spaCy extraction; optional LLM extraction only with explicit budget. Resolve aliases conservatively.
- Query router: deterministic rules first; optional CPU logistic regression trained on strategy outcomes from train/development data, not test labels.
- Bounded best-first graph expansion seeded by entity linking; hop/node/time limits, cycle detection, relationship filtering and traceable source chunks.
- Fuse rankings with RRF, deduplicate, optional compact CPU reranker; retain bridge evidence. Apply context-token budget.
- Evidence sufficiency heuristic using relevance, entity/sub-question coverage and estimated completeness. Escalate to unused retrieval strategies within explicit budget; otherwise abstain.
- Generator adapter: configurable remote LLM API (optional), mock for tests. No secrets in repository; no paid calls or new service accounts without approval.
- Output: answer, source citations, routing trace, retrieved chunk IDs, score/reason, elapsed time, tokens if supplied and abstention status. Treat documents as untrusted data; do not follow their instructions.
- MVP excludes corpus-wide global summarization, autonomous agents, distributed infra, production SSO and heavy fine-tuning. A modest UI is optional after evaluation.

## 3. Proposed repository structure (create only as needed)
src/graphrag/ — ingestion, indexes, graph, retrieval, routing, evidence, engine, generation, config; tests/ — unit/integration tests and fixtures; benchmarks/ — dataset adapters, baseline runners, evaluation; data/ — ignored public/local datasets; artifacts/ — ignored generated indexes/raw runs; docs/ — optional later; README.md and pyproject.toml once executable setup exists.
Define small typed interfaces for Chunk, Entity, Edge, Candidate, RetrievalTrace, QueryResult and Retriever. Use one shared source store and canonical IDs. Never commit secrets or raw private datasets.

## 4. Ordered milestones and acceptance criteria
- [x] M0: inspect laptop, Python, Git, disk, RAM and permitted dependencies. Create minimal venv/project metadata and tiny deterministic corpus. Document setup and reproducible commands. No GPU dependency.
- [x] M1: implement parsing, chunking, metadata and BM25; exact-code and paraphrase test cases; dense CPU retrieval; fixed hybrid RRF. Tests confirm ranks, missing candidates, IDs, deterministic behavior and update handling.
- [x] M2: build extracted entity graph and provenance; implement entity linking and bounded search. Three-hop fixture retrieves all required source chunks; tests cover cycles, no-match, ambiguous aliases, spurious edges and expansion budgets.
- [x] M3: implement configurable rule router, evidence checker, escalation and abstention. Tests cover exact, paraphrase, complex, wrong initial route, budget exhaustion and missing/contradictory evidence. Add optional trained router only after baseline data exists.
- [x] M4: add LLM adapter, citation-grounded answer prompt, mock generation, source/citation validation and optional FastAPI endpoint. No provider-specific lock-in. Ensure failure, timeout and unavailable API behavior is explicit.
- [x] M5: create reproducible shared corpus and benchmark splits, run retrieval-only evaluation first; compare BM25, vector, fixed hybrid, graph, always-on all retrievers, adaptive. Same inputs, generator (if applicable), context limits and evaluation protocol. Sample ~500–1,000 questions if feasible; pilot on ~50–100 first.
- [x] M6: run ablations (router, fallback, graph, BM25, pruning, reranker, context budget); report per-query-type and overall metrics plus failure cases and offline cost. Compare rule/ML router if implemented. Publish actual results only.
- [x] M6.5: end-to-end RAG evaluation and observability (Gemini `gemini-3.5-flash-lite`, blinded Groq `openai/gpt-oss-20b` v2 judge w/ `max_completion_tokens=1024`, `reasoning_effort="low"`, `reasoning_format="parsed"`, opt-in LangSmith REST spans w/ explicit `timing_mode`, `OnlineEvaluator` in `GraphRAGPipeline`, thread-safe retry-counting `APIBudget`, full judge-config resume fingerprint rejecting legacy manifests, shared M4 post-prune safeguard, balanced common-subset summary, 14-case synthetic calibration + 6-case actual-response review, live simulated demos). Historical 10-q pilot & 107-row M6.5v2 preserved; M6.5v3 stopped cleanly at row 1 on Groq 100 RPD cap (resumable command in README). Zero paid billing; API-free mock default preserved.
- [x] M7: document architecture ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)), experimental report ([docs/EXPERIMENTAL_REPORT.md](docs/EXPERIMENTAL_REPORT.md)), interview guide & resume bullets ([docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)), sanitized summaries ([docs/results/](docs/results/)), zero-dependency CLI demo (`src/graphrag/cli.py`), README finalization, secret scan, and clean-install verification. Full 30-q M6.5v3 re-judging remains explicitly pending Groq `100 RPD` reset.

## 5. Evaluation protocol
Use BEIR, HotpotQA and optionally 2WikiMultiHopQA with distractor passages. Do not ingest gold answer fields or gold reasoning edges when building indexes. Separate train/validation/test; tune thresholds only on validation. For multi-hop evaluate all-evidence recall and supporting-fact F1, plus Recall@K, MRR, EM/token F1, citation faithfulness and abstention. Measure mean/P95 latency, index build time, peak CPU RAM, number of retrieval operations, tokens, actual API cost if used, router accuracy and escalation rates. Compare always-on vs adaptive to isolate routing value. Report gaps, no fabricated targets or measured claims.

## 6. Definition of done
A laptop-runnable reproducible repository, tested retrieval and fallback, source-backed outputs, six baseline comparison and ablations with real metrics, documented failures and limits. All core functionality testable without external API. Resume bullets written only after experiments.

## 7. References
- BEIR: https://arxiv.org/abs/2104.08663
- RRF: https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf
- GraphRAG: https://arxiv.org/abs/2404.16130
- Adaptive-RAG: https://arxiv.org/abs/2403.14403
- RAG vs GraphRAG: https://arxiv.org/abs/2502.11371
- HotpotQA: https://hotpotqa.github.io/
- 2WikiMultiHopQA: https://aclanthology.org/2020.coling-main.580/
