# Architecture — Adaptive Hybrid GraphRAG Engine

This document describes the implemented CPU-first architecture from ingestion through retrieval, adaptive routing, grounded generation, RAG Triad evaluation, and LangSmith observability.

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Ingest["Ingestion & Shared Persistence"]
        DOCS["Local Corpus\n(TXT / Markdown / HTML)"] --> PARSE["ingestion.py\nParse, normalize, stable IDs,\ntoken-aware chunking"]
        PARSE --> SQL["SQLite FTS5 / BM25\n(indexes.py: store.sqlite)"]
        PARSE --> VEC["NumPy Exact Vector Index\n(schema_version=3, allow_pickle=False)\nMiniLM-L6-v2 CPU"]
        PARSE --> KG["NetworkX MultiDiGraph\n(graph.py: checksummed JSON)\nstrict_rules default"]
    end

    subgraph Ret["Retrievers (Shared Protocol)"]
        R1["BM25Retriever\nExact IDs & keywords"]
        R2["DenseRetriever\nCosine similarity"]
        R3["HybridRRFRetriever\nReciprocal Rank Fusion"]
        R4["GraphRetriever\nBounded best-first traversal"]
    end

    SQL --> R1
    VEC --> R2
    SQL --> R3
    VEC --> R3
    KG --> R4

    subgraph Adapt["Adaptive Retrieval Engine (engine.py)"]
        Q["User Query"] --> ROUTE["RuleRouter (routing.py)\nDeterministic cues"]
        ROUTE --> R1 & R2 & R3 & R4
        R1 & R2 & R3 & R4 --> EV["EvidenceChecker (evidence.py)\nRelevance, coverage,\nmulti-hop completeness,\ncontradiction check"]
        EV -- "Insufficient & budget left\n(allow_escalation=True)" --> ESC["Escalate to unused\ncomplementary strategy"]
        ESC --> R1 & R2 & R3 & R4
        EV -- "Sufficient" --> FUSE["RRF Fusion\nPreserves raw scores\n& graph paths/bridges"]
        EV -- "Exhausted / timed out" --> ABS["Explicit Abstention\n(generator never called)"]
    end

    subgraph Gen["Grounded Generation Pipeline (pipeline.py, generation.py)"]
        FUSE --> CTX["build_context_package()\nFull prompt token budget\nBridge priority & dedup"]
        CTX --> PP["Post-prune Evidence\nRevalidation"]
        PP -- "Insufficient after pruning" --> ABS
        PP -- "Sufficient" --> PROMPT["build_grounded_prompt()\nTrusted instructions vs\nuntrusted evidence_chunks"]
        PROMPT --> LLM["LLMGenerator\nDefault: MockGroundedGenerator\nOptional: Gemini 3.5 Flash-Lite"]
        LLM --> VAL["validate_generation_response()\n& validate_citations()\nStructural provenance check"]
        VAL -- "Invalid / failed" --> ABS
        VAL -- "Valid" --> OUT["QueryResult\nAnswer + Citations + Trace"]
    end

    subgraph Obs["Evaluation & Observability (M6.5)"]
        OUT --> TRIAD["eval_metrics.py\nEM/F1 (cond & uncond)\nGrounded coverage"]
        OUT --> JUDGE["GroqJudge (providers.py)\nBlinded openai/gpt-oss-20b\nv2 rubric, parsed reasoning"]
        OUT --> LS["LangSmithTracer\nParent + 6 child spans\nExplicit timing_mode\n(opt-in REST only)"]
        OUT --> OE["OnlineEvaluator\n100% deterministic checks\n10% budgeted async judge"]
    end
```

## 2. Adaptive Routing & Escalation Flow

```mermaid
flowchart LR
    Q["Query"] --> ID{"Exact ID /\nerror code?"}
    ID -- Yes --> BM25["BM25"]
    ID -- No --> MH{"Multi-hop /\nrelation cues?"}
    MH -- Yes --> GRAPH["Graph"]
    MH -- No --> PAR{"Paraphrase /\nquestion form?"}
    PAR -- Yes --> DENSE["Dense"]
    PAR -- No --> HYB["Hybrid RRF\n(2 ops)"]

    BM25 & GRAPH & DENSE & HYB --> CHK["EvidenceChecker\n(uncalibrated [0,1] heuristic)"]
    CHK -- "sufficient_evidence" --> RET["Return Candidates\n+ Trace"]
    CHK -- "insufficient" --> FLAG{"allow_escalation\n& ops < max_ops\n& within time?"}
    FLAG -- No --> ABST["Abstain\n(fallback_disabled /\nmax_retrieval_ops / timed_out)"]
    FLAG -- Yes --> NEXT["Run next unused\nstrategy & fuse w/ RRF"]
    NEXT --> CHK
```

## 3. Core Module Map

| Module | Responsibility | Key Safeguards |
|---|---|---|
| [models.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/models.py) | Shared dataclasses (`Chunk`, `Entity`, `Edge`, `Candidate`, `RetrievalTrace`, `QueryResult`) and `Retriever` protocol | Canonical IDs across all layers |
| [config.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/config.py) | `RouterConfig`, `EvidenceConfig`, `BudgetConfig`, `ContextConfig`, `GenerationConfig` | `allow_escalation`, `answer_style="grounded"|"short_span"` |
| [ingestion.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/ingestion.py) | TXT/MD/HTML parsing, text normalization, content-aware chunk IDs, token-aware chunking | Splits oversized atoms/Unicode; never silently truncates |
| [indexes.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/indexes.py) | SQLite FTS5/BM25 store, NumPy exact vector search, lazy CPU `transformers` embedder | `schema_version=3` checksummed vectors (`allow_pickle=False`); strict model/revision checks |
| [graph.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/graph.py) | `NetworkX MultiDiGraph`, rule extractors, query-driven entity linker, `GraphRetriever` | Cooperative hop/node/edge/heap/time budgets; checksummed JSON; `strict_rules` default |
| [retrieval.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/retrieval.py) | `BM25Retriever`, `DenseRetriever`, `HybridRRFRetriever`, `reciprocal_rank_fusion()` | Preserves raw retriever scores and graph paths through fusion |
| [routing.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/routing.py) | Deterministic `RuleRouter` | Records triggered rules and initial route |
| [evidence.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/evidence.py) | Explainable `EvidenceChecker` | Rejects partial multi-hop chains; excludes associative `MENTIONS` from factual chain proof |
| [engine.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/engine.py) | `AdaptiveRetrievalEngine` | Reuses results; tracks `budget_exceeded` and `stop_reason`; abstains when insufficient |
| [generation.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/generation.py) | Full-budget context builder, grounded/short-span prompts, mock & HTTP adapters, citation validator | Delimiter escaping; post-prune compatibility; structural != semantic entailment |
| [pipeline.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/pipeline.py) | `GraphRAGPipeline`, `execute_grounded_stage()`, `initialize_and_sync_indexes()` | Never invokes generator on abstention; revalidates evidence post-pruning |
| [providers.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/providers.py) | `GeminiGenerator`, `GroqJudge`, `APIBudget`, `DiskResponseCache` | Thread-safe retry-counting budget; malformed-token reconciliation; secret-safe errors |
| [observability.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/observability.py) | `LangSmithTracer` (REST only), `OnlineEvaluator` | Disabled default; parent + 6 child spans; explicit `timing_mode`; bounded async queue |
| [eval_metrics.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/eval_metrics.py) | `exact_match`, `token_f1`, `JudgeEvaluation`, `aggregate_e2e_rows()` | Conditional vs unconditional EM/F1; `grounded_answer_coverage`; cache-separated latency |
| [cli.py](file:///D:/projects/Adaptive-Hybrid-GraphRAG-Engine/src/graphrag/cli.py) | Minimal zero-dependency CLI (`index`, `query`, `demo`) | API-free mock default with explicit testing-only notice |

## 4. Key Architectural Contracts & Security Boundaries

- **Graph/index synchronization:** On document edits/deletions, remove invalidated chunk IDs via `KnowledgeGraph.remove_chunks()` / `remove_document()`, or call `KnowledgeGraph.reconcile_with_store(store)` on reload (`initialize_and_sync_indexes()` does this automatically). Multi-source edges remain valid as long as at least one backing chunk survives.
- **Separation of ranking vs relevance:** RRF scores (`1 / (k + rank)`) rank candidates; `EvidenceChecker` inspects preserved raw BM25, cosine, and graph scores rather than treating tiny RRF sums as low confidence.
- **Untrusted evidence handling:** Retrieved text is wrapped inside `<evidence_chunks>` with delimiter escaping (`</evidence_chunks>`, `[/chunk]`, `[SYSTEM`), and judge inputs escape `<question>`, `<evidence>`, `<citations>`, `<answer>`. This is defense-in-depth and does **not** eliminate prompt injection.
- **Zero-secret tracing & artifacts:** `env.redact_secrets()` strips loaded secret env values and bearer/key patterns before errors, logs, and LangSmith payloads. Raw document bodies are omitted from LangSmith child spans.
- **Embedding pinning:** `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (`dim=384`, `max_seq_length=256`), loaded via `transformers` mean pooling on CPU (`torch==2.16.0+cpu`, no CUDA).
