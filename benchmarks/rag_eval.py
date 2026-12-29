"""Resumable offline end-to-end RAG evaluation runner (M6.5) for B1-B6.

Uses identical corpus, questions, top_k, context budget, prompt templates,
generator, and blinded Groq judge across all six retrieval strategies.
Gold answers and supporting facts are strictly excluded from retrieval and
generation inputs. Never silently switches providers or models on quota errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.run_eval import (
    STRATEGIES,
    build_or_load_shared_indexes,
    compute_corpus_fingerprint,
)
from graphrag.config import ContextConfig, EngineBudgetConfig, EngineConfig, GenerationConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.env import load_dotenv
from graphrag.eval_metrics import (
    JudgeEvaluation,
    aggregate_e2e_rows,
    exact_match,
    token_f1,
)
from graphrag.generation import (
    GenerationError,
    GenerationTimeoutError,
    LLMGenerator,
    MockGroundedGenerator,
    ProviderUnavailableError,
    build_context_package,
    build_grounded_prompt,
    validate_citations,
    validate_generation_response,
)
from graphrag.graph import GraphRetriever, KnowledgeGraph
from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    Embedder,
    SentenceTransformerEmbedder,
)
from graphrag.ingestion import ParsedDocument, compute_text_hash, normalize_text
from graphrag.models import Candidate
from graphrag.observability import LangSmithTracer
from graphrag.providers import (
    APIBudget,
    BudgetExhaustedError,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    JUDGE_SYSTEM_INSTRUCTIONS,
    DiskResponseCache,
    GeminiGenerator,
    GroqJudge,
    QuotaExhaustedError,
)
from graphrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
    reciprocal_rank_fusion,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hotpot_doc_id(title: str) -> str:
    digest = hashlib.sha256(title.strip().lower().encode("utf-8")).hexdigest()[:10]
    return f"hp_{digest}"


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", False


def load_excluded_query_ids(manifest_paths: Sequence[Path]) -> set[str]:
    """Load previously inspected query IDs (raw suffix and prefixed) from prior manifests."""
    excluded: set[str] = set()
    for p in manifest_paths:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for qid in data.get("query_ids", []):
            excluded.add(str(qid))
            if ":" in str(qid):
                excluded.add(str(qid).split(":", 1)[1])
    return excluded


def load_fresh_hotpotqa_subset(
    json_path: Path,
    *,
    sample_size: int = 10,
    seed: int = 2026,
    exclude_query_ids: set[str] | None = None,
) -> tuple[list[ParsedDocument], list[dict[str, Any]]]:
    """Load a fresh deterministic held-out HotpotQA subset with strict gold separation.

    Returned query dicts hold reference 'gold_answer' and 'gold_doc_ids' strictly
    for post-generation scoring — never attached to ParsedDocument objects.
    """
    if not json_path.is_file():
        raise FileNotFoundError(f"HotpotQA JSON not found: {json_path}")
    items = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("HotpotQA JSON must be a list of examples")

    excluded = exclude_query_ids or set()
    eligible = [
        item
        for item in sorted(items, key=lambda x: str(x["_id"]))
        if str(item["_id"]) not in excluded
        and f"hotpotqa_dev_distractor:{item['_id']}" not in excluded
    ]
    if not eligible:
        raise ValueError("No eligible HotpotQA items left after exclusions")

    rng = random.Random(seed)
    chosen = (
        sorted(rng.sample(eligible, min(sample_size, len(eligible))), key=lambda x: str(x["_id"]))
        if sample_size < len(eligible)
        else eligible
    )

    docs_by_id: dict[str, ParsedDocument] = {}
    eval_queries: list[dict[str, Any]] = []
    for item in chosen:
        qid = str(item["_id"])
        title_to_doc_id: dict[str, str] = {}
        for ctx_entry in item.get("context", []):
            if not isinstance(ctx_entry, list) or len(ctx_entry) != 2:
                continue
            title = normalize_text(str(ctx_entry[0]))
            sentences = ctx_entry[1]
            if not isinstance(sentences, list):
                continue
            body = normalize_text(" ".join(str(s) for s in sentences))
            full_text = f"{title}\n{body}".strip() if title else body
            if not full_text:
                continue
            did = _hotpot_doc_id(title or full_text)
            title_to_doc_id[title] = did
            if did not in docs_by_id:
                docs_by_id[did] = ParsedDocument(
                    doc_id=did,
                    source=title or did,
                    title=title or did,
                    text=full_text,
                    content_hash=compute_text_hash(full_text),
                    sections=((title, body),) if (title and body) else (("", full_text),),
                    metadata={"file_type": "hotpotqa", "orig_title": title},
                )

        gold_doc_ids = sorted(
            {
                title_to_doc_id[normalize_text(str(sf[0]))]
                for sf in item.get("supporting_facts", [])
                if isinstance(sf, list)
                and sf
                and normalize_text(str(sf[0])) in title_to_doc_id
            }
        )
        eval_queries.append(
            {
                "query_id": f"hotpotqa_fresh:{qid}",
                "raw_id": qid,
                "query": str(item["question"]).strip(),
                "query_type": f"hotpot_{item.get('type', 'multi_hop')}",
                "gold_answer": str(item.get("answer", "")),
                "gold_doc_ids": gold_doc_ids,
            }
        )
    docs = sorted(docs_by_id.values(), key=lambda d: d.doc_id)
    return docs, eval_queries


def _load_completed_rows(results_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not results_path.is_file():
        return done
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            done[(str(row["query_id"]), str(row["strategy"]))] = row
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def _paired_summary(rows: Sequence[dict[str, Any]], baseline: str = "hybrid_rrf") -> dict[str, Any]:
    by_strat: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in STRATEGIES}
    for r in rows:
        s = r["strategy"]
        if s in by_strat:
            by_strat[s][r["query_id"]] = r

    base_map = by_strat.get(baseline, {})
    adapt_map = by_strat.get("adaptive", {})
    common = sorted(set(base_map) & set(adapt_map))
    if not common:
        return {"baseline": baseline, "paired_count": 0}

    def _delta(metric: str) -> dict[str, Any]:
        diffs: list[float] = []
        wins = losses = ties = 0
        for qid in common:
            av = adapt_map[qid].get(metric)
            bv = base_map[qid].get(metric)
            if av is None or bv is None:
                continue
            d = float(av) - float(bv)
            diffs.append(d)
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
        mean_d = round(sum(diffs) / len(diffs), 4) if diffs else None
        return {"n": len(diffs), "mean_diff": mean_d, "wins": wins, "losses": losses, "ties": ties}

    return {
        "baseline": baseline,
        "paired_count": len(common),
        "adaptive_minus_baseline": {
            "answer_f1": _delta("answer_f1"),
            "faithfulness": _delta("faithfulness"),
            "context_relevance": _delta("context_relevance"),
            "total_ms": _delta("total_ms"),
        },
    }


def run_e2e_eval(
    docs: Sequence[ParsedDocument],
    eval_queries: Sequence[dict[str, Any]],
    *,
    out_dir: Path,
    index_dir: Path,
    embedder: Embedder,
    generator: LLMGenerator | None = None,
    judge: GroqJudge | None = None,
    tracer: LangSmithTracer | None = None,
    top_k: int = 5,
    batch_size: int = 32,
    engine_config: EngineConfig | None = None,
    resume: bool = True,
    stop_on_quota: bool = True,
    command: str | None = None,
) -> dict[str, Any]:
    """Run resumable B1-B6 end-to-end generation + blinded judging evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    completed = _load_completed_rows(results_path) if resume else {}

    store, vec_index, kg, build_stats = build_or_load_shared_indexes(
        docs, index_dir, embedder, batch_size=batch_size
    )
    cfg = engine_config or EngineConfig(
        budget=EngineBudgetConfig(top_k=top_k, max_retrieval_ops=3),
        context=ContextConfig(max_context_tokens=1536, prompt_overhead_tokens=160, reserved_output_tokens=256),
        generation=GenerationConfig(provider="mock", model="mock-grounded-v1"),
    )
    gen = generator or MockGroundedGenerator()
    tr = tracer or LangSmithTracer(enabled=False)

    bm25 = BM25Retriever(store)
    dense = DenseRetriever(store, vec_index, embedder)
    hybrid = HybridRRFRetriever([bm25, dense], k=cfg.budget.rrf_k)
    graph = GraphRetriever(store, kg)
    engine = AdaptiveRetrievalEngine(
        {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid, "graph": graph},
        knowledge_graph=kg,
        config=cfg,
    )

    gen_prompt_hash = _sha256_text(
        json.dumps(
            {
                "max_context_tokens": cfg.context.max_context_tokens,
                "prompt_overhead_tokens": cfg.context.prompt_overhead_tokens,
                "reserved_output_tokens": cfg.context.reserved_output_tokens,
                "system_instructions_v": "grounded_v1",
            },
            sort_keys=True,
        )
    )
    judge_prompt_hash = _sha256_text(JUDGE_SYSTEM_INSTRUCTIONS)

    all_rows: list[dict[str, Any]] = list(completed.values())
    quota_stopped = False

    mode = "a" if (resume and results_path.is_file()) else "w"
    try:
        with open(results_path, mode, encoding="utf-8") as fh:
            for item in eval_queries:
                qid = item["query_id"]
                query = item["query"]
                gold_answer = item["gold_answer"]
                gold_doc_ids = item["gold_doc_ids"]

                for strat in STRATEGIES:
                    if (qid, strat) in completed:
                        continue

                    t_ret0 = time.perf_counter()
                    if strat == "bm25":
                        cands: Sequence[Candidate] = bm25.retrieve(query, top_k=top_k)
                        init_route, strategies_used, escalated = "bm25", ("bm25",), False
                        ops, stop_reason = 1, "completed"
                        assessment = engine.evidence_checker.assess(query, cands)
                        ret_abstained = not assessment.sufficient
                        suff_score: float | None = assessment.score
                        bridge_ids: list[str] = []
                    elif strat == "dense":
                        cands = dense.retrieve(query, top_k=top_k)
                        init_route, strategies_used, escalated = "dense", ("dense",), False
                        ops, stop_reason = 1, "completed"
                        assessment = engine.evidence_checker.assess(query, cands)
                        ret_abstained = not assessment.sufficient
                        suff_score = assessment.score
                        bridge_ids = []
                    elif strat == "hybrid_rrf":
                        cands = hybrid.retrieve(query, top_k=top_k)
                        init_route, strategies_used, escalated = "hybrid_rrf", ("hybrid_rrf",), False
                        ops, stop_reason = 2, "completed"
                        assessment = engine.evidence_checker.assess(query, cands)
                        ret_abstained = not assessment.sufficient
                        suff_score = assessment.score
                        bridge_ids = []
                    elif strat == "graph":
                        cands = graph.retrieve(query, top_k=top_k)
                        init_route, strategies_used, escalated = "graph", ("graph",), False
                        ops, stop_reason = 1, "completed"
                        assessment = engine.evidence_checker.assess(query, cands)
                        ret_abstained = not assessment.sufficient
                        suff_score = assessment.score
                        bridge_ids = []
                    elif strat == "always_on":
                        lists = [
                            bm25.retrieve(query, top_k=top_k),
                            dense.retrieve(query, top_k=top_k),
                            graph.retrieve(query, top_k=top_k),
                        ]
                        cands = reciprocal_rank_fusion(
                            lists, k=cfg.budget.rrf_k, top_k=top_k, retriever_name="always_on"
                        )
                        init_route, strategies_used, escalated = "always_on", ("bm25", "dense", "graph"), False
                        ops, stop_reason = 3, "completed"
                        assessment = engine.evidence_checker.assess(query, cands)
                        ret_abstained = not assessment.sufficient
                        suff_score = assessment.score
                        bridge_ids = []
                    else:
                        rec = engine.run(query, top_k=top_k)
                        cands = rec.result.candidates
                        init_route = rec.result.trace.initial_route
                        strategies_used = rec.result.trace.strategies_used
                        escalated = rec.result.trace.escalated
                        ops = rec.retrieval_ops
                        stop_reason = rec.result.trace.stop_reason
                        ret_abstained = rec.result.abstained
                        suff_score = rec.result.trace.sufficiency_score
                        bridge_ids = []
                        for note in rec.result.trace.notes:
                            if note.startswith("bridge_chunks:"):
                                bridge_ids.extend(x for x in note.split(":", 1)[1].split(",") if x)
                    retrieval_ms = (time.perf_counter() - t_ret0) * 1000

                    answer: str | None = None
                    citations: tuple[str, ...] = ()
                    abstained = ret_abstained
                    gen_failed = False
                    gen_error = ""
                    gen_ms = 0.0
                    gen_prompt_tokens: int | None = None
                    gen_comp_tokens: int | None = None
                    gen_cost = 0.0
                    struct_valid = False
                    evidence_text = ""

                    if not ret_abstained:
                        context = build_context_package(
                            query,
                            cands,
                            config=cfg.context,
                            bridge_chunk_ids=bridge_ids,
                        )
                        evidence_text = "\n\n".join(
                            f"[{ch.chunk_id}] {ch.text}" for ch in context.chunks
                        )
                        if not context.sufficient:
                            abstained = True
                            stop_reason = context.insufficient_reason
                        else:
                            request = build_grounded_prompt(query, context, config=cfg.generation)
                            t_g0 = time.perf_counter()
                            try:
                                gen_resp = gen.generate(request)
                                gen_ms = (time.perf_counter() - t_g0) * 1000
                                resp_ok, resp_errs = validate_generation_response(gen_resp)
                                if not resp_ok:
                                    gen_failed = True
                                    abstained = True
                                    gen_error = ",".join(resp_errs)
                                    stop_reason = "generation_failed:InvalidResponse"
                                else:
                                    gen_prompt_tokens = gen_resp.prompt_tokens
                                    gen_comp_tokens = gen_resp.completion_tokens
                                    gen_cost = float((gen_resp.metadata or {}).get("cost_usd") or 0.0)
                                    if gen_resp.insufficient_evidence:
                                        abstained = True
                                        stop_reason = "generator_insufficient_evidence"
                                    else:
                                        cv = validate_citations(gen_resp, context)
                                        struct_valid = cv.valid
                                        if cv.valid:
                                            answer = gen_resp.answer
                                            citations = tuple(v.chunk_id for v in cv.citations)
                                            abstained = False
                                        else:
                                            abstained = True
                                            stop_reason = "citation_validation_failed"
                            except (QuotaExhaustedError, BudgetExhaustedError) as exc:
                                gen_ms = (time.perf_counter() - t_g0) * 1000
                                gen_failed = True
                                abstained = True
                                gen_error = f"{type(exc).__name__}:{exc}"
                                stop_reason = f"generation_failed:{type(exc).__name__}"
                                if stop_on_quota:
                                    quota_stopped = True
                            except (GenerationTimeoutError, ProviderUnavailableError, GenerationError) as exc:
                                gen_ms = (time.perf_counter() - t_g0) * 1000
                                gen_failed = True
                                abstained = True
                                gen_error = f"{type(exc).__name__}:{exc}"
                                stop_reason = f"generation_failed:{type(exc).__name__}"

                    # Independent blinded judge (strategy label is NEVER passed).
                    if abstained or answer is None:
                        judge_ev = JudgeEvaluation(
                            judge_provider=judge.provider if judge else "none",
                            judge_model=judge.model if judge else "none",
                            status="abstained",
                        )
                    elif judge is None:
                        judge_ev = JudgeEvaluation(
                            judge_provider="none",
                            judge_model="none",
                            status="unjudged",
                        )
                    else:
                        try:
                            judge_ev = judge.judge(
                                question=query,
                                evidence_text=evidence_text,
                                answer=answer,
                                citations=citations,
                            )
                        except (QuotaExhaustedError, BudgetExhaustedError) as exc:
                            judge_ev = JudgeEvaluation(
                                judge_provider=judge.provider,
                                judge_model=judge.model,
                                status="failed",
                                error=f"{type(exc).__name__}:{exc}",
                            )
                            if stop_on_quota:
                                quota_stopped = True
                        except Exception as exc:
                            judge_ev = JudgeEvaluation(
                                judge_provider=judge.provider,
                                judge_model=judge.model,
                                status="failed",
                                error=f"{type(exc).__name__}:{exc}",
                            )

                    total_prompt_tokens = int(gen_prompt_tokens or 0) + int(judge_ev.prompt_tokens or 0)
                    total_comp_tokens = int(gen_comp_tokens or 0) + int(judge_ev.completion_tokens or 0)
                    total_cost_usd = round(gen_cost + float(judge_ev.cost_usd or 0.0), 6)

                    row = {
                        "query_id": qid,
                        "query_type": item.get("query_type", "hotpot"),
                        "strategy": strat,
                        "initial_route": init_route,
                        "strategies_used": list(strategies_used),
                        "escalated": escalated,
                        "retrieval_ops": ops,
                        "stop_reason": stop_reason,
                        "sufficiency_score": suff_score,
                        "abstained": abstained,
                        "answer": answer,
                        "citations": list(citations),
                        "structural_citations_valid": struct_valid,
                        "generation_failed": gen_failed,
                        "generation_error": gen_error,
                        "answer_em": exact_match(answer, gold_answer) if answer is not None else None,
                        "answer_f1": token_f1(answer, gold_answer) if answer is not None else None,
                        "judge_status": judge_ev.status,
                        "context_relevance": judge_ev.context_relevance,
                        "faithfulness": judge_ev.faithfulness,
                        "answer_relevance": judge_ev.answer_relevance,
                        "semantic_citation_support": judge_ev.semantic_citation_support,
                        "judge_explanation": judge_ev.explanation,
                        "judge_error": judge_ev.error,
                        "retrieval_ms": round(retrieval_ms, 3),
                        "generation_ms": round(gen_ms, 3),
                        "judge_ms": round(judge_ev.latency_ms, 3),
                        "total_ms": round(retrieval_ms + gen_ms, 3),
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_comp_tokens,
                        "total_cost_usd": total_cost_usd,
                        "gold_doc_ids": gold_doc_ids,
                    }
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    all_rows.append(row)

                    run_id = tr.trace_pipeline_run(
                        query=query,
                        strategy=strat,
                        initial_route=init_route,
                        strategies_used=strategies_used,
                        escalated=escalated,
                        sufficiency_score=suff_score,
                        abstained=abstained,
                        stop_reason=stop_reason,
                        retrieval_ms=retrieval_ms,
                        generation_ms=gen_ms,
                        citations=citations,
                        metadata={"query_id": qid, "judge_status": judge_ev.status},
                    )
                    if run_id and judge_ev.status == "ok":
                        tr.attach_feedback(
                            run_id,
                            {
                                "context_relevance": judge_ev.context_relevance,
                                "faithfulness": judge_ev.faithfulness,
                                "answer_relevance": judge_ev.answer_relevance,
                                "semantic_citation_support": judge_ev.semantic_citation_support,
                            },
                            comment=judge_ev.explanation,
                        )

                    if quota_stopped:
                        break
                if quota_stopped:
                    break
    finally:
        store.close()

    by_strategy = {
        s: aggregate_e2e_rows([r for r in all_rows if r["strategy"] == s]) for s in STRATEGIES
    }
    commit_sha, dirty = _git_info()
    summary = {
        "query_count": len(eval_queries),
        "rows_recorded": len(all_rows),
        "quota_stopped": quota_stopped,
        "by_strategy": by_strategy,
        "paired_vs_hybrid_rrf": _paired_summary(all_rows, baseline="hybrid_rrf"),
    }
    manifest = {
        "commit_sha": commit_sha,
        "dirty_worktree": dirty,
        "command": command or " ".join(sys.argv),
        "generator_provider": getattr(gen, "provider", "unknown"),
        "generator_model": getattr(gen, "model", "unknown"),
        "judge_provider": judge.provider if judge else "none",
        "judge_model": judge.model if judge else "none",
        "langsmith_enabled": tr.enabled,
        "top_k": top_k,
        "corpus_fingerprint": compute_corpus_fingerprint(docs),
        "index_config_fingerprint": build_stats["config_fingerprint"],
        "generation_prompt_sha256": gen_prompt_hash,
        "judge_prompt_sha256": judge_prompt_hash,
        "query_ids": [q["query_id"] for q in eval_queries],
        "engine_config": asdict(cfg),
        "platform": {
            "system": platform.system(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
        },
        "limitations": [
            "Fresh HotpotQA subset is pooled distractor context, not full Wikipedia open-domain retrieval.",
            "Failed, unjudged, and abstained queries are excluded from numeric conditional means rather than scored as 0.0.",
            "Structural citation validity does not guarantee semantic factual entailment.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Run M6.5 end-to-end RAG evaluation (B1-B6).")
    parser.add_argument("--data-path", type=Path, default=Path("data/hotpot_dev_distractor_v1.json"))
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--generator", choices=("mock", "gemini"), default="mock")
    parser.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    parser.add_argument("--judge", choices=("none", "groq"), default="none")
    parser.add_argument("--groq-model", default=os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    parser.add_argument("--langsmith", action="store_true", help="Enable opt-in LangSmith base tracing.")
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/indexes/hotpot_m6_5_fresh"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/m6_5_hotpot_pilot"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/api_cache"))
    parser.add_argument("--max-calls", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=150_000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    excluded = load_excluded_query_ids(
        [
            Path("artifacts/m5_hotpot_pilot/manifest.json"),
            Path("artifacts/m5v2_hotpot_pilot/manifest.json"),
            Path("artifacts/m6v2_hotpot_ablation_ext/manifest.json"),
        ]
    )
    docs, eval_queries = load_fresh_hotpotqa_subset(
        args.data_path,
        sample_size=args.sample_size,
        seed=args.seed,
        exclude_query_ids=excluded,
    )
    cache = DiskResponseCache(args.cache_dir)
    gen_budget = APIBudget(max_calls=args.max_calls, max_total_tokens=args.max_tokens)
    judge_budget = APIBudget(max_calls=args.max_calls, max_total_tokens=args.max_tokens)

    generator: LLMGenerator = (
        GeminiGenerator(model=args.gemini_model, cache=cache, budget=gen_budget)
        if args.generator == "gemini"
        else MockGroundedGenerator()
    )
    judge: GroqJudge | None = (
        GroqJudge(model=args.groq_model, cache=cache, budget=judge_budget)
        if args.judge == "groq"
        else None
    )
    tracer = LangSmithTracer(enabled=True) if args.langsmith else LangSmithTracer(enabled=False)

    embedder = SentenceTransformerEmbedder(
        DEFAULT_EMBEDDING_MODEL,
        model_revision=DEFAULT_EMBEDDING_REVISION,
        allow_truncation=False,
    )
    summary = run_e2e_eval(
        docs,
        eval_queries,
        out_dir=args.out_dir,
        index_dir=args.index_dir,
        embedder=embedder,
        generator=generator,
        judge=judge,
        tracer=tracer,
        top_k=args.top_k,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    if summary.get("quota_stopped"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
