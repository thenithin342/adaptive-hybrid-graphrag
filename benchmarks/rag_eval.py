"""Resumable offline end-to-end RAG evaluation runner (M6.5) for B1-B6.

Reuses the shared M4 `execute_grounded_stage()` safeguard (context budget,
post-prune evidence revalidation, bridge preservation, and structural citation
validation) across all six retrieval strategies. Strictly validates an
experiment fingerprint on resume and safely retries transient/quota-stopped rows.
Gold answers and supporting facts are never passed to retrieval or generation.
"""

from __future__ import annotations

import argparse
import datetime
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

from benchmarks.metrics import compute_query_metrics, dedupe_preserve_order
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
    LLMGenerator,
    MockGroundedGenerator,
    system_instructions_for_style,
)
from graphrag.graph import GraphRetriever
from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    Embedder,
    SentenceTransformerEmbedder,
)
from graphrag.ingestion import ParsedDocument, compute_text_hash, normalize_text
from graphrag.models import Candidate
from graphrag.observability import LangSmithTracer
from graphrag.pipeline import execute_grounded_stage
from graphrag.providers import (
    APIBudget,
    BILLING_STATUS_UNVERIFIED,
    BudgetExhaustedError,
    CONTEXT_REL_SYSTEM_INSTRUCTIONS,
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


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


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
    """Load a fresh deterministic held-out HotpotQA subset with strict gold separation."""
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
        and f"hotpotqa_fresh:{item['_id']}" not in excluded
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


def load_predetermined_hotpotqa_subset(
    json_path: Path, query_ids: Sequence[str]
) -> tuple[list[ParsedDocument], list[dict[str, Any]]]:
    """Load an exact predetermined list of HotpotQA query IDs with strict gold separation."""
    if not json_path.is_file():
        raise FileNotFoundError(f"HotpotQA JSON not found: {json_path}")
    items = json.loads(json_path.read_text(encoding="utf-8"))
    by_raw = {str(item["_id"]): item for item in items}
    docs_by_id: dict[str, ParsedDocument] = {}
    eval_queries: list[dict[str, Any]] = []
    for full_qid in query_ids:
        raw_id = full_qid.split(":", 1)[1] if ":" in full_qid else full_qid
        if raw_id not in by_raw:
            raise ValueError(f"Predetermined query_id not found in dataset: {full_qid}")
        item = by_raw[raw_id]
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
                "query_id": full_qid if ":" in full_qid else f"hotpotqa_fresh:{raw_id}",
                "raw_id": raw_id,
                "query": str(item["question"]).strip(),
                "query_type": f"hotpot_{item.get('type', 'multi_hop')}",
                "gold_answer": str(item.get("answer", "")),
                "gold_doc_ids": gold_doc_ids,
            }
        )
    docs = sorted(docs_by_id.values(), key=lambda d: d.doc_id)
    return docs, eval_queries


def _balanced_common_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ONLY query_ids present across ALL six strategies."""
    qids_by_strat: dict[str, set[str]] = {s: set() for s in STRATEGIES}
    for r in rows:
        if r.get("strategy") in qids_by_strat:
            qids_by_strat[r["strategy"]].add(str(r["query_id"]))
    common_qids = sorted(set.intersection(*qids_by_strat.values())) if qids_by_strat else []
    common_set = set(common_qids)
    return {
        "common_query_count": len(common_qids),
        "common_query_ids": common_qids,
        "per_strategy_counts": {s: len(qids_by_strat[s]) for s in STRATEGIES},
        "by_strategy": {
            s: aggregate_e2e_rows(
                [r for r in rows if r["strategy"] == s and str(r["query_id"]) in common_set]
            )
            for s in STRATEGIES
        },
    }


def _compute_experiment_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_retryable_row(row: dict[str, Any]) -> bool:
    """Transient API failures, quota stops, and failed judge calls are retried on resume."""
    if row.get("generation_failed", False):
        return True
    if row.get("judge_status") == "failed":
        return True
    stop = str(row.get("stop_reason", ""))
    if "QuotaExhaustedError" in stop or "BudgetExhaustedError" in stop:
        return True
    return False


def _load_completed_rows(results_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load non-retryable completed rows keyed by (query_id, strategy); later rows win."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    if not results_path.is_file():
        return latest
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = (str(row["query_id"]), str(row["strategy"]))
            if _is_retryable_row(row):
                latest.pop(key, None)
            else:
                latest[key] = row
        except (json.JSONDecodeError, KeyError):
            continue
    return latest


def _extract_bridge_ids_from_candidates(
    candidates: Sequence[Candidate], extra_notes: Sequence[str] = ()
) -> list[str]:
    bridge_ids: list[str] = []
    for note in extra_notes:
        if note.startswith("bridge_chunks:"):
            bridge_ids.extend(x for x in note.split(":", 1)[1].split(",") if x)
    # Consistent bridge detection across all strategies if graph-origin candidates appear.
    for cand in candidates:
        if any("bridge" in r for r in cand.reasons):
            if cand.chunk.chunk_id not in bridge_ids:
                bridge_ids.append(cand.chunk.chunk_id)
    return bridge_ids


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
            "doc_recall_at_k": _delta("doc_recall_at_k"),
            "retrieval_ms": _delta("retrieval_ms"),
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
    dataset_sha256: str = "",
    eval_context_relevance: bool = False,
    cr_sample_size: int = 0,
    judge_pace_s: float = 0.0,
    resume: bool = True,
    stop_on_quota: bool = True,
    experiment_id: str | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """Run resumable B1-B6 end-to-end evaluation with shared M4 safeguards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    manifest_path = out_dir / "manifest.json"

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

    judge_cfg_snapshot = (
        judge.judge_config_snapshot()
        if (judge is not None and hasattr(judge, "judge_config_snapshot"))
        else {"provider": judge.provider if judge else "none", "model": judge.model if judge else "none"}
    )
    gen_prompt_hash = _sha256_text(system_instructions_for_style(cfg.generation.answer_style))
    judge_prompt_hash = str(
        judge_cfg_snapshot.get("judge_prompt_sha256")
        or _sha256_text(
            JUDGE_SYSTEM_INSTRUCTIONS + ("\n" + CONTEXT_REL_SYSTEM_INSTRUCTIONS if eval_context_relevance else "")
        )
    )
    corpus_fp = compute_corpus_fingerprint(docs)
    query_ids = [q["query_id"] for q in eval_queries]

    fp_payload = {
        "dataset_sha256": dataset_sha256,
        "query_ids": query_ids,
        "corpus_fingerprint": corpus_fp,
        "index_config_fingerprint": build_stats["config_fingerprint"],
        "generator_provider": getattr(gen, "provider", "unknown"),
        "generator_model": getattr(gen, "model", "unknown"),
        "judge_config": judge_cfg_snapshot,
        "answer_style": cfg.generation.answer_style,
        "generation_prompt_sha256": gen_prompt_hash,
        "judge_prompt_sha256": judge_prompt_hash,
        "top_k": top_k,
        "eval_context_relevance": eval_context_relevance,
        "cr_sample_size": cr_sample_size,
        "engine_config": asdict(cfg),
    }
    exp_fp = _compute_experiment_fingerprint(fp_payload)
    exp_id = experiment_id or f"m6_5_{exp_fp[:12]}"

    # Strictly reject incompatible resume attempts AND legacy manifests missing experiment_fingerprint.
    if resume and (manifest_path.is_file() or results_path.is_file()):
        if not manifest_path.is_file():
            store.close()
            raise ValueError(
                "Incompatible resume rejected: results.jsonl exists without manifest.json. "
                "Use a new --out-dir or --no-resume."
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prev_fp = existing_manifest.get("experiment_fingerprint")
        if not prev_fp:
            store.close()
            raise ValueError(
                "Incompatible resume rejected: legacy manifest is missing experiment_fingerprint. "
                "Use a new --out-dir or --no-resume."
            )
        if prev_fp != exp_fp:
            store.close()
            raise ValueError(
                f"Incompatible resume rejected: existing experiment_fingerprint={prev_fp[:12]} "
                f"!= current={exp_fp[:12]}. Use a new --out-dir or --no-resume."
            )

    completed = _load_completed_rows(results_path) if resume else {}
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = dict(completed)

    bm25 = BM25Retriever(store)
    dense = DenseRetriever(store, vec_index, embedder)
    hybrid = HybridRRFRetriever([bm25, dense], k=cfg.budget.rrf_k)
    graph = GraphRetriever(store, kg)
    engine = AdaptiveRetrievalEngine(
        {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid, "graph": graph},
        knowledge_graph=kg,
        config=cfg,
    )

    cr_target_qids = (
        {q["query_id"] for q in eval_queries[:cr_sample_size]}
        if (eval_context_relevance and cr_sample_size > 0)
        else ({q["query_id"] for q in eval_queries} if eval_context_relevance else set())
    )
    quota_stopped = False
    try:
        for item in eval_queries:
            qid = item["query_id"]
            query = item["query"]
            gold_answer = item["gold_answer"]
            gold_doc_ids = item["gold_doc_ids"]
            qrels = {did: 1 for did in gold_doc_ids}

            for strat in STRATEGIES:
                key = (qid, strat)
                if key in completed:
                    continue

                p_start_iso = _utc_now_iso()
                ret_start_iso = p_start_iso
                t_ret0 = time.perf_counter()
                extra_notes: tuple[str, ...] = ()
                if strat == "bm25":
                    cands: Sequence[Candidate] = bm25.retrieve(query, top_k=top_k)
                    init_route, strategies_used, escalated = "bm25", ("bm25",), False
                    ops, ret_stop = 1, "completed"
                    assessment = engine.evidence_checker.assess(query, cands)
                    ret_abstained = not assessment.sufficient
                    suff_score: float | None = assessment.score
                elif strat == "dense":
                    cands = dense.retrieve(query, top_k=top_k)
                    init_route, strategies_used, escalated = "dense", ("dense",), False
                    ops, ret_stop = 1, "completed"
                    assessment = engine.evidence_checker.assess(query, cands)
                    ret_abstained = not assessment.sufficient
                    suff_score = assessment.score
                elif strat == "hybrid_rrf":
                    cands = hybrid.retrieve(query, top_k=top_k)
                    init_route, strategies_used, escalated = "hybrid_rrf", ("hybrid_rrf",), False
                    ops, ret_stop = 2, "completed"
                    assessment = engine.evidence_checker.assess(query, cands)
                    ret_abstained = not assessment.sufficient
                    suff_score = assessment.score
                elif strat == "graph":
                    cands = graph.retrieve(query, top_k=top_k)
                    init_route, strategies_used, escalated = "graph", ("graph",), False
                    ops, ret_stop = 1, "completed"
                    assessment = engine.evidence_checker.assess(query, cands)
                    ret_abstained = not assessment.sufficient
                    suff_score = assessment.score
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
                    ops, ret_stop = 3, "completed"
                    assessment = engine.evidence_checker.assess(query, cands)
                    ret_abstained = not assessment.sufficient
                    suff_score = assessment.score
                else:
                    rec = engine.run(query, top_k=top_k)
                    cands = rec.result.candidates
                    init_route = rec.result.trace.initial_route
                    strategies_used = rec.result.trace.strategies_used
                    escalated = rec.result.trace.escalated
                    ops = rec.retrieval_ops
                    ret_stop = rec.result.trace.stop_reason
                    ret_abstained = rec.result.abstained
                    suff_score = rec.result.trace.sufficiency_score
                    extra_notes = rec.result.trace.notes
                retrieval_ms = (time.perf_counter() - t_ret0) * 1000
                ret_end_iso = _utc_now_iso()

                strict_doc_ids = dedupe_preserve_order([c.chunk.doc_id for c in cands])[:top_k]
                doc_metrics = compute_query_metrics(strict_doc_ids, gold_doc_ids, qrels, k=top_k)

                bridge_ids = _extract_bridge_ids_from_candidates(cands, extra_notes)
                stage: dict[str, Any] = {
                    "context": None,
                    "evidence_text": "",
                    "post_prune_sufficient": False,
                    "post_prune_abstained": False,
                    "answer": None,
                    "citations": (),
                    "structural_citations_valid": False,
                    "invalid_citation_ids": (),
                    "abstained": True,
                    "stop_reason": ret_stop,
                    "generation_failed": False,
                    "generation_error": "",
                    "generation_error_type": "",
                    "generator_invoked": False,
                    "generation_ms": 0.0,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cache_hit": False,
                    "attempts": 0,
                    "estimated_cost_usd": 0.0,
                    "billing_status": BILLING_STATUS_UNVERIFIED,
                }
                gen_start_iso: str | None = None
                gen_end_iso: str | None = None
                if not ret_abstained:
                    gen_start_iso = _utc_now_iso()
                    stage = execute_grounded_stage(
                        query,
                        list(cands),
                        evidence_checker=engine.evidence_checker,
                        generator=gen,
                        context_config=cfg.context,
                        generation_config=cfg.generation,
                        bridge_chunk_ids=bridge_ids,
                    )
                    gen_end_iso = _utc_now_iso()
                    if stage["generation_error_type"] in {"QuotaExhaustedError", "BudgetExhaustedError"}:
                        if stop_on_quota:
                            quota_stopped = True

                answer: str | None = stage["answer"]
                citations: tuple[str, ...] = stage["citations"]
                abstained = bool(stage["abstained"])
                evidence_text = str(stage["evidence_text"])

                # Optional independent context-relevance check on predefined subset (incl. abstained queries).
                indep_cr: float | None = None
                indep_cr_evaluated = False
                indep_cr_attempts = 0
                indep_cr_pt = 0
                indep_cr_ct = 0
                if qid in cr_target_qids and judge is not None and cands:
                    ev_for_cr = evidence_text or "\n\n".join(
                        f"[{c.chunk.chunk_id}] {c.chunk.text}" for c in cands[:top_k]
                    )
                    try:
                        cr_val, _, cr_att, cr_hit, cr_pt, cr_ct = judge.judge_context_relevance(
                            question=query, evidence_text=ev_for_cr
                        )
                        indep_cr = cr_val
                        indep_cr_evaluated = cr_val is not None
                        indep_cr_attempts = cr_att
                        if not cr_hit:
                            indep_cr_pt = int(cr_pt or 0)
                            indep_cr_ct = int(cr_ct or 0)
                        if judge_pace_s > 0.0 and not cr_hit and cr_val is not None:
                            time.sleep(judge_pace_s)
                    except (QuotaExhaustedError, BudgetExhaustedError):
                        if stop_on_quota:
                            quota_stopped = True
                    except Exception:
                        pass

                # Independent blinded judge (strategy label is NEVER passed).
                if abstained or answer is None:
                    judge_ev = JudgeEvaluation(
                        judge_provider=judge.provider if judge else "none",
                        judge_model=judge.model if judge else "none",
                        status="abstained",
                        context_relevance=indep_cr,
                    )
                elif judge is None:
                    judge_ev = JudgeEvaluation(
                        judge_provider="none",
                        judge_model="none",
                        status="unjudged",
                        context_relevance=indep_cr,
                    )
                else:
                    try:
                        judge_ev = judge.judge(
                            question=query,
                            evidence_text=evidence_text,
                            answer=answer,
                            citations=citations,
                        )
                        if judge_pace_s > 0.0 and not judge_ev.cache_hit and judge_ev.status == "ok":
                            time.sleep(judge_pace_s)
                    except (QuotaExhaustedError, BudgetExhaustedError) as exc:
                        judge_ev = JudgeEvaluation(
                            judge_provider=judge.provider,
                            judge_model=judge.model,
                            status="failed",
                            context_relevance=indep_cr,
                            error=f"{type(exc).__name__}:{exc}",
                        )
                        if stop_on_quota:
                            quota_stopped = True
                    except Exception as exc:
                        judge_ev = JudgeEvaluation(
                            judge_provider=judge.provider,
                            judge_model=judge.model,
                            status="failed",
                            context_relevance=indep_cr,
                            error=f"{type(exc).__name__}:{exc}",
                        )

                gen_pt = int(stage["prompt_tokens"] or 0)
                gen_ct = int(stage["completion_tokens"] or 0)
                gen_hit = bool(stage["cache_hit"])
                j_pt = int(judge_ev.prompt_tokens or 0)
                j_ct = int(judge_ev.completion_tokens or 0)
                j_hit = bool(judge_ev.cache_hit)

                logical_pt = gen_pt + j_pt + indep_cr_pt
                logical_ct = gen_ct + j_ct + indep_cr_ct
                api_pt = (0 if gen_hit else gen_pt) + (0 if j_hit else j_pt) + indep_cr_pt
                api_ct = (0 if gen_hit else gen_ct) + (0 if j_hit else j_ct) + indep_cr_ct

                p_end_iso = _utc_now_iso()
                span_timings: dict[str, tuple[str, str]] = {
                    "retrieval": (ret_start_iso, ret_end_iso),
                }
                if gen_start_iso and gen_end_iso:
                    span_timings["generation"] = (gen_start_iso, gen_end_iso)

                ctx_obj = stage["context"]
                run_id = tr.trace_pipeline_run(
                    query=query,
                    strategy=strat,
                    initial_route=init_route,
                    strategies_used=strategies_used,
                    escalated=escalated,
                    sufficiency_score=suff_score,
                    abstained=abstained,
                    stop_reason=str(stage["stop_reason"]),
                    retrieval_ms=retrieval_ms,
                    generation_ms=float(stage["generation_ms"]),
                    citations=citations,
                    experiment_id=exp_id,
                    generator_model=getattr(gen, "model", ""),
                    judge_model=judge.model if judge else "",
                    prompt_tokens=gen_pt or None,
                    completion_tokens=gen_ct or None,
                    context_chunk_count=len(ctx_obj.chunks) if ctx_obj else 0,
                    context_dropped_count=len(ctx_obj.dropped_chunk_ids) if ctx_obj else 0,
                    context_tokens=(ctx_obj.evidence_tokens + ctx_obj.overhead_tokens) if ctx_obj else 0,
                    context_sufficient=ctx_obj.sufficient if ctx_obj else False,
                    structural_citations_valid=bool(stage["structural_citations_valid"])
                    if stage["generator_invoked"]
                    else None,
                    invalid_citation_ids=tuple(stage["invalid_citation_ids"]),
                    retrieval_ops=ops,
                    cache_hit=gen_hit,
                    traffic_type="offline_evaluation",
                    parent_start_time=p_start_iso,
                    parent_end_time=p_end_iso,
                    span_timings=span_timings,
                    metadata={"query_id": qid, "answer_style": cfg.generation.answer_style, "judge_status": judge_ev.status},
                )
                if run_id and judge_ev.status == "ok":
                    tr.attach_feedback(
                        run_id,
                        {
                            "context_relevance": judge_ev.context_relevance,
                            "faithfulness": judge_ev.faithfulness,
                            "answer_relevance": judge_ev.answer_relevance,
                            "semantic_citation_support": judge_ev.semantic_citation_support,
                            "det_structural_citations_valid": 1.0 if stage["structural_citations_valid"] else 0.0,
                        },
                        comment=judge_ev.explanation,
                    )

                row = {
                    "experiment_id": exp_id,
                    "query_id": qid,
                    "query_type": item.get("query_type", "hotpot"),
                    "strategy": strat,
                    "answer_style": cfg.generation.answer_style,
                    "initial_route": init_route,
                    "strategies_used": list(strategies_used),
                    "escalated": escalated,
                    "retrieval_ops": ops,
                    "stop_reason": str(stage["stop_reason"]),
                    "sufficiency_score": suff_score,
                    "post_prune_abstained": bool(stage["post_prune_abstained"]),
                    "abstained": abstained,
                    "answer": answer,
                    "citations": list(citations),
                    "structural_citations_valid": bool(stage["structural_citations_valid"]),
                    "generation_failed": bool(stage["generation_failed"]),
                    "generation_error": str(stage["generation_error"]),
                    "generator_cache_hit": gen_hit,
                    "generator_attempts": int(stage["attempts"]),
                    "judge_cache_hit": j_hit,
                    "judge_attempts": int(judge_ev.attempts) + indep_cr_attempts,
                    "answer_em": exact_match(answer, gold_answer) if answer is not None else None,
                    "answer_f1": token_f1(answer, gold_answer) if answer is not None else None,
                    "doc_recall_at_k": doc_metrics["recall_at_k"],
                    "doc_all_evidence_recall": doc_metrics["all_evidence_recall"],
                    "judge_status": judge_ev.status,
                    "context_relevance": judge_ev.context_relevance,
                    "independent_context_relevance": indep_cr,
                    "indep_cr_evaluated": indep_cr_evaluated,
                    "faithfulness": judge_ev.faithfulness,
                    "answer_relevance": judge_ev.answer_relevance,
                    "semantic_citation_support": judge_ev.semantic_citation_support,
                    "judge_explanation": judge_ev.explanation,
                    "judge_error": judge_ev.error,
                    "retrieval_ms": round(retrieval_ms, 3),
                    "generation_ms": round(float(stage["generation_ms"]), 3),
                    "judge_ms": round(judge_ev.latency_ms, 3),
                    "total_ms": round(retrieval_ms + float(stage["generation_ms"]), 3),
                    "logical_prompt_tokens": logical_pt,
                    "logical_completion_tokens": logical_ct,
                    "api_prompt_tokens": api_pt,
                    "api_completion_tokens": api_ct,
                    "estimated_cost_usd": round(float(stage["estimated_cost_usd"]) + float(judge_ev.estimated_cost_usd), 6),
                    "billing_status": BILLING_STATUS_UNVERIFIED,
                    "langsmith_run_id": run_id,
                    "gold_doc_ids": gold_doc_ids,
                }
                rows_by_key[key] = row
                # Persist incrementally so quota stops remain resumable.
                with open(results_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()

                if quota_stopped:
                    break
            if quota_stopped:
                break
    finally:
        store.close()

    # Rewrite clean deduplicated results.jsonl keeping latest record per (query_id, strategy).
    all_rows = [rows_by_key[k] for k in sorted(rows_by_key)]
    with open(results_path, "w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    by_strategy = {
        s: aggregate_e2e_rows([r for r in all_rows if r["strategy"] == s]) for s in STRATEGIES
    }
    commit_sha, dirty = _git_info()
    gen_budget_snap = gen.budget.snapshot() if getattr(gen, "budget", None) is not None else None
    judge_budget_snap = judge.budget.snapshot() if (judge and getattr(judge, "budget", None) is not None) else None

    indep_rows = [r for r in all_rows if r.get("indep_cr_evaluated")]
    indep_abstained = [r for r in indep_rows if r.get("abstained")]
    indep_summary = {
        "count": len(indep_rows),
        "abstained_count": len(indep_abstained),
        "mean_all": round(sum(float(r["independent_context_relevance"]) for r in indep_rows) / len(indep_rows), 4)
        if indep_rows
        else None,
        "mean_abstained": round(
            sum(float(r["independent_context_relevance"]) for r in indep_abstained) / len(indep_abstained), 4
        )
        if indep_abstained
        else None,
        "note": "Evaluated independently of generation success; separate from context_relevance on judged answers.",
    }

    summary = {
        "experiment_id": exp_id,
        "experiment_fingerprint": exp_fp,
        "answer_style": cfg.generation.answer_style,
        "query_count": len(eval_queries),
        "rows_recorded": len(all_rows),
        "quota_stopped": quota_stopped,
        "billing_status": BILLING_STATUS_UNVERIFIED,
        "budget_snapshots": {
            "generator": gen_budget_snap,
            "judge": judge_budget_snap,
        },
        "balanced_common_subset": _balanced_common_summary(all_rows),
        "independent_context_relevance_subset": indep_summary,
        "by_strategy": by_strategy,
        "paired_vs_hybrid_rrf": _paired_summary(all_rows, baseline="hybrid_rrf"),
    }
    manifest = {
        "experiment_id": exp_id,
        "experiment_fingerprint": exp_fp,
        "fingerprint_payload": fp_payload,
        "commit_sha": commit_sha,
        "dirty_worktree": dirty,
        "command": command or " ".join(sys.argv),
        "generator_provider": getattr(gen, "provider", "unknown"),
        "generator_model": getattr(gen, "model", "unknown"),
        "judge_config": judge_cfg_snapshot,
        "judge_provider": judge.provider if judge else "none",
        "judge_model": judge.model if judge else "none",
        "langsmith_enabled": tr.enabled,
        "langsmith_project": tr.project if tr.enabled else None,
        "langsmith_run_count": len(tr.emitted_run_ids),
        "langsmith_error_count": len(tr.errors),
        "top_k": top_k,
        "corpus_fingerprint": corpus_fp,
        "index_config_fingerprint": build_stats["config_fingerprint"],
        "generation_prompt_sha256": gen_prompt_hash,
        "judge_prompt_sha256": judge_prompt_hash,
        "query_ids": query_ids,
        "engine_config": asdict(cfg),
        "platform": {
            "system": platform.system(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
        },
        "limitations": [
            "Fresh HotpotQA subset is pooled distractor context, not full Wikipedia open-domain retrieval.",
            "Failed, unjudged, and abstained queries are excluded from conditional means; unconditional_quality counts unanswered rows as 0.0.",
            "grounded_answer_coverage measures answered + valid citations + faithfulness>=0.7, NOT reference-answer correctness.",
            "Estimated cost uses configured rates only; verify actual charges on provider dashboards.",
            "Do not compare cached generation/judge latency against uncached latency.",
            "Structural citation validity does not guarantee semantic factual entailment.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Run M6.5 end-to-end RAG evaluation (B1-B6).")
    parser.add_argument("--data-path", type=Path, default=Path("data/hotpot_dev_distractor_v1.json"))
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--answer-style", choices=("grounded", "short_span"), default="grounded")
    parser.add_argument("--eval-context-relevance", action="store_true")
    parser.add_argument("--cr-sample-size", type=int, default=0, help="Predefined query count for independent context relevance.")
    parser.add_argument("--predetermined-manifest", type=Path, default=None, help="Reuse exact query_ids from a prior manifest.")
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--judge-reasoning-format", default="parsed")
    parser.add_argument("--judge-pace-s", type=float, default=0.0, help="Sleep seconds after uncached judge call (e.g. 6.5 for Groq 10 RPM).")
    parser.add_argument("--generator", choices=("mock", "gemini"), default="mock")
    parser.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    parser.add_argument("--judge", choices=("none", "groq"), default="none")
    parser.add_argument("--groq-model", default=os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    parser.add_argument("--langsmith", action="store_true", help="Enable opt-in LangSmith base tracing.")
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/indexes/hotpot_m6_5_fresh"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/m6_5_hotpot_eval"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/api_cache"))
    parser.add_argument("--max-calls", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=300_000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dataset_sha = _file_sha256(args.data_path)
    if args.predetermined_manifest is not None:
        pm = json.loads(args.predetermined_manifest.read_text(encoding="utf-8"))
        docs, eval_queries = load_predetermined_hotpotqa_subset(args.data_path, pm["query_ids"])
    else:
        excluded = load_excluded_query_ids(
            [
                Path("artifacts/m5_hotpot_pilot/manifest.json"),
                Path("artifacts/m5v2_hotpot_pilot/manifest.json"),
                Path("artifacts/m6v2_hotpot_ablation_ext/manifest.json"),
                Path("artifacts/m6_5_hotpot_pilot_10/manifest.json"),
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

    cfg = EngineConfig(
        budget=EngineBudgetConfig(top_k=args.top_k, max_retrieval_ops=3),
        context=ContextConfig(max_context_tokens=1536, prompt_overhead_tokens=160, reserved_output_tokens=256),
        generation=GenerationConfig(
            provider=args.generator,
            model=args.gemini_model if args.generator == "gemini" else "mock-grounded-v1",
            answer_style=args.answer_style,
        ),
    )
    generator: LLMGenerator = (
        GeminiGenerator(model=args.gemini_model, cache=cache, budget=gen_budget)
        if args.generator == "gemini"
        else MockGroundedGenerator()
    )
    judge: GroqJudge | None = (
        GroqJudge(
            model=args.groq_model,
            max_output_tokens=args.judge_max_tokens,
            reasoning_effort=None if args.judge_reasoning_effort == "none" else args.judge_reasoning_effort,
            reasoning_format=None if args.judge_reasoning_format == "none" else args.judge_reasoning_format,
            cache=cache,
            budget=judge_budget,
        )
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
        engine_config=cfg,
        dataset_sha256=dataset_sha,
        eval_context_relevance=args.eval_context_relevance,
        cr_sample_size=args.cr_sample_size,
        judge_pace_s=args.judge_pace_s,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    if summary.get("quota_stopped"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
