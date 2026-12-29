"""RAG Triad, reference-based EM/token-F1, and conditional aggregation metrics."""

from __future__ import annotations

import re
import statistics
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _latency_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(float(v) for v in values)
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "mean_ms": round(statistics.mean(ordered), 2),
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
    }


def normalize_answer(text: str) -> str:
    """Standard QA normalization: lowercase, strip punctuation/articles, collapse spaces."""
    low = (text or "").lower()
    no_punct = low.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def exact_match(prediction: str | None, reference: str | None) -> float | None:
    if prediction is None or reference is None:
        return None
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str | None, reference: str | None) -> float | None:
    if prediction is None or reference is None:
        return None
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(reference).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class JudgeEvaluation:
    """Structured output returned by an independent LLM judge (e.g., Groq)."""

    judge_provider: str
    judge_model: str
    status: str  # "ok", "abstained", "failed", "unjudged"
    context_relevance: float | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    semantic_citation_support: float | None = None
    explanation: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float = 0.0
    cost_usd: float = 0.0  # legacy alias for estimated_cost_usd
    error: str = ""
    cache_hit: bool = False
    attempts: int = 0
    billing_status: str = "unverified_check_provider_dashboard"


def _mean_present(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(statistics.mean(vals), 4) if vals else None


def _mean_unconditional(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """Average metric across ALL rows, counting missing/unanswered rows as 0.0."""
    if not rows:
        return None
    total = 0.0
    for r in rows:
        val = r.get(key)
        if not r.get("abstained", False) and r.get("answer") is not None and val is not None:
            total += float(val)
    return round(total / len(rows), 4)


def aggregate_e2e_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate end-to-end evaluation rows with explicit conditional vs unconditional views.

    - `conditional_quality`: EM/F1 over answered rows; RAG Triad over `judge_status=='ok'` ONLY.
      Failed, unjudged, and abstained rows are NEVER turned into 0.0 in conditional means.
    - `unconditional_quality`: EM/F1 over ALL rows counting unanswered/failed rows as 0.0.
    - `grounded_answer_coverage`: fraction of all queries that were answered with structurally
      valid citations and faithfulness >= 0.7 (NOT reference-answer correctness).
    - Separates logical tokens (incl. cache hits), actual API-consumed tokens (uncached attempts),
      configured-rate estimated cost, and unverified provider billing.
    """
    total = len(rows)
    if total == 0:
        return {"count": 0}

    abstained = [r for r in rows if r.get("abstained", False)]
    answered = [r for r in rows if not r.get("abstained", False) and r.get("answer") is not None]
    judged_ok = [r for r in rows if r.get("judge_status") == "ok"]
    judge_failed = [r for r in rows if r.get("judge_status") == "failed"]
    unjudged = [r for r in rows if r.get("judge_status") == "unjudged"]
    gen_failed = [r for r in rows if r.get("generation_failed", False)]
    struct_valid = [r for r in answered if r.get("structural_citations_valid", False)]

    # Grounded answer coverage: answered + structurally valid citations + faithfulness >= 0.7.
    # Does NOT measure reference-answer correctness (see unconditional_quality.answer_em/f1).
    grounded_covered = sum(
        1
        for r in answered
        if r.get("structural_citations_valid", False)
        and (r.get("faithfulness") is not None and float(r["faithfulness"]) >= 0.7)
    )

    # Context relevance may be evaluated independently of generation success.
    ctx_rel_rows = [r for r in rows if r.get("context_relevance") is not None]

    # Separate logical tokens (including cache hits) from actual API-consumed tokens.
    logical_prompt = sum(
        int(r.get("logical_prompt_tokens", r.get("total_prompt_tokens") or 0) or 0) for r in rows
    )
    logical_comp = sum(
        int(r.get("logical_completion_tokens", r.get("total_completion_tokens") or 0) or 0)
        for r in rows
    )
    has_api_tok_fields = any(
        "api_prompt_tokens" in r or "api_completion_tokens" in r for r in rows
    )
    api_prompt = (
        sum(int(r.get("api_prompt_tokens") or 0) for r in rows)
        if has_api_tok_fields
        else logical_prompt
    )
    api_comp = (
        sum(int(r.get("api_completion_tokens") or 0) for r in rows)
        if has_api_tok_fields
        else logical_comp
    )
    estimated_cost = round(
        sum(float(r.get("estimated_cost_usd", r.get("total_cost_usd") or 0.0) or 0.0) for r in rows),
        6,
    )

    gen_cache_hits = sum(1 for r in rows if r.get("generator_cache_hit") is True)
    judge_cache_hits = sum(1 for r in rows if r.get("judge_cache_hit") is True)
    gen_attempts = sum(int(r.get("generator_attempts") or 0) for r in rows)
    judge_attempts = sum(int(r.get("judge_attempts") or 0) for r in rows)

    gen_uncached_ms = [
        float(r.get("generation_ms", 0.0))
        for r in answered
        if r.get("generator_cache_hit") is False
    ]
    gen_cached_ms = [
        float(r.get("generation_ms", 0.0))
        for r in answered
        if r.get("generator_cache_hit") is True
    ]
    judge_uncached_ms = [
        float(r.get("judge_ms", 0.0))
        for r in judged_ok
        if r.get("judge_cache_hit") is False
    ]
    judge_cached_ms = [
        float(r.get("judge_ms", 0.0))
        for r in judged_ok
        if r.get("judge_cache_hit") is True
    ]

    return {
        "count": total,
        "generation_coverage": round(len(answered) / total, 4),
        "abstention_count": len(abstained),
        "abstention_rate": round(len(abstained) / total, 4),
        "generation_failed_count": len(gen_failed),
        "generation_failed_rate": round(len(gen_failed) / total, 4),
        "judge_ok_count": len(judged_ok),
        "judge_failed_count": len(judge_failed),
        "judge_failed_rate": round(len(judge_failed) / total, 4),
        "unjudged_count": len(unjudged),
        "unjudged_rate": round(len(unjudged) / total, 4),
        "structural_citation_valid_rate_on_answered": round(
            len(struct_valid) / len(answered), 4
        )
        if answered
        else None,
        "grounded_answer_coverage": round(grounded_covered / total, 4) if judged_ok else None,
        "conditional_quality": {
            "answer_em": _mean_present(answered, "answer_em"),
            "answer_f1": _mean_present(answered, "answer_f1"),
            "context_relevance": _mean_present(ctx_rel_rows, "context_relevance"),
            "faithfulness": _mean_present(judged_ok, "faithfulness"),
            "answer_relevance": _mean_present(judged_ok, "answer_relevance"),
            "semantic_citation_support": _mean_present(judged_ok, "semantic_citation_support"),
        },
        "unconditional_quality": {
            "answer_em": _mean_unconditional(rows, "answer_em"),
            "answer_f1": _mean_unconditional(rows, "answer_f1"),
            "note": "Counts abstained/unanswered/failed questions as 0.0 over all rows.",
        },
        "retrieval_doc_metrics": {
            "recall_at_k": _mean_present(rows, "doc_recall_at_k"),
            "all_evidence_recall": _mean_present(rows, "doc_all_evidence_recall"),
        },
        "latency_total": _latency_summary([float(r.get("total_ms", 0.0)) for r in rows]),
        "latency_retrieval": _latency_summary([float(r.get("retrieval_ms", 0.0)) for r in rows]),
        "latency_generation": _latency_summary([float(r.get("generation_ms", 0.0)) for r in answered]),
        "latency_generation_uncached": _latency_summary(gen_uncached_ms),
        "latency_generation_cached": _latency_summary(gen_cached_ms),
        "latency_judge_uncached": _latency_summary(judge_uncached_ms),
        "latency_judge_cached": _latency_summary(judge_cached_ms),
        "cache_stats": {
            "generator_cache_hits": gen_cache_hits,
            "judge_cache_hits": judge_cache_hits,
            "generator_attempts": gen_attempts,
            "judge_attempts": judge_attempts,
        },
        "logical_tokens": {
            "prompt": logical_prompt,
            "completion": logical_comp,
            "total": logical_prompt + logical_comp,
        },
        "api_consumed_tokens": {
            "prompt": api_prompt,
            "completion": api_comp,
            "total": api_prompt + api_comp,
            "note": "Tokens reported on uncached network attempts only."
            if has_api_tok_fields
            else "Fallback to logical_tokens (per-row API token fields absent).",
        },
        "estimated_cost_usd": estimated_cost,
        "billing_status": "unverified_check_provider_dashboard",
        "billing_note": "Estimated from configured rates; verify actual charges on provider dashboards.",
        "api_errors": len(gen_failed) + len(judge_failed),
    }
