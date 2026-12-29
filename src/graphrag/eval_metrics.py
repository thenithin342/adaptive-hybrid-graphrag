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
    cost_usd: float = 0.0
    error: str = ""
    cache_hit: bool = False


def _mean_present(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(statistics.mean(vals), 4) if vals else None


def aggregate_e2e_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate end-to-end evaluation rows WITHOUT turning failed/abstained into zero."""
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

    # Overall task success: answered, structurally valid citations, and faithfulness >= 0.7 (if judged).
    task_successes = sum(
        1
        for r in answered
        if r.get("structural_citations_valid", False)
        and (r.get("faithfulness") is not None and float(r["faithfulness"]) >= 0.7)
    )

    total_prompt_tokens = sum(int(r.get("total_prompt_tokens") or 0) for r in rows)
    total_completion_tokens = sum(int(r.get("total_completion_tokens") or 0) for r in rows)
    total_cost_usd = round(sum(float(r.get("total_cost_usd") or 0.0) for r in rows), 6)

    return {
        "count": total,
        "generation_coverage": round(len(answered) / total, 4),
        "abstention_count": len(abstained),
        "abstention_rate": round(len(abstained) / total, 4),
        "generation_failed_count": len(gen_failed),
        "judge_ok_count": len(judged_ok),
        "judge_failed_count": len(judge_failed),
        "unjudged_count": len(unjudged),
        "structural_citation_valid_rate_on_answered": round(
            len(struct_valid) / len(answered), 4
        )
        if answered
        else None,
        "conditional_quality": {
            "answer_em": _mean_present(answered, "answer_em"),
            "answer_f1": _mean_present(answered, "answer_f1"),
            "context_relevance": _mean_present(judged_ok, "context_relevance"),
            "faithfulness": _mean_present(judged_ok, "faithfulness"),
            "answer_relevance": _mean_present(judged_ok, "answer_relevance"),
            "semantic_citation_support": _mean_present(judged_ok, "semantic_citation_support"),
        },
        "overall_task_success_rate": round(task_successes / total, 4) if judged_ok else None,
        "latency_total": _latency_summary([float(r.get("total_ms", 0.0)) for r in rows]),
        "latency_retrieval": _latency_summary([float(r.get("retrieval_ms", 0.0)) for r in rows]),
        "latency_generation": _latency_summary([float(r.get("generation_ms", 0.0)) for r in answered]),
        "tokens": {
            "prompt": total_prompt_tokens,
            "completion": total_completion_tokens,
            "total": total_prompt_tokens + total_completion_tokens,
        },
        "total_cost_usd": total_cost_usd,
        "api_errors": len(gen_failed) + len(judge_failed),
    }
