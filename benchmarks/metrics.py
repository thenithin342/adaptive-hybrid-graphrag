"""Pure, deterministic retrieval and abstention metrics for M5 benchmarks."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


def dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float | None:
    """Fraction of gold relevant docs retrieved in top-k unique docs.

    Returns None when gold_ids is empty (unanswerable/no-judgment query).
    """
    gold = set(gold_ids)
    if not gold or k <= 0:
        return None
    top = set(dedupe_preserve_order(retrieved_ids)[:k])
    return len(gold & top) / len(gold)


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float | None:
    """Reciprocal rank of the first relevant doc within top-k unique docs (0 if absent)."""
    gold = set(gold_ids)
    if not gold or k <= 0:
        return None
    for rank, doc_id in enumerate(dedupe_preserve_order(retrieved_ids)[:k], start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
) -> float | None:
    """Normalized Discounted Cumulative Gain @ K supporting binary or graded qrels.

    Returns None when no document has positive relevance (> 0) in qrels.
    """
    positive = [rel for rel in qrels.values() if rel > 0]
    if not positive or k <= 0:
        return None
    top = dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(top, start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)
    ideal_rels = sorted(positive, reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    return dcg / idcg if idcg > 0.0 else 0.0


def all_evidence_recall(
    retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int
) -> float | None:
    """1.0 iff every gold supporting doc appears within top-k unique docs."""
    gold = set(gold_ids)
    if not gold or k <= 0:
        return None
    top = set(dedupe_preserve_order(retrieved_ids)[:k])
    return 1.0 if gold <= top else 0.0


def supporting_document_f1(
    retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int
) -> tuple[float, float, float] | None:
    """Return (precision, recall, f1) over unique top-k supporting document IDs.

    Document-level proxy only (not sentence-level supporting-fact provenance).
    """
    gold = set(gold_ids)
    if not gold or k <= 0:
        return None
    top = set(dedupe_preserve_order(retrieved_ids)[:k])
    if not top:
        return 0.0, 0.0, 0.0
    hits = len(gold & top)
    precision = hits / len(top)
    recall = hits / len(gold)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (p / 100.0) * (len(ordered) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return float(ordered[low])
    weight = pos - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def latency_summary(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(values_ms), 3),
        "median_ms": round(statistics.median(values_ms), 3),
        "p95_ms": round(percentile(values_ms, 95.0), 3),
    }


def compute_query_metrics(
    retrieved_doc_ids: Sequence[str],
    gold_doc_ids: Sequence[str],
    qrels: Mapping[str, int],
    *,
    k: int,
) -> dict[str, float | None]:
    sd = supporting_document_f1(retrieved_doc_ids, gold_doc_ids, k)
    return {
        "recall_at_k": recall_at_k(retrieved_doc_ids, gold_doc_ids, k),
        "mrr_at_k": mrr_at_k(retrieved_doc_ids, gold_doc_ids, k),
        "ndcg_at_k": ndcg_at_k(retrieved_doc_ids, qrels, k),
        "all_evidence_recall": all_evidence_recall(retrieved_doc_ids, gold_doc_ids, k),
        "supporting_precision": sd[0] if sd is not None else None,
        "supporting_recall": sd[1] if sd is not None else None,
        "supporting_document_f1": sd[2] if sd is not None else None,
    }


def _mean_non_null(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(statistics.mean(vals), 4) if vals else None


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query benchmark rows separating raw retrieval from abstention."""
    total = len(rows)
    if total == 0:
        return {"count": 0}

    answerable = [r for r in rows if r.get("answerable", False)]
    unanswerable = [r for r in rows if not r.get("answerable", False)]
    false_abstentions = sum(1 for r in answerable if r.get("policy_abstained", r.get("abstained", False)))
    false_acceptances = sum(1 for r in unanswerable if not r.get("policy_abstained", r.get("abstained", False)))
    accepted_missing_ev = sum(
        1
        for r in answerable
        if not r.get("policy_abstained", r.get("abstained", False))
        and r.get("recall_at_k") is not None
        and float(r["recall_at_k"]) < 1.0
    )
    overruns = sum(1 for r in rows if r.get("budget_exceeded", False))
    escalated = sum(1 for r in rows if r.get("escalated", False))
    expanded_cases = sum(1 for r in rows if r.get("expanded_context_used", False))
    route_counts = dict(sorted(Counter(str(r.get("initial_route", "")) for r in rows).items()))
    stop_counts = dict(sorted(Counter(str(r.get("stop_reason", "")) for r in rows).items()))

    return {
        "count": total,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "strict_top_k": {
            "recall_at_k": _mean_non_null(answerable, "recall_at_k"),
            "mrr_at_k": _mean_non_null(answerable, "mrr_at_k"),
            "ndcg_at_k": _mean_non_null(answerable, "ndcg_at_k"),
            "all_evidence_recall": _mean_non_null(answerable, "all_evidence_recall"),
            "supporting_document_f1": _mean_non_null(answerable, "supporting_document_f1"),
        },
        "expanded_context": {
            "expanded_cases": expanded_cases,
            "recall_at_k": _mean_non_null(answerable, "expanded_recall_at_k"),
            "all_evidence_recall": _mean_non_null(answerable, "expanded_all_evidence_recall"),
            "supporting_document_f1": _mean_non_null(answerable, "expanded_supporting_document_f1"),
        },
        "abstention_policy": {
            "false_abstentions": false_abstentions,
            "false_abstention_rate": round(false_abstentions / len(answerable), 4)
            if answerable
            else None,
            "false_acceptances": false_acceptances,
            "false_acceptance_rate": round(false_acceptances / len(unanswerable), 4)
            if unanswerable
            else None,
            "accepted_missing_evidence": accepted_missing_ev,
            "accepted_missing_evidence_rate": round(accepted_missing_ev / len(answerable), 4)
            if answerable
            else None,
        },
        "avg_retrieved_chunks": round(
            statistics.mean(float(r.get("retrieved_chunk_count", 0)) for r in rows), 3
        ),
        "avg_unique_docs": round(
            statistics.mean(float(r.get("unique_doc_count", 0)) for r in rows), 3
        ),
        "latency": latency_summary([float(r["latency_ms"]) for r in rows]),
        "avg_retrieval_ops": round(
            statistics.mean(float(r.get("retrieval_ops", 0)) for r in rows), 3
        ),
        "escalation_rate": round(escalated / total, 4),
        "budget_overruns": overruns,
        "initial_routes": route_counts,
        "stop_reasons": stop_counts,
    }
