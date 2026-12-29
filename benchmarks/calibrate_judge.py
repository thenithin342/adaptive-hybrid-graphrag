"""Controlled 14-case judge calibration harness for GroqJudge (M6.5).

Uses author-defined synthetic rubric bands (NOT independent human crowd labels).
Reports exact band agreements and every disagreement honestly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from graphrag.env import load_dotenv
from graphrag.providers import APIBudget, DEFAULT_GROQ_MODEL, DiskResponseCache, GroqJudge


def score_to_band(score: float | None) -> str:
    if score is None:
        return "none"
    if score >= 0.75:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def run_calibration(
    cases_path: Path,
    out_path: Path,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    cache_dir: Path = Path("artifacts/api_cache"),
) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    judge = GroqJudge(
        model=model,
        cache=DiskResponseCache(cache_dir),
        budget=APIBudget(max_calls=40, max_total_tokens=80_000),
    )

    results: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    checks_total = 0
    checks_matched = 0

    for c in cases:
        ev = judge.judge(
            question=c["question"],
            evidence_text=c["evidence"],
            answer=c["answer"],
            citations=tuple(c.get("citations", [])),
        )
        if not ev.cache_hit and ev.status == "ok":
            # Respect Groq free-tier 10 RPM cap cleanly.
            time.sleep(6.5)
        row: dict[str, Any] = {
            "case_id": c["case_id"],
            "category": c["category"],
            "status": ev.status,
            "faithfulness": ev.faithfulness,
            "answer_relevance": ev.answer_relevance,
            "semantic_citation_support": ev.semantic_citation_support,
            "context_relevance": ev.context_relevance,
            "explanation": ev.explanation,
            "cache_hit": ev.cache_hit,
            "attempts": ev.attempts,
            "error": ev.error,
        }
        if c.get("expected_status") == "abstained":
            checks_total += 1
            if ev.status == "abstained":
                checks_matched += 1
            else:
                disagreements.append({"case_id": c["case_id"], "metric": "status", "expected": "abstained", "actual": ev.status})
        else:
            for metric, exp_key, actual_val in (
                ("faithfulness", "expected_faithfulness_band", ev.faithfulness),
                ("answer_relevance", "expected_answer_rel_band", ev.answer_relevance),
                ("semantic_citation_support", "expected_citation_band", ev.semantic_citation_support),
            ):
                exp_band = c[exp_key]
                act_band = score_to_band(actual_val)
                checks_total += 1
                if act_band == exp_band:
                    checks_matched += 1
                else:
                    disagreements.append(
                        {
                            "case_id": c["case_id"],
                            "category": c["category"],
                            "metric": metric,
                            "expected_band": exp_band,
                            "actual_band": act_band,
                            "actual_score": actual_val,
                            "explanation": ev.explanation[:200],
                        }
                    )
        results.append(row)

    summary = {
        "judge_model": model,
        "rubric_note": "Controlled author-defined synthetic bands (NOT independent human crowd annotations).",
        "cases_total": len(cases),
        "checks_total": checks_total,
        "checks_matched": checks_matched,
        "band_agreement_rate": round(checks_matched / checks_total, 4) if checks_total else 0.0,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "budget": judge.budget.snapshot() if judge.budget else None,
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    load_dotenv(".env")
    p = argparse.ArgumentParser(description="Run 14-case GroqJudge calibration harness.")
    p.add_argument("--cases", type=Path, default=Path("tests/fixtures/judge_calibration_cases.json"))
    p.add_argument("--out", type=Path, default=Path("artifacts/m6_5_judge_calibration/summary.json"))
    p.add_argument("--model", default=DEFAULT_GROQ_MODEL)
    args = p.parse_args()
    summary = run_calibration(args.cases, args.out, model=args.model)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "judge_model",
                    "cases_total",
                    "checks_total",
                    "checks_matched",
                    "band_agreement_rate",
                    "disagreement_count",
                    "disagreements",
                    "budget",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
