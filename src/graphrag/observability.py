"""Optional LangSmith REST tracer (no LangChain rewrite) and bounded async OnlineEvaluator."""

from __future__ import annotations

import json
import os
import queue
import random
import threading
import urllib.request
import uuid
from typing import Any

from graphrag.env import redact_secrets
from graphrag.providers import APIBudget, GroqJudge

LANGSMITH_API_URL = "https://api.smith.langchain.com"


def sanitize_for_trace(value: Any) -> Any:
    """Recursively redact secrets from metadata/inputs/outputs before tracing."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): sanitize_for_trace(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_trace(v) for v in value]
    return value


class LangSmithTracer:
    """Lightweight opt-in LangSmith base-trace emitter using REST API only.

    Disabled by default unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY is set.
    Never enables billable retention or hosted evaluators. Failure-isolated.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        project: str | None = None,
        api_key_env: str = "LANGSMITH_API_KEY",
        timeout_s: float = 5.0,
    ) -> None:
        env_flag = os.environ.get("LANGSMITH_TRACING", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        self._api_key_env = api_key_env
        self.project = project or os.environ.get("LANGSMITH_PROJECT", "adaptive-hybrid-graphrag")
        self.timeout_s = timeout_s
        has_key = bool(os.environ.get(self._api_key_env, "").strip())
        self.enabled = (env_flag if enabled is None else enabled) and has_key
        self.errors: list[str] = []

    def _post(self, path: str, payload: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        api_key = os.environ.get(self._api_key_env, "").strip()
        if not api_key:
            return False
        req = urllib.request.Request(
            f"{LANGSMITH_API_URL}{path}",
            data=json.dumps(sanitize_for_trace(payload)).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "adaptive-hybrid-graphrag/0.1",
                "x-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s):
                return True
        except Exception as exc:
            self.errors.append(redact_secrets(f"{type(exc).__name__}:{exc}"))
            return False

    def trace_pipeline_run(
        self,
        *,
        query: str,
        strategy: str,
        initial_route: str,
        strategies_used: tuple[str, ...],
        escalated: bool,
        sufficiency_score: float | None,
        abstained: bool,
        stop_reason: str,
        retrieval_ms: float,
        generation_ms: float,
        citations: tuple[str, ...],
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Send a single base run trace covering router, retrieval, evidence, and citations."""
        if not self.enabled:
            return None
        run_id = str(uuid.uuid4())
        payload = {
            "id": run_id,
            "name": "adaptive_hybrid_graphrag",
            "run_type": "chain",
            "session_name": self.project,
            "inputs": {"query": query},
            "outputs": {
                "initial_route": initial_route,
                "strategies_used": list(strategies_used),
                "escalated": escalated,
                "sufficiency_score": sufficiency_score,
                "abstained": abstained,
                "stop_reason": stop_reason,
                "citations": list(citations),
                "retrieval_ms": round(retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
            },
            "extra": {"metadata": {"strategy": strategy, **(metadata or {})}},
        }
        return run_id if self._post("/runs", payload) else None

    def attach_feedback(self, run_id: str, scores: dict[str, float | None], comment: str = "") -> bool:
        """Attach client-side Groq evaluation scores as LangSmith feedback."""
        if not self.enabled or not run_id:
            return False
        ok_all = True
        for key, score in scores.items():
            if score is None:
                continue
            payload = {
                "run_id": run_id,
                "key": key,
                "score": float(score),
                "comment": comment[:500],
            }
            if not self._post("/feedback", payload):
                ok_all = False
        return ok_all


class OnlineEvaluator:
    """Opt-in live demo evaluator: 100% deterministic checks + sampled async Groq judging."""

    def __init__(
        self,
        *,
        tracer: LangSmithTracer | None = None,
        judge: GroqJudge | None = None,
        sample_rate: float = 0.10,
        max_queue: int = 32,
        budget: APIBudget | None = None,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be in [0, 1]")
        self.tracer = tracer or LangSmithTracer(enabled=False)
        self.judge = judge
        self.sample_rate = sample_rate
        self.budget = budget
        self._rng = random.Random(seed)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self.deterministic_checks_run = 0
        self.sampled_enqueued = 0
        self.dropped_full = 0
        self.async_completed = 0
        self.async_errors = 0
        self._worker: threading.Thread | None = None

    def start_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._run_worker, daemon=True)
            self._worker.start()

    def _run_worker(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                return
            try:
                assert self.judge is not None
                ev = self.judge.judge(
                    question=job["question"],
                    evidence_text=job["evidence_text"],
                    answer=job["answer"],
                    citations=job["citations"],
                )
                if job.get("run_id") and ev.status == "ok":
                    self.tracer.attach_feedback(
                        job["run_id"],
                        {
                            "context_relevance": ev.context_relevance,
                            "faithfulness": ev.faithfulness,
                            "answer_relevance": ev.answer_relevance,
                            "semantic_citation_support": ev.semantic_citation_support,
                        },
                        comment=ev.explanation,
                    )
                self.async_completed += 1
            except Exception:
                self.async_errors += 1
            finally:
                self._queue.task_done()

    def observe(
        self,
        *,
        question: str,
        evidence_text: str,
        answer: str | None,
        citations: tuple[str, ...],
        abstained: bool,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic checks on 100% of queries; sample async Groq judging."""
        self.deterministic_checks_run += 1
        det = {
            "abstained": abstained,
            "has_answer": bool(answer and answer.strip()),
            "citation_count": len(citations),
        }
        enqueued = False
        if (
            self.judge is not None
            and not abstained
            and answer
            and self._rng.random() < self.sample_rate
        ):
            job = {
                "question": question,
                "evidence_text": evidence_text,
                "answer": answer,
                "citations": citations,
                "run_id": run_id,
            }
            try:
                self._queue.put_nowait(job)
                self.sampled_enqueued += 1
                enqueued = True
                self.start_worker()
            except queue.Full:
                self.dropped_full += 1
        return {"deterministic": det, "sampled_for_judge": enqueued}

    def flush(self, timeout_s: float = 2.0) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout_s)
