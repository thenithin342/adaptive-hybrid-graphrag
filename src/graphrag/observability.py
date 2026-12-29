"""Optional LangSmith REST tracer (child spans, no LangChain) & lifecycle-safe OnlineEvaluator."""

from __future__ import annotations

import datetime
import json
import os
import queue
import random
import threading
import urllib.request
import uuid
from typing import Any

from graphrag.env import redact_secrets
from graphrag.providers import APIBudget, GroqJudge, USER_AGENT

LANGSMITH_API_URL = "https://api.smith.langchain.com"
_STOP_SENTINEL: dict[str, Any] = {"__stop__": True}


def sanitize_for_trace(value: Any) -> Any:
    """Recursively redact secrets from metadata/inputs/outputs before tracing."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): sanitize_for_trace(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_trace(v) for v in value]
    return value


def _iso_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _dotted(ts_iso: str, run_id: str) -> str:
    # LangSmith dotted_order segment: YYYYMMDDTHHMMSSffffffZ<uuid>
    dt = datetime.datetime.fromisoformat(ts_iso)
    return dt.strftime("%Y%m%dT%H%M%S%fZ") + run_id


class LangSmithTracer:
    """Lightweight opt-in LangSmith base-trace emitter using REST API only.

    Disabled by default unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY is set.
    Emits parent + child spans without exposing secrets or private raw document text.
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
        self.emitted_run_ids: list[str] = []
        self._lock = threading.Lock()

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
                "User-Agent": USER_AGENT,
                "x-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s):
                return True
        except Exception as exc:
            with self._lock:
                self.errors.append(redact_secrets(f"{type(exc).__name__}:{exc}"))
            return False

    def _emit_child(
        self,
        *,
        parent_id: str,
        parent_dotted: str,
        name: str,
        run_type: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        start_time: str | None = None,
        end_time: str | None = None,
        timing_mode: str = "retrospective_summary",
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        cid = str(uuid.uuid4())
        now = _iso_utc()
        st = start_time or now
        et = end_time or now
        payload = {
            "id": cid,
            "name": name,
            "run_type": run_type,
            "session_name": self.project,
            "trace_id": parent_id,
            "parent_run_id": parent_id,
            "dotted_order": f"{parent_dotted}.{_dotted(st, cid)}",
            "start_time": st,
            "end_time": et,
            "inputs": inputs,
            "outputs": outputs,
            "extra": {"metadata": {"timing_mode": timing_mode, **(metadata or {})}},
        }
        return self._post("/runs", payload)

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
        experiment_id: str = "",
        generator_model: str = "",
        judge_model: str = "",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        context_chunk_count: int = 0,
        context_dropped_count: int = 0,
        context_tokens: int = 0,
        context_sufficient: bool = True,
        structural_citations_valid: bool | None = None,
        invalid_citation_ids: tuple[str, ...] = (),
        retrieval_ops: int = 0,
        cache_hit: bool = False,
        traffic_type: str = "evaluation",
        parent_start_time: str | None = None,
        parent_end_time: str | None = None,
        span_timings: dict[str, tuple[str, str]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Emit parent chain trace + 6 privacy-safe child spans with explicit timing_mode."""
        if not self.enabled:
            return None
        run_id = str(uuid.uuid4())
        now = _iso_utc()
        root_start = parent_start_time or now
        root_end = parent_end_time or now
        parent_timing_mode = "measured" if (parent_start_time and parent_end_time) else "retrospective_summary"
        root_dotted = _dotted(root_start, run_id)
        meta = {
            "strategy": strategy,
            "experiment_id": experiment_id,
            "generator_model": generator_model,
            "judge_model": judge_model,
            "traffic_type": traffic_type,
            "timing_mode": parent_timing_mode,
            **(metadata or {}),
        }
        payload = {
            "id": run_id,
            "name": "adaptive_hybrid_graphrag",
            "run_type": "chain",
            "session_name": self.project,
            "trace_id": run_id,
            "dotted_order": root_dotted,
            "start_time": root_start,
            "end_time": root_end,
            "inputs": {"query": query},
            "outputs": {
                "initial_route": initial_route,
                "strategies_used": list(strategies_used),
                "escalated": escalated,
                "sufficiency_score": sufficiency_score,
                "abstained": abstained,
                "stop_reason": stop_reason,
                "citation_count": len(citations),
                "structural_citations_valid": structural_citations_valid,
                "retrieval_ms": round(retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            "extra": {"metadata": meta},
        }
        if not self._post("/runs", payload):
            return None

        with self._lock:
            self.emitted_run_ids.append(run_id)

        # Child spans (zero raw document text, zero secrets).
        spans = [
            ("routing", "chain", {"strategy": strategy}, {"initial_route": initial_route, "escalated": escalated}),
            (
                "retrieval",
                "retriever",
                {"query": query},
                {"strategies_used": list(strategies_used), "retrieval_ops": retrieval_ops, "retrieval_ms": round(retrieval_ms, 2)},
            ),
            (
                "evidence_assessment",
                "chain",
                {"strategy": strategy},
                {"sufficiency_score": sufficiency_score, "abstained": abstained, "stop_reason": stop_reason},
            ),
            (
                "context_building",
                "chain",
                {"chunk_count": context_chunk_count},
                {"tokens": context_tokens, "dropped_count": context_dropped_count, "sufficient": context_sufficient},
            ),
            (
                "generation",
                "llm",
                {"model": generator_model},
                {"latency_ms": round(generation_ms, 2), "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cache_hit": cache_hit},
            ),
            (
                "citation_validation",
                "chain",
                {"citation_count": len(citations)},
                {"valid": structural_citations_valid, "invalid_ids": list(invalid_citation_ids)},
            ),
        ]
        for s_name, s_type, s_in, s_out in spans:
            if span_timings and s_name in span_timings:
                s_start, s_end = span_timings[s_name]
                t_mode = "measured"
            else:
                s_start, s_end = None, None
                t_mode = "retrospective_summary"
            self._emit_child(
                parent_id=run_id,
                parent_dotted=root_dotted,
                name=s_name,
                run_type=s_type,
                inputs=s_in,
                outputs=s_out,
                start_time=s_start,
                end_time=s_end,
                timing_mode=t_mode,
                metadata={"experiment_id": experiment_id, "traffic_type": traffic_type},
            )
        return run_id

    def attach_feedback(self, run_id: str, scores: dict[str, float | None], comment: str = "") -> bool:
        """Attach deterministic or client-side Groq evaluation scores as LangSmith feedback."""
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
    """Opt-in live demo evaluator: 100% deterministic checks + budgeted sampled async Groq judging.

    Clearly distinguish simulated/demo traffic from production traffic via traffic_type metadata.
    """

    def __init__(
        self,
        *,
        tracer: LangSmithTracer | None = None,
        judge: GroqJudge | None = None,
        sample_rate: float = 0.10,
        max_queue: int = 32,
        budget: APIBudget | None = None,
        seed: int = 42,
        traffic_type: str = "simulated_demo",
    ) -> None:
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be in [0, 1]")
        self.tracer = tracer or LangSmithTracer(enabled=False)
        self.judge = judge
        self.sample_rate = sample_rate
        self.budget = budget
        self.traffic_type = traffic_type
        self._rng = random.Random(seed)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._lock = threading.Lock()
        self._closed = False
        self.deterministic_checks_run = 0
        self.sampled_enqueued = 0
        self.dropped_full = 0
        self.dropped_budget = 0
        self.async_completed = 0
        self.async_failed = 0
        self.async_unjudged = 0
        self._worker: threading.Thread | None = None

    def start_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_worker, daemon=True)
                self._worker.start()

    def _run_worker(self) -> None:
        while True:
            job = self._queue.get()
            if job is _STOP_SENTINEL:
                self._queue.task_done()
                return
            try:
                assert self.judge is not None
                if self.budget is not None:
                    self.budget.check_before_call()
                ev = self.judge.judge(
                    question=job["question"],
                    evidence_text=job["evidence_text"],
                    answer=job["answer"],
                    citations=job["citations"],
                )
                with self._lock:
                    if ev.status == "ok":
                        self.async_completed += 1
                    elif ev.status == "unjudged":
                        self.async_unjudged += 1
                    else:
                        self.async_failed += 1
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
            except Exception:
                with self._lock:
                    self.async_failed += 1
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
        structural_citations_valid: bool | None = None,
        post_prune_sufficient: bool = True,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic checks on 100% of queries; sample budgeted async Groq judging."""
        with self._lock:
            self.deterministic_checks_run += 1
            closed = self._closed

        det = {
            "abstained": abstained,
            "has_answer": bool(answer and answer.strip()),
            "citation_count": len(citations),
            "structural_citations_valid": structural_citations_valid,
            "post_prune_sufficient": post_prune_sufficient,
            "traffic_type": self.traffic_type,
        }
        if run_id and self.tracer.enabled:
            self.tracer.attach_feedback(
                run_id,
                {
                    "det_abstained": 1.0 if abstained else 0.0,
                    "det_structural_citations_valid": (
                        1.0 if structural_citations_valid else 0.0
                    )
                    if structural_citations_valid is not None
                    else None,
                    "det_post_prune_sufficient": 1.0 if post_prune_sufficient else 0.0,
                },
                comment=f"deterministic ({self.traffic_type})",
            )

        enqueued = False
        if (
            not closed
            and self.judge is not None
            and not abstained
            and answer
            and self._rng.random() < self.sample_rate
        ):
            if self.budget is not None:
                try:
                    self.budget.check_before_call()
                except Exception:
                    with self._lock:
                        self.dropped_budget += 1
                    return {"deterministic": det, "sampled_for_judge": False, "dropped_reason": "budget"}
            job = {
                "question": question,
                "evidence_text": evidence_text,
                "answer": answer,
                "citations": citations,
                "run_id": run_id,
            }
            try:
                self._queue.put_nowait(job)
                with self._lock:
                    self.sampled_enqueued += 1
                enqueued = True
                self.start_worker()
            except queue.Full:
                with self._lock:
                    self.dropped_full += 1
        return {"deterministic": det, "sampled_for_judge": enqueued}

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "deterministic_checks_run": self.deterministic_checks_run,
                "sampled_enqueued": self.sampled_enqueued,
                "dropped_full": self.dropped_full,
                "dropped_budget": self.dropped_budget,
                "async_completed": self.async_completed,
                "async_failed": self.async_failed,
                "async_unjudged": self.async_unjudged,
            }

    def flush(self, timeout_s: float = 5.0) -> None:
        self.shutdown(timeout_s=timeout_s)

    def shutdown(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            try:
                self._queue.put(_STOP_SENTINEL, timeout=1.0)
            except queue.Full:
                pass
            worker.join(timeout=timeout_s)
