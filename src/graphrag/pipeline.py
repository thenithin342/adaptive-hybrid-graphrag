"""End-to-end M4 pipeline: adaptive retrieval -> context -> generation -> citation validation."""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

from graphrag.config import ContextConfig, GenerationConfig
from graphrag.engine import AdaptiveQueryRecord, AdaptiveRetrievalEngine
from graphrag.generation import (
    CitationValidationResult,
    ContextPackage,
    GenerationError,
    GenerationResponse,
    GenerationTimeoutError,
    LLMGenerator,
    ProviderUnavailableError,
    build_context_package,
    build_grounded_prompt,
    create_generator,
    validate_citations,
    validate_generation_response,
)
from graphrag.graph import KnowledgeGraph
from graphrag.indexes import (
    Embedder,
    NumPyVectorIndex,
    SQLiteChunkStore,
    index_documents,
    reconcile_vector_index,
)
from graphrag.ingestion import ParsedDocument
from graphrag.models import QueryResult, RetrievalTrace


@dataclass(frozen=True)
class PipelineRunRecord:
    """Full structured record separating retrieval, context, generation, and validation."""

    result: QueryResult
    retrieval_record: AdaptiveQueryRecord
    context: ContextPackage | None = None
    generation_response: GenerationResponse | None = None
    citation_validation: CitationValidationResult | None = None
    generator_invoked: bool = False
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


def initialize_and_sync_indexes(
    docs: list[ParsedDocument],
    store: SQLiteChunkStore,
    vec_dir: str | Path,
    graph_path: str | Path,
    embedder: Embedder,
    *,
    prune_missing: bool = False,
) -> tuple[NumPyVectorIndex, KnowledgeGraph, dict[str, object]]:
    """Load, reconcile, and update SQLite, NumPy vector index, and KnowledgeGraph.

    Handles legacy vector schema_version=2 indexes explicitly by rebuilding
    from scratch against the provided documents.
    """
    vec_dir = Path(vec_dir)
    graph_path = Path(graph_path)
    rebuilt_legacy = False

    if (vec_dir / "vectors_meta.json").is_file() and (vec_dir / "vectors.npz").is_file():
        try:
            vec_index = NumPyVectorIndex.load(
                vec_dir,
                expected_model_name=embedder.model_name,
                expected_model_revision=getattr(embedder, "model_revision", ""),
                expected_dimension=embedder.dimension,
            )
        except ValueError as exc:
            if "schema_version=2" in str(exc):
                vec_index = NumPyVectorIndex(
                    embedder.dimension,
                    model_name=embedder.model_name,
                    model_revision=getattr(embedder, "model_revision", ""),
                    max_seq_length=embedder.max_seq_length,
                )
                rebuilt_legacy = True
            else:
                raise
    else:
        vec_index = NumPyVectorIndex(
            embedder.dimension,
            model_name=embedder.model_name,
            model_revision=getattr(embedder, "model_revision", ""),
            max_seq_length=embedder.max_seq_length,
        )

    idx_stats = index_documents(
        docs,
        store,
        vec_index,
        embedder,
        prune_missing=prune_missing,
    )
    vec_reconcile = reconcile_vector_index(store, vec_index, embedder)

    if graph_path.is_file():
        kg = KnowledgeGraph.load(graph_path)
    else:
        kg = KnowledgeGraph()
    graph_reconcile = kg.reconcile_with_store(store)
    graph_add = kg.add_chunks(store.all_chunks())

    vec_index.save(vec_dir)
    kg.save(graph_path)

    return vec_index, kg, {
        "rebuilt_legacy_vectors": rebuilt_legacy,
        "index_stats": idx_stats,
        "vector_reconcile": vec_reconcile,
        "graph_reconcile": graph_reconcile,
        "graph_add": graph_add,
    }


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag.observability import LangSmithTracer, OnlineEvaluator


class GraphRAGPipeline:
    """Connects adaptive retrieval to context building, generation, and citation validation."""

    def __init__(
        self,
        engine: AdaptiveRetrievalEngine,
        *,
        generator: LLMGenerator | None = None,
        context_config: ContextConfig | None = None,
        generation_config: GenerationConfig | None = None,
        token_counter: Callable[[str], int] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        tracer: LangSmithTracer | None = None,
        online_evaluator: OnlineEvaluator | None = None,
    ) -> None:
        self.engine = engine
        self.context_config = context_config or engine.config.context
        self.generation_config = generation_config or engine.config.generation
        self.generator = generator or create_generator(self.generation_config)
        self.token_counter = token_counter
        self.clock = clock
        self.tracer = tracer
        self.online_evaluator = online_evaluator

    def _finalize_observability(
        self,
        record: PipelineRunRecord,
        *,
        post_prune_ok: bool,
        parent_start_time: str | None = None,
        parent_end_time: str | None = None,
        span_timings: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        if self.tracer is None and self.online_evaluator is None:
            return
        res = record.result
        cv = record.citation_validation
        ctx = record.context
        gr = record.generation_response
        run_id: str | None = None
        if self.tracer is not None and self.tracer.enabled:
            run_id = self.tracer.trace_pipeline_run(
                query=res.query,
                strategy="adaptive_pipeline",
                initial_route=res.trace.initial_route,
                strategies_used=res.trace.strategies_used,
                escalated=res.trace.escalated,
                sufficiency_score=res.trace.sufficiency_score,
                abstained=res.abstained,
                stop_reason=res.trace.stop_reason,
                retrieval_ms=record.retrieval_ms,
                generation_ms=record.generation_ms,
                citations=res.citations,
                generator_model=getattr(self.generator, "model", ""),
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                context_chunk_count=len(ctx.chunks) if ctx else 0,
                context_dropped_count=len(ctx.dropped_chunk_ids) if ctx else 0,
                context_tokens=(ctx.evidence_tokens + ctx.overhead_tokens) if ctx else 0,
                context_sufficient=ctx.sufficient if ctx else False,
                structural_citations_valid=cv.valid if cv is not None else None,
                invalid_citation_ids=cv.invalid_ids if cv is not None else (),
                retrieval_ops=record.retrieval_record.retrieval_ops,
                cache_hit=bool((gr.metadata or {}).get("cache_hit", False)) if gr else False,
                traffic_type=self.online_evaluator.traffic_type if self.online_evaluator else "pipeline",
                parent_start_time=parent_start_time,
                parent_end_time=parent_end_time,
                span_timings=span_timings,
            )
        if self.online_evaluator is not None:
            ev_text = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in ctx.chunks) if ctx else ""
            self.online_evaluator.observe(
                question=res.query,
                evidence_text=ev_text,
                answer=res.answer,
                citations=res.citations,
                abstained=res.abstained,
                structural_citations_valid=cv.valid if cv is not None else None,
                post_prune_sufficient=post_prune_ok,
                run_id=run_id,
            )

    def answer(self, query: str, *, top_k: int | None = None) -> PipelineRunRecord:
        p_start = _utc_now_iso()
        record, post_prune_ok = self._answer_impl(query, top_k=top_k)
        p_end = _utc_now_iso()
        # Capture actual parent wall-clock timestamps; child sub-stage durations are
        # derived honestly as retrospective_summary unless measured per stage.
        self._finalize_observability(
            record,
            post_prune_ok=post_prune_ok,
            parent_start_time=p_start,
            parent_end_time=p_end,
            span_timings=None,
        )
        return record

    def _answer_impl(self, query: str, *, top_k: int | None = None) -> tuple[PipelineRunRecord, bool]:
        t_start = self.clock()
        rec = self.engine.run(query, top_k=top_k)
        base_trace = rec.result.trace
        notes = list(base_trace.notes)
        retrieval_ms = rec.total_ms

        # Never invoke the generator when retrieval abstains.
        if rec.result.abstained:
            notes.append("generator:skipped_retrieval_abstained")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason=base_trace.stop_reason,
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                    ),
                    retrieval_record=rec,
                    generator_invoked=False,
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                False,
            )

        # Recover bridge chunk IDs recorded by AdaptiveRetrievalEngine.
        bridge_ids: list[str] = []
        for note in base_trace.notes:
            if note.startswith("bridge_chunks:"):
                bridge_ids.extend(x for x in note.split(":", 1)[1].split(",") if x)

        context = build_context_package(
            query,
            rec.result.candidates,
            config=self.context_config,
            bridge_chunk_ids=bridge_ids,
            token_counter=self.token_counter,
        )
        notes.append(
            f"context:chunks={len(context.chunks)}:tokens={context.evidence_tokens}:"
            f"overhead={context.overhead_tokens}:source={context.token_count_source}:"
            f"exact={context.is_exact_token_count}:dropped={len(context.dropped_chunk_ids)}"
        )

        # Abstain without calling generator if budget cannot fit required evidence.
        if not context.sufficient:
            notes.append(f"generator:skipped_{context.insufficient_reason}")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason=context.insufficient_reason,
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generator_invoked=False,
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                False,
            )

        # Revalidate evidence sufficiency against ONLY the surviving context chunks.
        selected_ids = context.chunk_map
        surviving_candidates = [
            c for c in rec.result.candidates if c.chunk.chunk_id in selected_ids
        ]
        post_prune = self.engine.evidence_checker.assess(
            query,
            surviving_candidates,
            expected_bridge_chunk_ids=bridge_ids,
        )
        if not post_prune.sufficient:
            prune_reason = ",".join(post_prune.reasons) or "insufficient_after_pruning"
            notes.append(f"context_evidence_insufficient:{prune_reason}")
            notes.append("generator:skipped_context_evidence_insufficient")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason="context_evidence_insufficient",
                            sufficiency_score=post_prune.score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generator_invoked=False,
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                False,
            )

        request = build_grounded_prompt(query, context, config=self.generation_config)
        gen_t0 = self.clock()
        try:
            gen_resp = self.generator.generate(request)
        except (GenerationTimeoutError, ProviderUnavailableError, GenerationError) as exc:
            gen_ms = (self.clock() - gen_t0) * 1000
            err_kind = type(exc).__name__
            notes.append(f"generator_error:{err_kind}:{exc}")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason=f"generation_failed:{err_kind}",
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generator_invoked=True,
                    retrieval_ms=retrieval_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                ),
                True,
            )
        gen_ms = (self.clock() - gen_t0) * 1000
        resp_ok, resp_errors = validate_generation_response(gen_resp)
        if not resp_ok:
            notes.append(f"generator_invalid_response:{','.join(resp_errors)}")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason="generation_failed:InvalidResponse",
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generation_response=None,
                    generator_invoked=True,
                    retrieval_ms=retrieval_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                ),
                True,
            )
        notes.append(
            f"generator:provider={gen_resp.provider}:model={gen_resp.model}:ms={gen_ms:.2f}"
        )

        validation = validate_citations(gen_resp, context)
        if gen_resp.insufficient_evidence:
            notes.append("generator:declared_insufficient_evidence")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason="generator_insufficient_evidence",
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                        prompt_tokens=gen_resp.prompt_tokens,
                        completion_tokens=gen_resp.completion_tokens,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generation_response=gen_resp,
                    citation_validation=validation,
                    generator_invoked=True,
                    retrieval_ms=retrieval_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                ),
                True,
            )

        if not validation.valid:
            notes.append(f"citation_validation_failed:{','.join(validation.errors)}")
            total_ms = (self.clock() - t_start) * 1000
            return (
                PipelineRunRecord(
                    result=QueryResult(
                        query=query,
                        answer=None,
                        citations=(),
                        candidates=rec.result.candidates,
                        trace=RetrievalTrace(
                            initial_route=base_trace.initial_route,
                            strategies_used=base_trace.strategies_used,
                            escalated=base_trace.escalated,
                            stop_reason="citation_validation_failed",
                            sufficiency_score=base_trace.sufficiency_score,
                            elapsed_ms=total_ms,
                            notes=tuple(notes),
                        ),
                        abstained=True,
                        prompt_tokens=gen_resp.prompt_tokens,
                        completion_tokens=gen_resp.completion_tokens,
                    ),
                    retrieval_record=rec,
                    context=context,
                    generation_response=gen_resp,
                    citation_validation=validation,
                    generator_invoked=True,
                    retrieval_ms=retrieval_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                ),
                True,
            )

        notes.append(f"citations_validated:{len(validation.citations)}")
        total_ms = (self.clock() - t_start) * 1000
        return (
            PipelineRunRecord(
                result=QueryResult(
                    query=query,
                    answer=gen_resp.answer,
                    citations=tuple(v.chunk_id for v in validation.citations),
                    candidates=rec.result.candidates,
                    trace=RetrievalTrace(
                        initial_route=base_trace.initial_route,
                        strategies_used=base_trace.strategies_used,
                        escalated=base_trace.escalated,
                        stop_reason=base_trace.stop_reason,
                        sufficiency_score=base_trace.sufficiency_score,
                        elapsed_ms=total_ms,
                        notes=tuple(notes),
                    ),
                    abstained=False,
                    prompt_tokens=gen_resp.prompt_tokens,
                    completion_tokens=gen_resp.completion_tokens,
                ),
                retrieval_record=rec,
                context=context,
                generation_response=gen_resp,
                citation_validation=validation,
                generator_invoked=True,
                retrieval_ms=retrieval_ms,
                generation_ms=gen_ms,
                total_ms=total_ms,
            ),
            True,
        )


def execute_grounded_stage(
    query: str,
    candidates: list,
    *,
    evidence_checker,
    generator: LLMGenerator,
    context_config: ContextConfig,
    generation_config: GenerationConfig,
    bridge_chunk_ids: list[str] | tuple[str, ...] = (),
    token_counter: Callable[[str], int] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, object]:
    """Shared M4 context-budget + post-prune revalidation + generation + citation stage.

    Reused across all benchmark strategies so every baseline receives identical
    post-prune evidence safeguards and structural citation checks.
    """
    context = build_context_package(
        query,
        candidates,
        config=context_config,
        bridge_chunk_ids=bridge_chunk_ids,
        token_counter=token_counter,
    )
    evidence_text = "\n\n".join(f"[{ch.chunk_id}] {ch.text}" for ch in context.chunks)
    out: dict[str, object] = {
        "context": context,
        "evidence_text": evidence_text,
        "post_prune_sufficient": False,
        "post_prune_abstained": False,
        "answer": None,
        "citations": (),
        "structural_citations_valid": False,
        "invalid_citation_ids": (),
        "abstained": True,
        "stop_reason": "",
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
        "billing_status": "unverified_check_provider_dashboard",
    }
    if not context.sufficient:
        out["stop_reason"] = context.insufficient_reason
        return out

    selected_ids = context.chunk_map
    surviving = [c for c in candidates if c.chunk.chunk_id in selected_ids]
    post_prune = evidence_checker.assess(
        query, surviving, expected_bridge_chunk_ids=bridge_chunk_ids
    )
    if not post_prune.sufficient:
        out["post_prune_abstained"] = True
        out["stop_reason"] = "context_evidence_insufficient"
        return out

    out["post_prune_sufficient"] = True
    request = build_grounded_prompt(query, context, config=generation_config)
    out["generator_invoked"] = True
    t0 = clock()
    try:
        gen_resp = generator.generate(request)
    except (GenerationTimeoutError, ProviderUnavailableError, GenerationError) as exc:
        out["generation_ms"] = (clock() - t0) * 1000
        out["generation_failed"] = True
        out["generation_error"] = str(exc)
        out["generation_error_type"] = type(exc).__name__
        out["stop_reason"] = f"generation_failed:{type(exc).__name__}"
        return out

    out["generation_ms"] = (clock() - t0) * 1000
    resp_ok, resp_errs = validate_generation_response(gen_resp)
    if not resp_ok:
        out["generation_failed"] = True
        out["generation_error"] = ",".join(resp_errs)
        out["generation_error_type"] = "InvalidResponse"
        out["stop_reason"] = "generation_failed:InvalidResponse"
        return out

    meta = gen_resp.metadata or {}
    out["prompt_tokens"] = gen_resp.prompt_tokens
    out["completion_tokens"] = gen_resp.completion_tokens
    out["cache_hit"] = bool(meta.get("cache_hit", False))
    out["attempts"] = int(meta.get("attempts", 0 if out["cache_hit"] else 1))
    out["estimated_cost_usd"] = float(meta.get("estimated_cost_usd", meta.get("cost_usd", 0.0)) or 0.0)
    out["billing_status"] = str(meta.get("billing_status", "unverified_check_provider_dashboard"))

    if gen_resp.insufficient_evidence:
        out["stop_reason"] = "generator_insufficient_evidence"
        return out

    cv = validate_citations(gen_resp, context)
    out["structural_citations_valid"] = cv.valid
    out["invalid_citation_ids"] = cv.invalid_ids
    if not cv.valid:
        out["stop_reason"] = "citation_validation_failed"
        return out

    out["answer"] = gen_resp.answer
    out["citations"] = tuple(v.chunk_id for v in cv.citations)
    out["abstained"] = False
    out["stop_reason"] = "completed"
    return out
