"""Reproducible 6-strategy (B1-B6) CPU retrieval benchmark runner for M5."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import platform
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.datasets import (
    BenchmarkQuery,
    DatasetBundle,
    load_beir_collection,
    load_hotpotqa_distractor,
    load_technical_supplemental,
)
from benchmarks.metrics import aggregate_rows, compute_query_metrics, dedupe_preserve_order
from graphrag.config import EngineBudgetConfig, EngineConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.evidence import EvidenceChecker
from graphrag.graph import GraphRetriever, KnowledgeGraph
from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    Embedder,
    NumPyVectorIndex,
    SentenceTransformerEmbedder,
    SQLiteChunkStore,
    _chunking_signature,
    _validate_embeddings,
    _write_index_meta,
)
from graphrag.ingestion import ParsedDocument, chunk_document, estimate_tokens
from graphrag.models import Candidate
from graphrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
    reciprocal_rank_fusion,
)

STRATEGIES = ("bm25", "dense", "hybrid_rrf", "graph", "always_on", "adaptive")


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mib() -> tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) on Windows, or (0.0, 0.0) elsewhere."""
    if os.name != "nt":
        return 0.0, 0.0
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return round(pmc.WorkingSetSize / (1024 * 1024), 2), round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def build_or_load_shared_indexes(
    docs: Sequence[ParsedDocument],
    index_dir: Path,
    embedder: Embedder,
    *,
    batch_size: int = 32,
    max_tokens: int = 180,
    overlap_tokens: int = 32,
) -> tuple[SQLiteChunkStore, NumPyVectorIndex, KnowledgeGraph, dict[str, Any]]:
    """Build or resume persisted shared SQLite, NumPy v3, and KG indexes in bounded batches."""
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "store.sqlite"
    vec_dir = index_dir / "vectors"
    graph_path = index_dir / "graph.json"

    rss_start, _ = get_rss_mib()
    store = SQLiteChunkStore(db_path)

    tok_fn = getattr(embedder, "count_tokens", None)
    uses_model_tok = callable(tok_fn)
    token_counter = tok_fn if uses_model_tok else estimate_tokens
    eff_max = min(max_tokens, embedder.max_seq_length)
    eff_ov = min(overlap_tokens, max(0, eff_max - 1))
    chunk_sig = _chunking_signature(
        max_tokens=eff_max, overlap_tokens=eff_ov, uses_model_tokenizer=uses_model_tok
    )

    vec_loaded = False
    if (vec_dir / "vectors_meta.json").is_file() and (vec_dir / "vectors.npz").is_file():
        try:
            vec_index = NumPyVectorIndex.load(
                vec_dir,
                expected_model_name=embedder.model_name,
                expected_model_revision=getattr(embedder, "model_revision", ""),
                expected_dimension=embedder.dimension,
            )
            vec_loaded = True
        except ValueError:
            vec_index = NumPyVectorIndex(
                embedder.dimension,
                model_name=embedder.model_name,
                model_revision=getattr(embedder, "model_revision", ""),
                max_seq_length=embedder.max_seq_length,
            )
    else:
        vec_index = NumPyVectorIndex(
            embedder.dimension,
            model_name=embedder.model_name,
            model_revision=getattr(embedder, "model_revision", ""),
            max_seq_length=embedder.max_seq_length,
        )

    pending_docs = [
        d
        for d in docs
        if store.get_document_hash(d.doc_id) != d.content_hash
        or not vec_index.has_chunks(store.get_doc_chunk_ids(d.doc_id))
    ]

    t_idx0 = time.perf_counter()
    indexed_docs = 0
    indexed_chunks = 0
    if pending_docs:
        # Process in bounded batches and checkpoint to disk for interrupt/resume safety.
        for start in range(0, len(pending_docs), batch_size):
            batch_docs = pending_docs[start : start + batch_size]
            batch_chunks_by_doc: list[tuple[ParsedDocument, list[Any]]] = []
            flat_chunks: list[Any] = []
            for doc in batch_docs:
                chunks = chunk_document(
                    doc,
                    max_tokens=eff_max,
                    overlap_tokens=eff_ov,
                    token_counter=token_counter,
                )
                batch_chunks_by_doc.append((doc, chunks))
                flat_chunks.extend(chunks)

            if flat_chunks:
                flat_emb = embedder.embed([c.text for c in flat_chunks])
                flat_emb = _validate_embeddings(
                    np.asarray(flat_emb, dtype=np.float32),
                    expected_rows=len(flat_chunks),
                    dimension=embedder.dimension,
                )
            else:
                flat_emb = np.zeros((0, embedder.dimension), dtype=np.float32)

            cursor = 0
            for doc, chunks in batch_chunks_by_doc:
                n = len(chunks)
                doc_emb = flat_emb[cursor : cursor + n]
                cursor += n
                store.upsert_document(
                    doc.doc_id, doc.source, doc.content_hash, chunks, doc.metadata
                )
                vec_index.replace_doc(doc.doc_id, chunks, doc_emb)
                indexed_docs += 1
                indexed_chunks += n

            _write_index_meta(store, embedder, chunk_sig)
            vec_index.save(vec_dir)
    t_idx_ms = (time.perf_counter() - t_idx0) * 1000

    t_g0 = time.perf_counter()
    if graph_path.is_file() and not pending_docs:
        kg = KnowledgeGraph.load(graph_path)
        kg.reconcile_with_store(store)
    else:
        kg = KnowledgeGraph()
        kg.add_chunks(store.all_chunks())
        kg.save(graph_path)
    t_graph_ms = (time.perf_counter() - t_g0) * 1000

    rss_after, peak_rss = get_rss_mib()
    disk_bytes = sum(
        p.stat().st_size for p in index_dir.rglob("*") if p.is_file()
    )
    build_stats = {
        "reused_vectors": vec_loaded and not pending_docs,
        "docs_total": len(docs),
        "docs_indexed_now": indexed_docs,
        "chunks_total": store.chunk_count(),
        "chunks_indexed_now": indexed_chunks,
        "graph_nodes": kg.node_count,
        "graph_edges": kg.edge_count,
        "index_build_ms": round(t_idx_ms, 2),
        "graph_build_ms": round(t_graph_ms, 2),
        "index_disk_mib": round(disk_bytes / (1024 * 1024), 3),
        "rss_start_mib": rss_start,
        "rss_after_index_mib": rss_after,
        "peak_rss_mib": peak_rss,
        "batch_size": batch_size,
    }
    return store, vec_index, kg, build_stats


def _render_markdown_report(
    bundle: DatasetBundle,
    split: str,
    top_k: int,
    build_stats: dict[str, Any],
    cold_load_ms: float,
    summary: dict[str, Any],
) -> str:
    lines = [
        f"# M5 Benchmark Report — {bundle.name} ({split})",
        "",
        f"- **Setting:** `{bundle.setting}`",
        f"- **Dataset version:** `{bundle.version}`",
        f"- **Queries evaluated:** `{summary['overall_query_count']}` (top_k={top_k})",
        f"- **Cold model load (excluded from warm query latency):** `{cold_load_ms:.1f} ms`",
        f"- **Index build:** `{build_stats['index_build_ms']:.1f} ms` | **Graph build:** `{build_stats['graph_build_ms']:.1f} ms` | **Index disk:** `{build_stats['index_disk_mib']:.3f} MiB`",
        f"- **Peak RSS:** `{build_stats['peak_rss_mib']:.1f} MiB` | **Nodes/Edges:** `{build_stats['graph_nodes']}/{build_stats['graph_edges']}`",
        "",
        "## Six-Strategy Comparison (Strict top-k & Abstention)",
        "",
        "| Strategy | Recall@K | MRR@K | nDCG@K | All-Ev | SF-F1 | Median ms | P95 ms | Avg Ops | Esc Rate | False Abs | False Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STRATEGIES:
        st = summary["by_strategy"][s]
        sk = st["strict_top_k"]
        ap = st["abstention_policy"]
        lat = st["latency"]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        lines.append(
            f"| `{s}` | {fmt(sk['recall_at_k'])} | {fmt(sk['mrr_at_k'])} | {fmt(sk['ndcg_at_k'])} | "
            f"{fmt(sk['all_evidence_recall'])} | {fmt(sk['supporting_f1'])} | "
            f"{lat['median_ms']:.2f} | {lat['p95_ms']:.2f} | {st['avg_retrieval_ops']:.2f} | "
            f"{st['escalation_rate']:.2f} | {fmt(ap['false_abstention_rate'])} | {fmt(ap['false_acceptance_rate'])} |"
        )
    exp = summary["by_strategy"]["adaptive"]["expanded_context"]
    lines.extend(
        [
            "",
            f"*Adaptive expanded-context note:* `{exp['expanded_cases']}` queries exceeded nominal `top_k={top_k}` due to bridge preservation "
            f"(expanded Recall@K={exp['recall_at_k']}, All-Ev={exp['all_evidence_recall']}, SF-F1={exp['supporting_f1']}).",
            "",
            "*Note:* Retrieval-only evaluation. No LLM-generated answer accuracy, semantic citation faithfulness, or API cost is claimed from mock generation.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_benchmark(
    bundle: DatasetBundle,
    *,
    split: str,
    out_dir: Path,
    index_dir: Path,
    embedder: Embedder,
    top_k: int = 5,
    batch_size: int = 32,
    engine_config: EngineConfig | None = None,
) -> dict[str, Any]:
    """Run B1-B6 over identical corpus and queries, writing JSONL/JSON/MD artifacts."""
    queries: list[BenchmarkQuery] = bundle.val_queries if split == "validation" else bundle.test_queries
    if not queries:
        raise ValueError(f"No queries found for dataset={bundle.name!r} split={split!r}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Measure cold model load separately from warm query latency.
    cold_load_ms = 0.0
    if hasattr(embedder, "_load") and not getattr(embedder, "is_loaded", True):
        t_load0 = time.perf_counter()
        embedder._load()
        cold_load_ms = (time.perf_counter() - t_load0) * 1000

    store, vec_index, kg, build_stats = build_or_load_shared_indexes(
        bundle.docs, index_dir, embedder, batch_size=batch_size
    )
    cfg = engine_config or EngineConfig(
        budget=EngineBudgetConfig(top_k=top_k, max_retrieval_ops=3)
    )
    bm25 = BM25Retriever(store)
    dense = DenseRetriever(store, vec_index, embedder)
    hybrid = HybridRRFRetriever([bm25, dense], k=cfg.budget.rrf_k)
    graph = GraphRetriever(store, kg)
    checker = EvidenceChecker(cfg.evidence, knowledge_graph=kg)
    engine = AdaptiveRetrievalEngine(
        {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid, "graph": graph},
        knowledge_graph=kg,
        config=cfg,
        evidence_checker=checker,
    )

    # Warmup one query per strategy to exclude lazy SQLite/cache cold effects.
    warm_q = queries[0].query
    bm25.retrieve(warm_q, top_k=top_k)
    dense.retrieve(warm_q, top_k=top_k)
    graph.retrieve(warm_q, top_k=top_k)

    rows_by_strategy: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATEGIES}
    all_rows: list[dict[str, Any]] = []

    try:
        for idx, bq in enumerate(queries):
            # Rotate strategy execution order deterministically to limit timing-order bias.
            offset = idx % len(STRATEGIES)
            ordered_strats = STRATEGIES[offset:] + STRATEGIES[:offset]
            for s in ordered_strats:
                t0 = time.perf_counter()
                if s == "bm25":
                    cands: Sequence[Candidate] = bm25.retrieve(bq.query, top_k=top_k)
                    ops, esc, init_route, stop_reason, budget_exc = 1, False, "bm25", "completed", False
                    abstained = not checker.assess(bq.query, cands).sufficient if bq.setting == "synthetic_supplemental" else (len(cands) == 0)
                elif s == "dense":
                    cands = dense.retrieve(bq.query, top_k=top_k)
                    ops, esc, init_route, stop_reason, budget_exc = 1, False, "dense", "completed", False
                    abstained = not checker.assess(bq.query, cands).sufficient if bq.setting == "synthetic_supplemental" else (len(cands) == 0)
                elif s == "hybrid_rrf":
                    cands = hybrid.retrieve(bq.query, top_k=top_k)
                    ops, esc, init_route, stop_reason, budget_exc = 2, False, "hybrid_rrf", "completed", False
                    abstained = not checker.assess(bq.query, cands).sufficient if bq.setting == "synthetic_supplemental" else (len(cands) == 0)
                elif s == "graph":
                    cands = graph.retrieve(bq.query, top_k=top_k)
                    ops, esc, init_route, stop_reason, budget_exc = 1, False, "graph", "completed", False
                    abstained = not checker.assess(bq.query, cands).sufficient if bq.setting == "synthetic_supplemental" else (len(cands) == 0)
                elif s == "always_on":
                    lists = [
                        bm25.retrieve(bq.query, top_k=top_k),
                        dense.retrieve(bq.query, top_k=top_k),
                        graph.retrieve(bq.query, top_k=top_k),
                    ]
                    cands = reciprocal_rank_fusion(
                        lists, k=cfg.budget.rrf_k, top_k=top_k, retriever_name="always_on"
                    )
                    ops, esc, init_route, stop_reason, budget_exc = 3, False, "always_on", "completed", False
                    abstained = not checker.assess(bq.query, cands).sufficient if bq.setting == "synthetic_supplemental" else (len(cands) == 0)
                else:
                    rec = engine.run(bq.query, top_k=top_k)
                    cands = rec.result.candidates
                    ops = rec.retrieval_ops
                    esc = rec.result.trace.escalated
                    init_route = rec.result.trace.initial_route
                    stop_reason = rec.result.trace.stop_reason
                    budget_exc = rec.budget_exceeded
                    abstained = rec.result.abstained
                latency_ms = (time.perf_counter() - t0) * 1000

                full_doc_ids = dedupe_preserve_order([c.chunk.doc_id for c in cands])
                strict_doc_ids = full_doc_ids[:top_k]
                strict_metrics = compute_query_metrics(strict_doc_ids, bq.gold_doc_ids, bq.qrels, k=top_k)
                expanded_used = len(full_doc_ids) > top_k
                expanded_metrics = (
                    compute_query_metrics(full_doc_ids, bq.gold_doc_ids, bq.qrels, k=len(full_doc_ids))
                    if expanded_used
                    else strict_metrics
                )

                row = {
                    "dataset": bq.dataset,
                    "split": split,
                    "setting": bq.setting,
                    "query_id": bq.query_id,
                    "query_type": bq.query_type,
                    "query": bq.query,
                    "strategy": s,
                    "answerable": bq.answerable,
                    "abstained": abstained,
                    "initial_route": init_route,
                    "escalated": esc,
                    "retrieval_ops": ops,
                    "budget_exceeded": budget_exc,
                    "stop_reason": stop_reason,
                    "latency_ms": round(latency_ms, 3),
                    "retrieved_doc_ids_strict": strict_doc_ids,
                    "retrieved_doc_ids_full": full_doc_ids,
                    "expanded_context_used": expanded_used,
                    "gold_doc_ids": list(bq.gold_doc_ids),
                    **strict_metrics,
                    "expanded_recall_at_k": expanded_metrics["recall_at_k"],
                    "expanded_all_evidence_recall": expanded_metrics["all_evidence_recall"],
                    "expanded_supporting_f1": expanded_metrics["supporting_f1"],
                }
                rows_by_strategy[s].append(row)
                all_rows.append(row)
    finally:
        store.close()

    _, peak_rss_end = get_rss_mib()
    build_stats["peak_rss_mib"] = max(build_stats["peak_rss_mib"], peak_rss_end)

    by_strategy = {s: aggregate_rows(rows_by_strategy[s]) for s in STRATEGIES}
    by_type: dict[str, dict[str, Any]] = {}
    q_types = sorted({q.query_type for q in queries})
    for qt in q_types:
        by_type[qt] = {
            s: aggregate_rows([r for r in rows_by_strategy[s] if r["query_type"] == qt])
            for s in STRATEGIES
        }

    summary = {
        "dataset": bundle.name,
        "setting": bundle.setting,
        "version": bundle.version,
        "split": split,
        "top_k": top_k,
        "overall_query_count": len(queries),
        "cold_model_load_ms": round(cold_load_ms, 2),
        "build_stats": build_stats,
        "by_strategy": by_strategy,
        "by_query_type": by_type,
    }
    manifest = {
        "commit_sha": _git_sha(),
        "dataset_manifest": bundle.manifest,
        "split": split,
        "top_k": top_k,
        "batch_size": batch_size,
        "model_name": embedder.model_name,
        "model_revision": getattr(embedder, "model_revision", ""),
        "dimension": embedder.dimension,
        "max_seq_length": embedder.max_seq_length,
        "engine_config": {
            "sufficiency_threshold": cfg.evidence.sufficiency_threshold,
            "max_retrieval_ops": cfg.budget.max_retrieval_ops,
            "max_time_ms": cfg.budget.max_time_ms,
            "rrf_k": cfg.budget.rrf_k,
            "preserve_graph_bridges": cfg.budget.preserve_graph_bridges,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
        },
    }

    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report_md = _render_markdown_report(bundle, split, top_k, build_stats, cold_load_ms, summary)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5 B1-B6 retrieval benchmarks on CPU.")
    parser.add_argument("--dataset", choices=("beir_scifact", "hotpotqa", "tech_supplemental"), required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--queries-path", type=Path, default=None, help="Required for tech_supplemental.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--max-corpus-docs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.dataset == "beir_scifact":
        bundle = load_beir_collection(
            args.data_path,
            sample_size=args.sample_size,
            max_corpus_docs=args.max_corpus_docs,
            seed=args.seed,
            val_fraction=args.val_fraction,
        )
    elif args.dataset == "hotpotqa":
        bundle = load_hotpotqa_distractor(
            args.data_path,
            sample_size=args.sample_size,
            seed=args.seed,
            val_fraction=args.val_fraction,
        )
    else:
        if args.queries_path is None:
            raise SystemExit("--queries-path is required for tech_supplemental")
        bundle = load_technical_supplemental(args.data_path, args.queries_path)

    embedder = SentenceTransformerEmbedder(
        DEFAULT_EMBEDDING_MODEL,
        model_revision=DEFAULT_EMBEDDING_REVISION,
        allow_truncation=False,
    )
    summary = run_benchmark(
        bundle,
        split=args.split,
        out_dir=args.out_dir,
        index_dir=args.index_dir,
        embedder=embedder,
        top_k=args.top_k,
        batch_size=args.batch_size,
    )
    print(Path(args.out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"Artifacts saved under: {args.out_dir} (queries={summary['overall_query_count']})")


if __name__ == "__main__":
    main()
