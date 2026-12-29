"""Reproducible M6 ablation runner (A0-A8), graph extraction comparison, and bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from benchmarks.datasets import (
    BenchmarkQuery,
    DatasetBundle,
    load_beir_collection,
    load_hotpotqa_distractor,
    load_technical_supplemental,
)
from benchmarks.metrics import aggregate_rows, compute_query_metrics, dedupe_preserve_order
from benchmarks.run_eval import (
    _git_info,
    _load_dataset_file_hashes,
    build_or_load_shared_indexes,
    get_rss_mib,
)
from graphrag.config import EngineBudgetConfig, EngineConfig, EvidenceConfig, RouterConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.evidence import EvidenceChecker
from graphrag.graph import GraphRetriever, GraphTraversalConfig, KnowledgeGraph
from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    SentenceTransformerEmbedder,
)
from graphrag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever
from graphrag.routing import RoutingDecision

ABLATION_IDS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")

ABLATION_DESCRIPTIONS: dict[str, str] = {
    "A0": "Complete adaptive system (rule router, escalation enabled).",
    "A1": "Fixed initial hybrid_rrf route with fallback escalation retained.",
    "A2": "Fallback disabled (allow_escalation=False; full initial strategy incl. both hybrid_rrf components executes).",
    "A3": "Graph retrieval disabled (removes graph retriever only; router/evidence checker retain KG reference).",
    "A4": "BM25 retrieval disabled.",
    "A5": "Dense retrieval disabled.",
    "A6": "Abstention policy disabled for retrieval-only evaluation (evidence checker still guides escalation).",
    "A7": "Tighter graph-pruning budget sensitivity (max_hops=1, max_expanded_nodes=8, max_edges=50).",
    "A8": "Graph bridge preservation disabled (preserve_graph_bridges=False).",
}


class _FixedStrategyRouter:
    def __init__(self, strategy: str) -> None:
        self.strategy = strategy

    def route(self, query: str) -> RoutingDecision:
        return RoutingDecision(strategy=self.strategy, triggered_rules=("ablation_fixed_route",))


def paired_bootstrap_ci(
    baseline_vals: Sequence[float],
    variant_vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute paired mean difference (variant - baseline) with bootstrap 95% CI."""
    if len(baseline_vals) != len(variant_vals) or not baseline_vals:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": len(baseline_vals)}
    diffs = [float(v) - float(b) for b, v in zip(baseline_vals, variant_vals)]
    mean_diff = statistics.mean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boot_means = sorted(
        statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(n_resamples)
    )
    lo_idx = int((alpha / 2.0) * (n_resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_resamples - 1))
    return {
        "mean_diff": round(mean_diff, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
        "n": n,
    }


def run_graph_extraction_comparison(
    store,
    queries: Sequence[BenchmarkQuery],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compare strict_rules vs extended_rules (explicit-only and +associative MENTIONS)."""
    configs = [
        ("strict_rules", "strict_rules", False),
        ("extended_explicit", "extended_rules", False),
        ("extended_with_mentions", "extended_rules", True),
    ]
    chunks = store.all_chunks()
    results: dict[str, Any] = {}
    for label, mode, mentions in configs:
        t0 = time.perf_counter()
        kg = KnowledgeGraph(extraction_mode=mode, include_associative_mentions=mentions)
        kg.add_chunks(chunks)
        build_ms = (time.perf_counter() - t0) * 1000
        _, peak_rss = get_rss_mib()
        retriever = GraphRetriever(store, kg)

        linked = 0
        recalls: list[float] = []
        hits_nonzero = 0
        for bq in queries:
            if not bq.answerable:
                continue
            seeds, _, _ = kg.link_query_entities(bq.query)
            if seeds:
                linked += 1
            cands = retriever.retrieve(bq.query, top_k=top_k)
            if cands:
                hits_nonzero += 1
            doc_ids = dedupe_preserve_order([c.chunk.doc_id for c in cands])[:top_k]
            m = compute_query_metrics(doc_ids, bq.gold_doc_ids, bq.qrels, k=top_k)
            if m["recall_at_k"] is not None:
                recalls.append(m["recall_at_k"])

        ans_count = sum(1 for q in queries if q.answerable)
        kinds = kg.edge_kind_counts()
        results[label] = {
            "nodes": kg.node_count,
            "edges_total": kg.edge_count,
            "edges_explicit": kinds["explicit"],
            "edges_associative": kinds["associative"],
            "build_ms": round(build_ms, 2),
            "peak_rss_mib": peak_rss,
            "query_link_rate": round(linked / max(1, ans_count), 4),
            "nonempty_retrieval_rate": round(hits_nonzero / max(1, ans_count), 4),
            "mean_recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0.0,
        }
    return results


def _build_ablation_engine(
    ablation_id: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    graph_default: GraphRetriever,
    graph_pruned: GraphRetriever,
    kg: KnowledgeGraph,
    base_cfg: EngineConfig,
) -> tuple[AdaptiveRetrievalEngine, bool]:
    """Return (engine, disable_abstention_for_retrieval_eval)."""
    all_ret = {
        "bm25": bm25,
        "dense": dense,
        "hybrid_rrf": HybridRRFRetriever([bm25, dense], k=base_cfg.budget.rrf_k),
        "graph": graph_default,
    }
    if ablation_id == "A0":
        return AdaptiveRetrievalEngine(all_ret, knowledge_graph=kg, config=base_cfg), False
    if ablation_id == "A1":
        # Router disabled -> fixed hybrid_rrf initial route.
        return (
            AdaptiveRetrievalEngine(
                all_ret,
                knowledge_graph=kg,
                router=_FixedStrategyRouter("hybrid_rrf"),
                config=base_cfg,
            ),
            False,
        )
    if ablation_id == "A2":
        # Pure fallback disabled: execute full initial route (incl. both hybrid_rrf components).
        cfg = replace(base_cfg, budget=replace(base_cfg.budget, allow_escalation=False))
        return AdaptiveRetrievalEngine(all_ret, knowledge_graph=kg, config=cfg), False
    if ablation_id == "A3":
        # Graph retrieval disabled.
        ret = {k: v for k, v in all_ret.items() if k != "graph"}
        cfg = replace(base_cfg, budget=replace(base_cfg.budget, escalation_order=("bm25", "dense")))
        return AdaptiveRetrievalEngine(ret, knowledge_graph=kg, config=cfg), False
    if ablation_id == "A4":
        # BM25 disabled.
        ret = {"dense": dense, "graph": graph_default}
        cfg = replace(base_cfg, budget=replace(base_cfg.budget, escalation_order=("dense", "graph")))
        return AdaptiveRetrievalEngine(ret, knowledge_graph=kg, config=cfg), False
    if ablation_id == "A5":
        # Dense disabled.
        ret = {"bm25": bm25, "graph": graph_default}
        cfg = replace(base_cfg, budget=replace(base_cfg.budget, escalation_order=("bm25", "graph")))
        return AdaptiveRetrievalEngine(ret, knowledge_graph=kg, config=cfg), False
    if ablation_id == "A6":
        # Abstention disabled (retrieval-only evaluation).
        return AdaptiveRetrievalEngine(all_ret, knowledge_graph=kg, config=base_cfg), True
    if ablation_id == "A7":
        # Tight alternative graph pruning budget.
        ret = {**all_ret, "graph": graph_pruned}
        return AdaptiveRetrievalEngine(ret, knowledge_graph=kg, config=base_cfg), False
    if ablation_id == "A8":
        # Bridge preservation disabled.
        cfg = replace(base_cfg, budget=replace(base_cfg.budget, preserve_graph_bridges=False))
        return AdaptiveRetrievalEngine(all_ret, knowledge_graph=kg, config=cfg), False
    raise ValueError(f"Unknown ablation_id: {ablation_id!r}")


def run_ablations(
    bundle: DatasetBundle,
    *,
    split: str,
    index_dir: Path,
    out_dir: Path,
    embedder: Any,
    top_k: int = 5,
    graph_mode: str = "strict_rules",
    include_mentions: bool = False,
    evidence_threshold: float = 0.62,
    ablation_ids: Sequence[str] = ABLATION_IDS,
) -> dict[str, Any]:
    queries = bundle.val_queries if split == "validation" else bundle.test_queries
    if not queries:
        raise ValueError(f"No queries in split={split!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(embedder, "_load") and not getattr(embedder, "is_loaded", True):
        embedder._load()

    store, vec_index, _, build_stats = build_or_load_shared_indexes(
        bundle.docs, index_dir, embedder, batch_size=32
    )
    try:
        kg = KnowledgeGraph(
            extraction_mode=graph_mode, include_associative_mentions=include_mentions
        )
        kg.add_chunks(store.all_chunks())

        bm25 = BM25Retriever(store)
        dense = DenseRetriever(store, vec_index, embedder)
        graph_default = GraphRetriever(store, kg)
        graph_pruned = GraphRetriever(
            store,
            kg,
            config=GraphTraversalConfig(max_hops=1, max_expanded_nodes=8, max_edges=50),
        )
        base_cfg = EngineConfig(
            router=RouterConfig(),
            evidence=EvidenceConfig(sufficiency_threshold=evidence_threshold),
            budget=EngineBudgetConfig(top_k=top_k, max_retrieval_ops=3),
        )

        # Warmup once.
        bm25.retrieve(queries[0].query, top_k=top_k)
        dense.retrieve(queries[0].query, top_k=top_k)
        graph_default.retrieve(queries[0].query, top_k=top_k)

        rows_by_ablation: dict[str, list[dict[str, Any]]] = {}
        all_rows: list[dict[str, Any]] = []
        for aid in ablation_ids:
            engine, disable_abs = _build_ablation_engine(
                aid, bm25, dense, graph_default, graph_pruned, kg, base_cfg
            )
            a_rows: list[dict[str, Any]] = []
            for bq in queries:
                t0 = time.perf_counter()
                rec = engine.run(bq.query, top_k=top_k)
                ms = (time.perf_counter() - t0) * 1000
                cands = rec.result.candidates
                full_doc_ids = dedupe_preserve_order([c.chunk.doc_id for c in cands])
                strict_doc_ids = full_doc_ids[:top_k]
                m = compute_query_metrics(strict_doc_ids, bq.gold_doc_ids, bq.qrels, k=top_k)
                policy_abs = (len(cands) == 0) if disable_abs else rec.result.abstained
                row = {
                    "ablation": aid,
                    "query_id": bq.query_id,
                    "query_type": bq.query_type,
                    "answerable": bq.answerable,
                    "abstained": policy_abs,
                    "policy_abstained": policy_abs,
                    "initial_route": rec.result.trace.initial_route,
                    "escalated": rec.result.trace.escalated,
                    "retrieval_ops": rec.retrieval_ops,
                    "budget_exceeded": rec.budget_exceeded,
                    "stop_reason": rec.result.trace.stop_reason,
                    "latency_ms": round(ms, 3),
                    "retrieved_chunk_count": len(cands),
                    "unique_doc_count": len(full_doc_ids),
                    **m,
                }
                a_rows.append(row)
                all_rows.append(row)
            rows_by_ablation[aid] = a_rows

        summaries = {aid: aggregate_rows(rows_by_ablation[aid]) for aid in ablation_ids}
        paired_vs_a0: dict[str, Any] = {}
        if "A0" in rows_by_ablation:
            a0 = {r["query_id"]: r for r in rows_by_ablation["A0"]}
            for aid in ablation_ids:
                if aid == "A0":
                    continue
                cur = {r["query_id"]: r for r in rows_by_ablation[aid]}
                shared = sorted(set(a0) & set(cur))
                ans = [q for q in shared if a0[q]["answerable"]]
                paired_vs_a0[aid] = {
                    "recall_at_k": paired_bootstrap_ci(
                        [a0[q]["recall_at_k"] for q in ans if a0[q]["recall_at_k"] is not None],
                        [cur[q]["recall_at_k"] for q in ans if a0[q]["recall_at_k"] is not None],
                    ),
                    "all_evidence_recall": paired_bootstrap_ci(
                        [a0[q]["all_evidence_recall"] for q in ans if a0[q]["all_evidence_recall"] is not None],
                        [cur[q]["all_evidence_recall"] for q in ans if a0[q]["all_evidence_recall"] is not None],
                    ),
                    "latency_ms": paired_bootstrap_ci(
                        [a0[q]["latency_ms"] for q in shared],
                        [cur[q]["latency_ms"] for q in shared],
                    ),
                    "retrieval_ops": paired_bootstrap_ci(
                        [a0[q]["retrieval_ops"] for q in shared],
                        [cur[q]["retrieval_ops"] for q in shared],
                    ),
                }

        graph_cmp = run_graph_extraction_comparison(store, queries, top_k=top_k)
        commit_sha, dirty = _git_info()
        result = {
            "dataset": bundle.name,
            "setting": bundle.setting,
            "split": split,
            "graph_mode": graph_mode,
            "include_mentions": include_mentions,
            "evidence_threshold": evidence_threshold,
            "query_count": len(queries),
            "ablation_descriptions": ABLATION_DESCRIPTIONS,
            "bootstrap_settings": {"n_resamples": 2000, "seed": 42, "alpha": 0.05},
            "build_stats": build_stats,
            "ablations": summaries,
            "paired_vs_A0": paired_vs_a0,
            "graph_extraction_comparison": graph_cmp,
        }
        manifest = {
            "commit_sha": commit_sha,
            "dirty_worktree": dirty,
            "command": " ".join(sys.argv),
            "dataset_manifest": bundle.manifest,
            "dataset_file_hashes": _load_dataset_file_hashes(),
            "corpus_fingerprint": build_stats["corpus_fingerprint"],
            "index_config_fingerprint": build_stats["config_fingerprint"],
            "query_ids": [q.query_id for q in queries],
            "split": split,
            "top_k": top_k,
            "graph_mode": graph_mode,
            "include_mentions": include_mentions,
            "model_name": embedder.model_name,
            "model_revision": getattr(embedder, "model_revision", ""),
            "engine_config": asdict(base_cfg),
            "ablation_descriptions": ABLATION_DESCRIPTIONS,
            "bootstrap_settings": {"n_resamples": 2000, "seed": 42, "alpha": 0.05},
            "note": "Historical M6 artifacts (m6_*) used max_retrieval_ops=1 for A2 (one-op limit). m6v2_* uses allow_escalation=False.",
        }
        with open(out_dir / "ablation_results.jsonl", "w", encoding="utf-8") as fh:
            for r in all_rows:
                fh.write(json.dumps(r) + "\n")
        (out_dir / "ablation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out_dir / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return result
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 ablations and graph coverage study.")
    parser.add_argument("--dataset", choices=("beir_scifact", "hotpotqa", "tech_supplemental"), required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--queries-path", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--max-corpus-docs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--graph-mode", choices=("strict_rules", "extended_rules"), default="strict_rules")
    parser.add_argument("--include-mentions", action="store_true")
    parser.add_argument("--evidence-threshold", type=float, default=0.62)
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
        bundle = load_technical_supplemental(args.data_path, args.queries_path)

    embedder = SentenceTransformerEmbedder(
        DEFAULT_EMBEDDING_MODEL,
        model_revision=DEFAULT_EMBEDDING_REVISION,
        allow_truncation=False,
    )
    res = run_ablations(
        bundle,
        split=args.split,
        index_dir=args.index_dir,
        out_dir=args.out_dir,
        embedder=embedder,
        top_k=args.top_k,
        graph_mode=args.graph_mode,
        include_mentions=args.include_mentions,
        evidence_threshold=args.evidence_threshold,
    )
    print(json.dumps({"graph_extraction_comparison": res["graph_extraction_comparison"]}, indent=2))
    print("\nAblations (A0-A8):")
    for aid, st in res["ablations"].items():
        sk = st["strict_top_k"]
        ap = st["abstention_policy"]
        print(
            f"  {aid}: R@K={sk['recall_at_k']} AllEv={sk['all_evidence_recall']} "
            f"MRR={sk['mrr_at_k']} nDCG={sk['ndcg_at_k']} med={st['latency']['median_ms']:.2f}ms "
            f"ops={st['avg_retrieval_ops']:.2f} esc={st['escalation_rate']:.2f} "
            f"F-Abs={ap['false_abstention_rate']} Acc-Miss={ap['accepted_missing_evidence_rate']}"
        )


if __name__ == "__main__":
    main()
