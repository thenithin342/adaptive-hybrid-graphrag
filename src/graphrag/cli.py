"""Minimal CPU-first CLI demo for indexing, querying, and inspecting GraphRAG traces.

Defaults to API-free MockGroundedGenerator (clearly flagged as testing-only).
No extra frontend frameworks or dependencies required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from graphrag.config import EngineBudgetConfig, EngineConfig, GenerationConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.env import load_dotenv
from graphrag.generation import MockGroundedGenerator
from graphrag.graph import GraphRetriever, KnowledgeGraph
from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    Embedder,
    NumPyVectorIndex,
    SQLiteChunkStore,
    SentenceTransformerEmbedder,
)
from graphrag.ingestion import load_corpus_documents
from graphrag.pipeline import GraphRAGPipeline, initialize_and_sync_indexes
from graphrag.providers import APIBudget, DEFAULT_GEMINI_MODEL, GeminiGenerator
from graphrag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever


class _CLIMockEmbedder:
    """Deterministic zero-dependency hash embedder for API-free/model-free demos."""

    model_name = "cli-mock-hash-32d"
    model_revision = "mock-v1"
    dimension = 32
    max_seq_length = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().split():
                idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=2).hexdigest(), 16) % self.dimension
                out[i, idx] += 1.0
            norm = float(np.linalg.norm(out[i]))
            if norm > 0.0:
                out[i] /= norm
        return out


def _make_embedder(kind: str) -> Embedder:
    if kind == "minilm":
        return SentenceTransformerEmbedder(
            DEFAULT_EMBEDDING_MODEL,
            model_revision=DEFAULT_EMBEDDING_REVISION,
            allow_truncation=False,
        )
    return _CLIMockEmbedder()


def _format_record(rec: Any, *, as_json: bool = False) -> str:
    res = rec.result
    trace = res.trace
    graph_paths = [
        r
        for cand in res.candidates
        for r in cand.reasons
        if "->[" in r or "<-[" in r
    ]
    payload = {
        "query": res.query,
        "provider": rec.generation_response.provider if rec.generation_response else "skipped",
        "model": rec.generation_response.model if rec.generation_response else "none",
        "is_mock_testing_only": bool(
            rec.generation_response
            and (rec.generation_response.metadata or {}).get("testing_only", False)
        ),
        "initial_route": trace.initial_route,
        "strategies_used": list(trace.strategies_used),
        "escalated": trace.escalated,
        "sufficiency_score": round(trace.sufficiency_score, 4) if trace.sufficiency_score is not None else None,
        "abstained": res.abstained,
        "stop_reason": trace.stop_reason,
        "retrieval_ops": rec.retrieval_record.retrieval_ops,
        "retrieval_ms": round(rec.retrieval_ms, 2),
        "generation_ms": round(rec.generation_ms, 2),
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "citations": list(res.citations),
        "graph_paths": graph_paths[:10],
        "retrieved_chunks": [
            {"chunk_id": c.chunk.chunk_id, "source": c.chunk.source, "retriever": c.retriever, "score": round(c.score, 4)}
            for c in res.candidates[:8]
        ],
        "answer": res.answer,
    }
    if as_json:
        return json.dumps(payload, indent=2)

    lines = [
        f"Query: {payload['query']}",
        f"Route: {payload['initial_route']} | Used: {payload['strategies_used']} | Escalated: {payload['escalated']} | Ops: {payload['retrieval_ops']}",
        f"Sufficiency: {payload['sufficiency_score']} | Abstained: {payload['abstained']} | Stop: {payload['stop_reason']}",
        f"Latency: retrieval={payload['retrieval_ms']:.2f} ms, generation={payload['generation_ms']:.2f} ms | Tokens: prompt={payload['prompt_tokens']}, completion={payload['completion_tokens']}",
    ]
    if payload["graph_paths"]:
        lines.append("Graph Paths: " + "; ".join(payload["graph_paths"]))
    if payload["abstained"]:
        lines.append(f"Answer: [ABSTAINED — {payload['stop_reason']}]")
    else:
        tag = " [MOCK — testing only, not a real LLM]" if payload["is_mock_testing_only"] else ""
        lines.append(f"Answer{tag}: {payload['answer']}")
        lines.append(f"Citations ({len(payload['citations'])}): {', '.join(payload['citations'])}")
    if payload["retrieved_chunks"]:
        lines.append("Retrieved:")
        for ch in payload["retrieved_chunks"][:5]:
            lines.append(f"  - {ch['chunk_id']} ({ch['source']}, {ch['retriever']}={ch['score']:.4f})")
    return "\n".join(lines)


def _cmd_index(corpus: Path, index_dir: Path, embedder_kind: str, prune_missing: bool) -> dict[str, Any]:
    docs = load_corpus_documents(corpus)
    index_dir.mkdir(parents=True, exist_ok=True)
    store = SQLiteChunkStore(index_dir / "store.sqlite")
    emb = _make_embedder(embedder_kind)
    try:
        _, kg, info = initialize_and_sync_indexes(
            docs,
            store,
            index_dir / "vectors",
            index_dir / "graph.json",
            emb,
            prune_missing=prune_missing,
        )
        return {
            "corpus": str(corpus),
            "index_dir": str(index_dir),
            "embedder": emb.model_name,
            "docs": len(docs),
            "chunks": store.chunk_count(),
            "graph_nodes": kg.node_count,
            "graph_edges": kg.edge_count,
            "rebuilt_legacy_vectors": info["rebuilt_legacy_vectors"],
        }
    finally:
        store.close()


def _cmd_query(
    index_dir: Path,
    question: str,
    *,
    embedder_kind: str = "mock",
    provider: str = "mock",
    model: str | None = None,
    top_k: int = 5,
    max_calls: int = 10,
    max_tokens: int = 20_000,
    as_json: bool = False,
) -> str:
    store = SQLiteChunkStore(index_dir / "store.sqlite")
    emb = _make_embedder(embedder_kind)
    try:
        vec = NumPyVectorIndex.load(
            index_dir / "vectors",
            expected_model_name=emb.model_name,
            expected_model_revision=getattr(emb, "model_revision", ""),
            expected_dimension=emb.dimension,
        )
        kg = KnowledgeGraph.load(index_dir / "graph.json")
        kg.reconcile_with_store(store)
        bm25 = BM25Retriever(store)
        dense = DenseRetriever(store, vec, emb)
        hybrid = HybridRRFRetriever([bm25, dense])
        graph = GraphRetriever(store, kg)
        cfg = EngineConfig(
            budget=EngineBudgetConfig(top_k=top_k, max_retrieval_ops=3),
            generation=GenerationConfig(
                provider=provider,
                model=model or (DEFAULT_GEMINI_MODEL if provider == "gemini" else "mock-grounded-v1"),
            ),
        )
        engine = AdaptiveRetrievalEngine(
            {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid, "graph": graph},
            knowledge_graph=kg,
            config=cfg,
        )
        gen = (
            GeminiGenerator(
                model=cfg.generation.model,
                budget=APIBudget(max_calls=max_calls, max_total_tokens=max_tokens),
            )
            if provider == "gemini"
            else MockGroundedGenerator()
        )
        pipe = GraphRAGPipeline(engine, generator=gen, generation_config=cfg.generation)
        rec = pipe.answer(question, top_k=top_k)
        return _format_record(rec, as_json=as_json)
    finally:
        store.close()


def _cmd_demo(corpus: Path, *, embedder_kind: str = "mock", as_json: bool = False) -> str:
    with tempfile.TemporaryDirectory() as td:
        idx = Path(td) / "idx"
        _cmd_index(corpus, idx, embedder_kind, prune_missing=False)
        queries = [
            "Which division owns the system developed by Elena's team?",
            "What is the secret launch code for Mars Mission 2099?",
        ]
        blocks = [
            _cmd_query(idx, q, embedder_kind=embedder_kind, provider="mock", as_json=as_json)
            for q in queries
        ]
        if as_json:
            return json.dumps([json.loads(b) for b in blocks], indent=2)
        return "\n\n---\n\n".join(blocks)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(".env")
    parser = argparse.ArgumentParser(prog="graphrag", description="Adaptive Hybrid GraphRAG CPU-first CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Index a local TXT/Markdown/HTML corpus.")
    p_idx.add_argument("--corpus", type=Path, required=True)
    p_idx.add_argument("--index-dir", type=Path, required=True)
    p_idx.add_argument("--embedder", choices=("mock", "minilm"), default="mock")
    p_idx.add_argument("--prune-missing", action="store_true")

    p_q = sub.add_parser("query", help="Ask a question against a persisted index.")
    p_q.add_argument("--index-dir", type=Path, required=True)
    p_q.add_argument("--question", required=True)
    p_q.add_argument("--embedder", choices=("mock", "minilm"), default="mock")
    p_q.add_argument("--provider", choices=("mock", "gemini"), default="mock")
    p_q.add_argument("--model", default=None)
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--max-calls", type=int, default=10, help="Explicit API attempt budget for --provider gemini.")
    p_q.add_argument("--max-tokens", type=int, default=20_000, help="Explicit API token budget for --provider gemini.")
    p_q.add_argument("--json", action="store_true")

    p_demo = sub.add_parser("demo", help="Run zero-config API-free 3-hop + abstention demo.")
    p_demo.add_argument("--corpus", type=Path, default=Path("tests/fixtures/multihop_corpus"))
    p_demo.add_argument("--embedder", choices=("mock", "minilm"), default="mock")
    p_demo.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "index":
        print(json.dumps(_cmd_index(args.corpus, args.index_dir, args.embedder, args.prune_missing), indent=2))
    elif args.cmd == "query":
        print(
            _cmd_query(
                args.index_dir,
                args.question,
                embedder_kind=args.embedder,
                provider=args.provider,
                model=args.model,
                top_k=args.top_k,
                max_calls=args.max_calls,
                max_tokens=args.max_tokens,
                as_json=args.json,
            )
        )
    else:
        print(_cmd_demo(args.corpus, embedder_kind=args.embedder, as_json=args.json))


if __name__ == "__main__":
    main()
