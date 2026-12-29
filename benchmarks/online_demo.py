"""Opt-in simulated demo exercising GraphRAGPipeline + LangSmithTracer + OnlineEvaluator.

Clearly tagged as traffic_type='simulated_demo' (NOT production traffic).
Defaults to offline mock generation unless --live is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from graphrag.config import EngineBudgetConfig, EngineConfig, GenerationConfig
from graphrag.engine import AdaptiveRetrievalEngine
from graphrag.env import load_dotenv
from graphrag.generation import MockGroundedGenerator
from graphrag.graph import GraphRetriever, KnowledgeGraph
from graphrag.indexes import SQLiteChunkStore, index_documents
from graphrag.ingestion import load_corpus_documents
from graphrag.observability import LangSmithTracer, OnlineEvaluator
from graphrag.pipeline import GraphRAGPipeline
from graphrag.providers import APIBudget, DiskResponseCache, GeminiGenerator, GroqJudge
from graphrag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever
from graphrag.indexes import NumPyVectorIndex
from tests.test_m1_offline import DeterministicMockEmbedder


def run_demo(*, live: bool = False, sample_rate: float = 1.0) -> dict[str, object]:
    load_dotenv(".env")
    docs = load_corpus_documents(Path("tests/fixtures/multihop_corpus"))
    emb = DeterministicMockEmbedder(dim=32)

    with tempfile.TemporaryDirectory() as td:
        store = SQLiteChunkStore(Path(td) / "store.sqlite")
        vec = NumPyVectorIndex(emb.dimension, model_name=emb.model_name, model_revision="demo", max_seq_length=emb.max_seq_length)
        index_documents(docs, store, vec, emb)
        kg = KnowledgeGraph()
        kg.add_chunks(store.all_chunks())

        bm25 = BM25Retriever(store)
        dense = DenseRetriever(store, vec, emb)
        hybrid = HybridRRFRetriever([bm25, dense])
        graph = GraphRetriever(store, kg)
        cfg = EngineConfig(
            budget=EngineBudgetConfig(top_k=5, max_retrieval_ops=3),
            generation=GenerationConfig(provider="gemini" if live else "mock"),
        )
        engine = AdaptiveRetrievalEngine(
            {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid, "graph": graph},
            knowledge_graph=kg,
            config=cfg,
        )

        cache = DiskResponseCache("artifacts/api_cache")
        gen_budget = APIBudget(max_calls=10, max_total_tokens=20_000)
        judge_budget = APIBudget(max_calls=10, max_total_tokens=20_000)
        generator = GeminiGenerator(cache=cache, budget=gen_budget) if live else MockGroundedGenerator()
        judge = GroqJudge(cache=cache, budget=judge_budget) if live else None
        tracer = LangSmithTracer(enabled=True) if live else LangSmithTracer(enabled=False)
        evaluator = OnlineEvaluator(
            tracer=tracer,
            judge=judge,
            sample_rate=sample_rate,
            max_queue=8,
            budget=judge_budget,
            seed=42,
            traffic_type="simulated_demo",
        )
        pipeline = GraphRAGPipeline(
            engine,
            generator=generator,
            generation_config=cfg.generation,
            tracer=tracer,
            online_evaluator=evaluator,
        )

        queries = [
            "Which division owns the system developed by Elena's team?",
            "What is the secret launch code for Mars Mission 2099?",
        ]
        outputs = []
        for q in queries:
            rec = pipeline.answer(q)
            outputs.append(
                {
                    "query": q,
                    "abstained": rec.result.abstained,
                    "stop_reason": rec.result.trace.stop_reason,
                    "citations": list(rec.result.citations),
                    "answer": rec.result.answer,
                }
            )
        evaluator.shutdown(timeout_s=10.0)
        store.close()

        return {
            "mode": "live_simulated_demo" if live else "offline_mock_demo",
            "traffic_type": "simulated_demo",
            "langsmith_enabled": tracer.enabled,
            "langsmith_project": tracer.project if tracer.enabled else None,
            "langsmith_run_ids": tracer.emitted_run_ids,
            "langsmith_errors": tracer.errors,
            "online_evaluator_stats": evaluator.stats(),
            "generator_budget": gen_budget.snapshot() if live else None,
            "judge_budget": judge_budget.snapshot() if live else None,
            "outputs": outputs,
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Opt-in simulated demo for OnlineEvaluator + LangSmith.")
    p.add_argument("--live", action="store_true", help="Use live Gemini/Groq/LangSmith from .env.")
    p.add_argument("--sample-rate", type=float, default=1.0)
    args = p.parse_args()
    print(json.dumps(run_demo(live=args.live, sample_rate=args.sample_rate), indent=2))


if __name__ == "__main__":
    main()
