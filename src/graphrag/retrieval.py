"""Lexical, dense, and fixed hybrid Reciprocal Rank Fusion (RRF) retrievers."""

from __future__ import annotations

from collections.abc import Sequence

from graphrag.indexes import Embedder, NumPyVectorIndex, SQLiteChunkStore
from graphrag.models import Candidate, Chunk, Retriever


class BM25Retriever:
    """SQLite FTS5/BM25 lexical retriever."""

    name = "bm25"

    def __init__(self, store: SQLiteChunkStore) -> None:
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        return self.store.search_bm25(query, top_k=top_k)


class DenseRetriever:
    """Exact cosine-similarity dense retriever backed by NumPy and a lazy CPU embedder."""

    name = "dense"

    def __init__(
        self,
        store: SQLiteChunkStore,
        vector_index: NumPyVectorIndex,
        embedder: Embedder,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        if top_k <= 0 or not query or not query.strip() or len(self.vector_index) == 0:
            return []
        if not self.vector_index.matches_embedder(self.embedder):
            raise ValueError(
                "Incompatible embedding model for vector index: "
                f"index=({self.vector_index.model_name!r}, "
                f"{self.vector_index.model_revision!r}, dim={self.vector_index.dimension}), "
                f"embedder=({self.embedder.model_name!r}, "
                f"{getattr(self.embedder, 'model_revision', '')!r}, "
                f"dim={self.embedder.dimension})"
            )
        query_vec = self.embedder.embed([query])[0]
        hits = self.vector_index.search(query_vec, top_k=top_k)
        chunk_map = self.store.get_chunks_by_ids([cid for cid, _ in hits])
        results: list[Candidate] = []
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                continue
            results.append(
                Candidate(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    retriever=self.name,
                    reasons=(f"cosine:{score:.4f}",),
                )
            )
        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Candidate]],
    *,
    k: int = 60,
    top_k: int = 5,
    retriever_name: str = "hybrid_rrf",
) -> list[Candidate]:
    """Fuse ranked candidate lists using RRF: sum(1 / (k + rank)).

    Deduplicates repeated chunk_ids within a single list (keeping its first/best
    rank). Missing candidates contribute 0. Breaks ties deterministically by chunk_id.
    """
    if k <= 0:
        raise ValueError("RRF parameter k must be positive")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    reasons: dict[str, list[str]] = {}

    for candidates in ranked_lists:
        seen_in_list: set[str] = set()
        for idx, cand in enumerate(candidates, start=1):
            cid = cand.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            rank = cand.rank if cand.rank > 0 else idx
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
            chunks.setdefault(cid, cand.chunk)
            cand_reasons = reasons.setdefault(cid, [])
            cand_reasons.append(f"{cand.retriever}:rank={rank}:raw={cand.score:.6f}")
            # Preserve graph reasoning paths through fusion without changing RRF math.
            for r in cand.reasons:
                if ("->[" in r or "<-[" in r) and r not in cand_reasons:
                    cand_reasons.append(r)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        Candidate(
            chunk=chunks[cid],
            score=score,
            rank=rank,
            retriever=retriever_name,
            reasons=tuple(reasons[cid]),
        )
        for rank, (cid, score) in enumerate(ordered[:top_k], start=1)
    ]


class HybridRRFRetriever:
    """Fixed hybrid retriever combining multiple retrievers with RRF."""

    name = "hybrid_rrf"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        *,
        k: int = 60,
        candidate_multiplier: int = 2,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRRFRetriever requires at least one retriever")
        self.retrievers = tuple(retrievers)
        self.k = k
        self.candidate_multiplier = max(1, candidate_multiplier)

    def retrieve(self, query: str, top_k: int = 5) -> list[Candidate]:
        if top_k <= 0 or not query or not query.strip():
            return []
        pool_k = top_k * self.candidate_multiplier
        ranked_lists = [r.retrieve(query, top_k=pool_k) for r in self.retrievers]
        return reciprocal_rank_fusion(
            ranked_lists,
            k=self.k,
            top_k=top_k,
            retriever_name=self.name,
        )
