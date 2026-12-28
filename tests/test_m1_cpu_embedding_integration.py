"""Integration test using the real CPU-only all-MiniLM-L6-v2 embedding model.

Excluded from standard offline pytest runs; invoke explicitly with:
    .venv\\Scripts\\python.exe -m pytest -m integration -v
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from graphrag.indexes import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION,
    NumPyVectorIndex,
    SentenceTransformerEmbedder,
    SQLiteChunkStore,
    index_documents,
)
from graphrag.ingestion import (
    ParsedDocument,
    compute_doc_id,
    compute_text_hash,
    load_corpus_documents,
)
from graphrag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever

CORPUS_DIR = Path(__file__).parent / "fixtures" / "corpus"


@pytest.mark.integration
def test_real_cpu_minilm_paraphrase_and_strict_token_budget(tmp_path: Path) -> None:
    embedder = SentenceTransformerEmbedder(
        DEFAULT_EMBEDDING_MODEL,
        model_revision=DEFAULT_EMBEDDING_REVISION,
        allow_truncation=False,
    )
    assert embedder.is_loaded is False

    docs = load_corpus_documents(CORPUS_DIR)
    # Include an oversized synthetic document with long identifiers & Unicode.
    oversized_text = (
        "LongToken-" + ("XYZ98765-" * 80) + " " + ("電池メンテナンス🔋" * 80)
    )
    oversized_doc = ParsedDocument(
        doc_id=compute_doc_id("oversized.txt"),
        source="oversized.txt",
        title="Oversized",
        text=oversized_text,
        content_hash=compute_text_hash(oversized_text),
        sections=(("", oversized_text),),
    )

    with SQLiteChunkStore(tmp_path / "store.sqlite") as store:
        vec_index = NumPyVectorIndex(
            embedder.dimension,
            model_name=embedder.model_name,
            model_revision=embedder.model_revision,
        )
        index_documents([*docs, oversized_doc], store, vec_index, embedder)
        assert embedder.is_loaded is True
        assert embedder.dimension == 384
        assert embedder.max_seq_length == 256
        assert embedder.truncated_count == 0

        # Persist with pickle-free format and reload strictly.
        vec_dir = tmp_path / "vectors"
        vec_index.save(vec_dir)
        reloaded = NumPyVectorIndex.load(
            vec_dir,
            expected_model_name=DEFAULT_EMBEDDING_MODEL,
            expected_model_revision=DEFAULT_EMBEDDING_REVISION,
            expected_dimension=384,
        )
        assert len(reloaded) == len(vec_index)

        q_vec = embedder.embed(["Why will my notebook not hold a charge?"])[0]
        assert q_vec.shape == (384,)
        assert math.isclose(float(np.linalg.norm(q_vec)), 1.0, rel_tol=1e-4)

        dense = DenseRetriever(store, reloaded, embedder)
        assert dense.retrieve("Why will my notebook not hold a charge?", top_k=3)[0].chunk.source == "doc_battery.txt"

        bm25 = BM25Retriever(store)
        hybrid = HybridRRFRetriever([bm25, dense], k=60)
        assert hybrid.retrieve("What causes error E-1047?", top_k=3)[0].chunk.source == "doc_errors.md"
