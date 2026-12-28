"""Persistent SQLite FTS5/BM25 chunk store and secure NumPy dense vector index."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from graphrag.ingestion import (
    CHUNK_ID_SCHEME,
    ParsedDocument,
    chunk_document,
    estimate_tokens,
)
from graphrag.models import Candidate, Chunk

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
VECTOR_INDEX_SCHEMA_VERSION = 3

# Matches identifier-like tokens such as E-1047, E-1047-B, v2.4, HTTP_500, or alphanum codes.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)+$|^[A-Za-z]*\d+[A-Za-z0-9]*$")
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "my", "not", "of", "on",
        "or", "the", "this", "to", "what", "when", "where", "which", "who",
        "why", "will", "with",
    }
)


def _quote_fts5_term(term: str) -> str:
    escaped = term.replace('"', '""')
    return f'"{escaped}"'


def build_fts5_query(query: str) -> tuple[str, tuple[str, ...]]:
    """Build a safe SQLite FTS5 MATCH expression and extract exact identifiers.

    Phrase-quotes every token so operators like '-', 'NOT', 'NEAR', or ':'
    cannot break query parsing or inject FTS5 syntax. Joins terms with OR so
    natural-language questions do not fail on unmatched question words.
    """
    raw_tokens = _QUERY_TOKEN_RE.findall(query)
    if not raw_tokens:
        return "", ()

    selected: list[str] = []
    identifiers: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        low = token.lower()
        is_id = bool(_IDENTIFIER_RE.match(token))
        if not is_id and low in _STOPWORDS:
            continue
        if low in seen:
            continue
        seen.add(low)
        selected.append(token)
        if is_id:
            identifiers.append(token)

    if not selected:
        for token in raw_tokens:
            low = token.lower()
            if low not in seen:
                seen.add(low)
                selected.append(token)

    expr = " OR ".join(_quote_fts5_term(t) for t in selected)
    return expr, tuple(identifiers)


def _exact_identifier_match(identifier: str, text: str) -> bool:
    """Verify exact identifier presence without matching extended codes or paths.

    Allows trailing sentence punctuation (e.g. 'v2.4.', 'api/v1.', '(E-1047)')
    while rejecting 'E-1047-B', 'E-1047_B', 'X-E-1047', 'v2.4.1', and 'api/v1/x'.
    """
    pattern = (
        rf"(?<![A-Za-z0-9\-_])(?<![A-Za-z0-9][./])"
        rf"{re.escape(identifier)}"
        rf"(?![A-Za-z0-9\-_])(?![./][A-Za-z0-9])"
    )
    return bool(re.search(pattern, text, re.IGNORECASE))


def _validate_embeddings(arr: np.ndarray, *, expected_rows: int, dimension: int) -> np.ndarray:
    if arr.ndim != 2 or arr.shape != (expected_rows, dimension):
        raise ValueError(
            f"Expected embeddings shape ({expected_rows}, {dimension}), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embeddings contain non-finite values (NaN or Inf)")
    return arr


def _embeddings_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def _manifest_sha256(body: dict[str, Any]) -> str:
    """Compute integrity checksum binding ordered IDs, metadata, and embedding digest.

    Guards against accidental corruption or mismatched metadata/vector files;
    this is not cryptographic authentication against malicious tampering.
    """
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    tmp_path = target.with_name(f"{target.name}.tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def _atomic_write_npz(target: Path, **arrays: np.ndarray) -> None:
    tmp_path = target.with_name(f"{target.name}.tmp")
    with open(tmp_path, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


class SQLiteChunkStore:
    """Persistent shared chunk store with SQLite FTS5/BM25 lexical search."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                doc_version INTEGER NOT NULL DEFAULT 1,
                metadata_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                section TEXT NOT NULL,
                chunk_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(chunk_hash);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id UNINDEXED,
                text,
                section,
                tokenize='unicode61'
            );
            """
        )
        # Lightweight migration for pre-hardening DBs lacking doc_version.
        cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "doc_version" not in cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN doc_version INTEGER NOT NULL DEFAULT 1"
            )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteChunkStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO index_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def get_all_meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM index_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def document_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        return int(row[0]) if row else 0

    def chunk_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def get_document_hash(self, doc_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return str(row[0]) if row else None

    def get_document_version(self, doc_id: str) -> int:
        row = self._conn.execute(
            "SELECT doc_version FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return int(row[0]) if row else 0

    def get_doc_chunk_ids(self, doc_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id = ? ORDER BY chunk_id ASC", (doc_id,)
        ).fetchall()
        return [str(r[0]) for r in rows]

    def all_doc_ids(self) -> list[str]:
        rows = self._conn.execute("SELECT doc_id FROM documents ORDER BY doc_id ASC").fetchall()
        return [str(r[0]) for r in rows]

    def upsert_document(
        self,
        doc_id: str,
        source: str,
        content_hash: str,
        chunks: Sequence[Chunk],
        doc_metadata: dict[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> tuple[bool, list[str]]:
        """Insert or update a document and its chunks atomically.

        Returns (changed, removed_chunk_ids) so callers (e.g. M2 graph store)
        can invalidate stale provenance deterministically.
        """
        existing_hash = self.get_document_hash(doc_id)
        if not force and existing_hash == content_hash:
            return False, []

        # Reject duplicate chunk_ids up front before mutating SQLite.
        incoming_ids = [c.chunk_id for c in chunks]
        if len(incoming_ids) != len(set(incoming_ids)):
            raise ValueError(f"Duplicate chunk_id detected while upserting doc {doc_id!r}")

        old_chunk_ids = self.get_doc_chunk_ids(doc_id)
        new_id_set = set(incoming_ids)
        removed_chunk_ids = [cid for cid in old_chunk_ids if cid not in new_id_set]
        next_version = self.get_document_version(doc_id) + 1 if existing_hash is not None else 1

        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                """
                INSERT INTO documents (doc_id, source, content_hash, doc_version, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source=excluded.source,
                    content_hash=excluded.content_hash,
                    doc_version=excluded.doc_version,
                    metadata_json=excluded.metadata_json
                """,
                (doc_id, source, content_hash, next_version, json.dumps(doc_metadata or {})),
            )
            for chunk in chunks:
                chunk_hash = str(chunk.metadata.get("chunk_hash", ""))
                meta = {**chunk.metadata, "doc_version": next_version}
                self._conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, text, source, section, chunk_hash, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.text,
                        chunk.source,
                        chunk.section,
                        chunk_hash,
                        json.dumps(meta),
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, doc_id, text, section)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk.chunk_id, chunk.doc_id, chunk.text, chunk.section),
                )
        return True, removed_chunk_ids

    def delete_document(self, doc_id: str) -> list[str]:
        """Delete a document and return removed chunk IDs for provenance cleanup."""
        removed_ids = self.get_doc_chunk_ids(doc_id)
        with self._conn:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        return removed_ids

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self._conn.execute(
            "SELECT chunk_id, doc_id, text, source, section, metadata_json FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        return self._row_to_chunk(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._conn.execute(
            f"SELECT chunk_id, doc_id, text, source, section, metadata_json "
            f"FROM chunks WHERE chunk_id IN ({placeholders})",
            tuple(chunk_ids),
        ).fetchall()
        return {str(r["chunk_id"]): self._row_to_chunk(r) for r in rows}

    def all_chunks(self) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, text, source, section, metadata_json "
            "FROM chunks ORDER BY chunk_id ASC"
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def _query_fts_rows(self, fts_expr: str, limit: int | None) -> list[sqlite3.Row]:
        if limit is None:
            return self._conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.text, c.source, c.section, c.metadata_json,
                       bm25(chunks_fts) AS raw_bm25
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY raw_bm25 ASC, c.chunk_id ASC
                """,
                (fts_expr,),
            ).fetchall()
        return self._conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.text, c.source, c.section, c.metadata_json,
                   bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY raw_bm25 ASC, c.chunk_id ASC
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()

    def search_bm25(self, query: str, top_k: int = 5) -> list[Candidate]:
        """Run safe BM25 lexical search with guaranteed identifier recall."""
        if top_k <= 0 or not query or not query.strip():
            return []
        fts_query, identifiers = build_fts5_query(query)
        if not fts_query:
            return []

        fetch_limit = max(top_k * 4, 20)
        rows_by_id: dict[str, sqlite3.Row] = {}
        for row in self._query_fts_rows(fts_query, fetch_limit):
            rows_by_id[str(row["chunk_id"])] = row

        # Run a dedicated unbounded identifier lookup so high distractor counts
        # on general query terms can never evict an exact identifier match.
        if identifiers:
            id_expr = " OR ".join(_quote_fts5_term(i) for i in identifiers)
            for row in self._query_fts_rows(id_expr, None):
                cid = str(row["chunk_id"])
                rows_by_id.setdefault(cid, row)

        scored: list[tuple[float, str, Chunk, tuple[str, ...]]] = []
        for row in rows_by_id.values():
            chunk = self._row_to_chunk(row)
            score = -float(row["raw_bm25"])
            reasons = ["fts5_bm25"]
            combined_text = f"{chunk.section}\n{chunk.text}"
            for ident in identifiers:
                if _exact_identifier_match(ident, combined_text):
                    score += 10.0
                    reasons.append(f"exact_id:{ident}")
            scored.append((score, chunk.chunk_id, chunk, tuple(reasons)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            Candidate(
                chunk=chunk,
                score=score,
                rank=rank,
                retriever="bm25",
                reasons=reasons,
            )
            for rank, (score, _, chunk, reasons) in enumerate(scored[:top_k], start=1)
        ]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=str(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            text=str(row["text"]),
            source=str(row["source"]),
            section=str(row["section"]),
            metadata=json.loads(str(row["metadata_json"])),
        )


class Embedder(Protocol):
    """Protocol implemented by deterministic mock embedders and CPU models."""

    model_name: str
    model_revision: str
    dimension: int
    max_seq_length: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized finite float32 embeddings of shape (len(texts), dimension)."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D finite float32 array without dividing by zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot normalize non-finite vectors (NaN or Inf)")
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return arr / safe_norms


class SentenceTransformerEmbedder:
    """Lazy-loaded CPU-only dense embedder using transformers mean pooling.

    Uses AutoTokenizer + AutoModel directly on CPU (attention-masked mean pooling
    plus L2 normalization, matching all-MiniLM-L6-v2's pooling pipeline) to avoid
    import hangs seen with sentence-transformers 6.3.0 on Windows Python 3.12.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        model_revision: str = DEFAULT_EMBEDDING_REVISION,
        dimension: int = 384,
        max_seq_length: int = 256,
        allow_truncation: bool = False,
    ) -> None:
        self.model_name = model_name
        self.model_revision = model_revision
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.allow_truncation = allow_truncation
        self._tokenizer: Any = None
        self._model: Any = None
        self.truncated_count: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _load(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            revision = self.model_revision or None
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=revision)
            model = AutoModel.from_pretrained(self.model_name, revision=revision)
            model.to(torch.device("cpu"))
            model.eval()
            model_max = getattr(tokenizer, "model_max_length", None)
            if isinstance(model_max, int) and 0 < model_max < 100_000:
                self.max_seq_length = min(self.max_seq_length, model_max)
            hidden_size = getattr(model.config, "hidden_size", None)
            if isinstance(hidden_size, int) and hidden_size > 0:
                self.dimension = hidden_size
            self._tokenizer = tokenizer
            self._model = model
        return self._tokenizer, self._model

    def count_tokens(self, text: str) -> int:
        tokenizer, _ = self._load()
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        import torch

        tokenizer, model = self._load()
        for idx, text in enumerate(texts):
            token_len = len(
                tokenizer.encode(text, add_special_tokens=True, truncation=False)
            )
            if token_len > self.max_seq_length:
                if not self.allow_truncation:
                    raise ValueError(
                        f"Input at index {idx} has {token_len} tokens, exceeding "
                        f"max_seq_length={self.max_seq_length} (refusing silent truncation)"
                    )
                self.truncated_count += 1

        encoded = tokenizer(
            list(texts),
            padding=True,
            truncation=self.allow_truncation,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
        return l2_normalize(pooled.cpu().numpy().astype(np.float32))


class NumPyVectorIndex:
    """Exact cosine-similarity vector index with pickle-free atomic persistence."""

    def __init__(
        self,
        dimension: int,
        *,
        model_name: str = "unknown",
        model_revision: str = "",
        max_seq_length: int = 256,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.model_name = model_name
        self.model_revision = model_revision
        self.max_seq_length = max_seq_length
        self._chunk_ids: list[str] = []
        self._doc_ids: list[str] = []
        self._embeddings: np.ndarray = np.zeros((0, dimension), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunk_ids)

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(self._chunk_ids)

    def has_chunks(self, chunk_ids: Sequence[str]) -> bool:
        present = self.chunk_ids
        return all(cid in present for cid in chunk_ids)

    def matches_embedder(self, embedder: Embedder) -> bool:
        return (
            self.dimension == embedder.dimension
            and self.model_name == embedder.model_name
            and self.model_revision == getattr(embedder, "model_revision", "")
        )

    def clear(
        self,
        *,
        dimension: int | None = None,
        model_name: str | None = None,
        model_revision: str | None = None,
        max_seq_length: int | None = None,
    ) -> None:
        if dimension is not None:
            if dimension <= 0:
                raise ValueError("dimension must be positive")
            self.dimension = dimension
        if model_name is not None:
            self.model_name = model_name
        if model_revision is not None:
            self.model_revision = model_revision
        if max_seq_length is not None:
            self.max_seq_length = max_seq_length
        self._chunk_ids = []
        self._doc_ids = []
        self._embeddings = np.zeros((0, self.dimension), dtype=np.float32)

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        """Add or replace chunk embeddings atomically, rejecting duplicates and NaN/Inf."""
        if not chunks:
            return
        incoming_ids = [c.chunk_id for c in chunks]
        if len(incoming_ids) != len(set(incoming_ids)):
            raise ValueError("Duplicate chunk_id detected in vector upsert")
        arr = _validate_embeddings(
            np.asarray(embeddings, dtype=np.float32),
            expected_rows=len(chunks),
            dimension=self.dimension,
        )
        normed = l2_normalize(arr)

        incoming_set = set(incoming_ids)
        keep_idx = [i for i, cid in enumerate(self._chunk_ids) if cid not in incoming_set]
        new_chunk_ids = [self._chunk_ids[i] for i in keep_idx] + incoming_ids
        new_doc_ids = [self._doc_ids[i] for i in keep_idx] + [c.doc_id for c in chunks]
        kept_emb = (
            self._embeddings[keep_idx]
            if keep_idx
            else np.zeros((0, self.dimension), dtype=np.float32)
        )
        new_emb = np.vstack([kept_emb, normed]) if len(kept_emb) else normed

        self._chunk_ids = new_chunk_ids
        self._doc_ids = new_doc_ids
        self._embeddings = new_emb

    def replace_doc(
        self, doc_id: str, chunks: Sequence[Chunk], embeddings: np.ndarray
    ) -> None:
        """Atomically replace all vectors for a document after validating new embeddings."""
        incoming_ids = [c.chunk_id for c in chunks]
        if len(incoming_ids) != len(set(incoming_ids)):
            raise ValueError(f"Duplicate chunk_id detected in replace_doc for {doc_id!r}")
        if chunks:
            arr = _validate_embeddings(
                np.asarray(embeddings, dtype=np.float32),
                expected_rows=len(chunks),
                dimension=self.dimension,
            )
            normed = l2_normalize(arr)
        else:
            normed = np.zeros((0, self.dimension), dtype=np.float32)

        incoming_set = set(incoming_ids)
        keep_idx = [
            i
            for i, (did, cid) in enumerate(zip(self._doc_ids, self._chunk_ids))
            if did != doc_id and cid not in incoming_set
        ]
        kept_emb = (
            self._embeddings[keep_idx]
            if keep_idx
            else np.zeros((0, self.dimension), dtype=np.float32)
        )
        new_emb = np.vstack([kept_emb, normed]) if len(kept_emb) and len(normed) else (
            normed if len(normed) else kept_emb
        )
        self._chunk_ids = [self._chunk_ids[i] for i in keep_idx] + incoming_ids
        self._doc_ids = [self._doc_ids[i] for i in keep_idx] + [c.doc_id for c in chunks]
        self._embeddings = new_emb

    def delete_chunks(self, chunk_ids: set[str] | Sequence[str]) -> int:
        targets = set(chunk_ids)
        if not targets or not self._chunk_ids:
            return 0
        keep_idx = [i for i, cid in enumerate(self._chunk_ids) if cid not in targets]
        removed = len(self._chunk_ids) - len(keep_idx)
        if removed:
            self._chunk_ids = [self._chunk_ids[i] for i in keep_idx]
            self._doc_ids = [self._doc_ids[i] for i in keep_idx]
            self._embeddings = (
                self._embeddings[keep_idx]
                if keep_idx
                else np.zeros((0, self.dimension), dtype=np.float32)
            )
        return removed

    def delete_by_doc(self, doc_id: str) -> int:
        if not self._doc_ids:
            return 0
        keep_idx = [i for i, did in enumerate(self._doc_ids) if did != doc_id]
        removed = len(self._doc_ids) - len(keep_idx)
        if removed:
            self._chunk_ids = [self._chunk_ids[i] for i in keep_idx]
            self._doc_ids = [self._doc_ids[i] for i in keep_idx]
            self._embeddings = (
                self._embeddings[keep_idx]
                if keep_idx
                else np.zeros((0, self.dimension), dtype=np.float32)
            )
        return removed

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return up to top_k (chunk_id, cosine_similarity) pairs sorted deterministically."""
        if top_k <= 0 or len(self._chunk_ids) == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.shape != (self.dimension,):
            raise ValueError(f"Expected query vector of shape ({self.dimension},), got {q.shape}")
        q_norm = l2_normalize(q)
        scores = self._embeddings @ q_norm
        pairs = [
            (float(scores[i]), self._chunk_ids[i]) for i in range(len(self._chunk_ids))
        ]
        pairs.sort(key=lambda item: (-item[0], item[1]))
        return [(cid, score) for score, cid in pairs[:top_k]]

    def save(self, directory: str | Path) -> None:
        """Persist vectors atomically without pickle or object arrays."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        emb = _validate_embeddings(
            np.ascontiguousarray(self._embeddings, dtype=np.float32),
            expected_rows=len(self._chunk_ids),
            dimension=self.dimension,
        )
        body = {
            "schema_version": VECTOR_INDEX_SCHEMA_VERSION,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "count": len(self._chunk_ids),
            "chunk_ids": self._chunk_ids,
            "doc_ids": self._doc_ids,
            "embeddings_sha256": _embeddings_sha256(emb),
        }
        meta = {**body, "manifest_sha256": _manifest_sha256(body)}
        # Write numeric embeddings first, then swap metadata atomically.
        _atomic_write_npz(out_dir / "vectors.npz", embeddings=emb)
        _atomic_write_bytes(
            out_dir / "vectors_meta.json",
            json.dumps(meta, indent=2).encode("utf-8"),
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        expected_model_name: str | None = None,
        expected_model_revision: str | None = None,
        expected_dimension: int | None = None,
    ) -> NumPyVectorIndex:
        """Load and strictly validate a persisted vector index with allow_pickle=False."""
        in_dir = Path(directory)
        meta_path = in_dir / "vectors_meta.json"
        npz_path = in_dir / "vectors.npz"
        if not meta_path.is_file() or not npz_path.is_file():
            raise FileNotFoundError(f"Incomplete vector index in {in_dir}")

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed vectors_meta.json: {exc}") from exc

        if not isinstance(meta, dict):
            raise ValueError("vectors_meta.json must contain a JSON object")
        schema_ver = meta.get("schema_version")
        if schema_ver == 2:
            raise ValueError(
                "Vector index schema_version=2 lacks ordered identity integrity binding; "
                "rebuild the index to upgrade to schema_version=3."
            )
        if schema_ver != VECTOR_INDEX_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported vector index schema_version: {schema_ver!r}"
            )

        required_keys = (
            "model_name",
            "model_revision",
            "dimension",
            "max_seq_length",
            "count",
            "chunk_ids",
            "doc_ids",
            "embeddings_sha256",
            "manifest_sha256",
        )
        missing = [k for k in required_keys if k not in meta]
        if missing:
            raise ValueError(f"Missing keys in vectors_meta.json: {missing}")

        dimension = meta["dimension"]
        count = meta["count"]
        chunk_ids = meta["chunk_ids"]
        doc_ids = meta["doc_ids"]
        model_name = meta["model_name"]
        model_revision = meta["model_revision"]
        max_seq_length = meta["max_seq_length"]

        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"Invalid dimension: {dimension!r}")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"Invalid count: {count!r}")
        if not isinstance(chunk_ids, list) or not isinstance(doc_ids, list):
            raise ValueError("chunk_ids and doc_ids must be JSON arrays")
        if len(chunk_ids) != count or len(doc_ids) != count:
            raise ValueError(
                f"Metadata count mismatch: count={count}, chunk_ids={len(chunk_ids)}, doc_ids={len(doc_ids)}"
            )
        if not all(isinstance(x, str) and x for x in chunk_ids):
            raise ValueError("chunk_ids must contain non-empty strings")
        if not all(isinstance(x, str) and x for x in doc_ids):
            raise ValueError("doc_ids must contain non-empty strings")
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Persisted vector index contains duplicate chunk_ids")

        if expected_model_name is not None and model_name != expected_model_name:
            raise ValueError(
                f"Model mismatch: index has {model_name!r}, expected {expected_model_name!r}"
            )
        if expected_model_revision is not None and model_revision != expected_model_revision:
            raise ValueError(
                f"Model revision mismatch: index has {model_revision!r}, expected {expected_model_revision!r}"
            )
        if expected_dimension is not None and dimension != expected_dimension:
            raise ValueError(
                f"Dimension mismatch: index has {dimension}, expected {expected_dimension}"
            )

        with np.load(npz_path, allow_pickle=False) as data:
            if "embeddings" not in data.files:
                raise ValueError("Missing 'embeddings' array in vectors.npz")
            raw_emb = data["embeddings"]
            if raw_emb.dtype != np.float32:
                raise ValueError(f"Expected float32 embeddings, got {raw_emb.dtype}")
            emb = _validate_embeddings(raw_emb, expected_rows=count, dimension=dimension)

        if _embeddings_sha256(emb) != meta["embeddings_sha256"]:
            raise ValueError("Vector index checksum mismatch (corrupted embeddings)")

        body = {k: v for k, v in meta.items() if k != "manifest_sha256"}
        if _manifest_sha256(body) != meta["manifest_sha256"]:
            raise ValueError(
                "Vector index manifest integrity mismatch (ordered IDs or metadata altered)"
            )

        index = cls(
            dimension=dimension,
            model_name=str(model_name),
            model_revision=str(model_revision),
            max_seq_length=int(max_seq_length),
        )
        index._chunk_ids = list(chunk_ids)
        index._doc_ids = list(doc_ids)
        index._embeddings = emb.copy()
        return index


def _chunking_signature(
    *, max_tokens: int, overlap_tokens: int, uses_model_tokenizer: bool
) -> str:
    return json.dumps(
        {
            "max_tokens": max_tokens,
            "overlap_tokens": overlap_tokens,
            "uses_model_tokenizer": uses_model_tokenizer,
            "chunk_id_scheme": CHUNK_ID_SCHEME,
        },
        sort_keys=True,
    )


def _index_config_matches(
    store: SQLiteChunkStore,
    vector_index: NumPyVectorIndex,
    embedder: Embedder,
    chunk_sig: str,
) -> bool:
    meta = store.get_all_meta()
    if not meta:
        return store.document_count() == 0 and len(vector_index) == 0
    return (
        meta.get("model_name") == embedder.model_name
        and meta.get("model_revision") == getattr(embedder, "model_revision", "")
        and meta.get("embedding_dimension") == str(embedder.dimension)
        and meta.get("max_seq_length") == str(embedder.max_seq_length)
        and meta.get("chunking_config") == chunk_sig
        and vector_index.matches_embedder(embedder)
    )


def _write_index_meta(
    store: SQLiteChunkStore, embedder: Embedder, chunk_sig: str
) -> None:
    store.set_meta("model_name", embedder.model_name)
    store.set_meta("model_revision", getattr(embedder, "model_revision", ""))
    store.set_meta("embedding_dimension", str(embedder.dimension))
    store.set_meta("max_seq_length", str(embedder.max_seq_length))
    store.set_meta("chunking_config", chunk_sig)


def reconcile_vector_index(
    store: SQLiteChunkStore,
    vector_index: NumPyVectorIndex,
    embedder: Embedder,
) -> dict[str, int]:
    """Repair missing, stale, or model-mismatched vectors safely.

    Always rebuilds when vector_index metadata mismatches embedder (even if all
    chunk IDs are already present). Computes and validates new embeddings before
    mutating vector_index so failures preserve the previous usable index.
    """
    chunks = store.all_chunks()
    model_mismatch = not vector_index.matches_embedder(embedder)

    if model_mismatch:
        if chunks:
            embeddings = embedder.embed([c.text for c in chunks])
            embeddings = _validate_embeddings(
                np.asarray(embeddings, dtype=np.float32),
                expected_rows=len(chunks),
                dimension=embedder.dimension,
            )
        else:
            embeddings = np.zeros((0, embedder.dimension), dtype=np.float32)
        previous_count = len(vector_index)
        vector_index.clear(
            dimension=embedder.dimension,
            model_name=embedder.model_name,
            model_revision=getattr(embedder, "model_revision", ""),
            max_seq_length=embedder.max_seq_length,
        )
        if chunks:
            vector_index.upsert(chunks, embeddings)
        store.set_meta("model_name", embedder.model_name)
        store.set_meta("model_revision", getattr(embedder, "model_revision", ""))
        store.set_meta("embedding_dimension", str(embedder.dimension))
        store.set_meta("max_seq_length", str(embedder.max_seq_length))
        return {"removed_stale": previous_count, "rebuilt_missing": len(chunks), "rebuilt_model": 1}

    store_ids = {c.chunk_id for c in chunks}
    stale_ids = vector_index.chunk_ids - store_ids
    missing_chunks = [c for c in chunks if c.chunk_id not in vector_index.chunk_ids]

    rebuilt = 0
    if missing_chunks:
        embeddings = embedder.embed([c.text for c in missing_chunks])
        embeddings = _validate_embeddings(
            np.asarray(embeddings, dtype=np.float32),
            expected_rows=len(missing_chunks),
            dimension=embedder.dimension,
        )
        vector_index.upsert(missing_chunks, embeddings)
        rebuilt = len(missing_chunks)

    removed = vector_index.delete_chunks(stale_ids) if stale_ids else 0
    return {"removed_stale": removed, "rebuilt_missing": rebuilt, "rebuilt_model": 0}


def index_documents(
    docs: Sequence[ParsedDocument],
    store: SQLiteChunkStore,
    vector_index: NumPyVectorIndex,
    embedder: Embedder,
    *,
    max_tokens: int = 180,
    overlap_tokens: int = 32,
    prune_missing: bool = False,
) -> dict[str, int]:
    """Incrementally and failure-safely index documents into SQLite and NumPy.

    Stages and validates ALL chunks and embeddings before mutating either store
    so failed updates or rebuilds leave the previous usable index intact.
    When embedding model or chunking configuration changes, rejects partial
    updates unless prune_missing=True or all indexed documents are supplied.
    """
    tok_fn = getattr(embedder, "count_tokens", None)
    uses_model_tokenizer = callable(tok_fn)
    token_counter: Callable[[str], int] = tok_fn if uses_model_tokenizer else estimate_tokens
    effective_max_tokens = min(max_tokens, embedder.max_seq_length)
    effective_overlap = min(overlap_tokens, max(0, effective_max_tokens - 1))
    chunk_sig = _chunking_signature(
        max_tokens=effective_max_tokens,
        overlap_tokens=effective_overlap,
        uses_model_tokenizer=uses_model_tokenizer,
    )

    config_changed = not _index_config_matches(store, vector_index, embedder, chunk_sig)
    active_doc_ids = {d.doc_id for d in docs}
    existing_doc_ids = set(store.all_doc_ids())
    omitted_doc_ids = existing_doc_ids - active_doc_ids

    if config_changed and omitted_doc_ids and not prune_missing:
        raise ValueError(
            "Embedding model or chunking configuration changed, but request omits "
            f"{len(omitted_doc_ids)} indexed document(s). Pass the complete corpus "
            "or set prune_missing=True before rebuilding."
        )

    # Stage all work in memory BEFORE mutating SQLite or vector_index.
    staged_updates: list[tuple[ParsedDocument, list[Chunk], np.ndarray]] = []
    staged_repairs: list[tuple[str, list[Chunk], np.ndarray]] = []
    skipped = 0

    for doc in docs:
        existing_hash = store.get_document_hash(doc.doc_id)
        existing_chunk_ids = store.get_doc_chunk_ids(doc.doc_id)
        vectors_present = (
            existing_hash == doc.content_hash
            and not config_changed
            and vector_index.has_chunks(existing_chunk_ids)
        )
        if existing_hash == doc.content_hash and vectors_present:
            skipped += 1
            continue

        if existing_hash == doc.content_hash and not config_changed and existing_chunk_ids:
            existing_chunks = list(store.get_chunks_by_ids(existing_chunk_ids).values())
            existing_chunks.sort(key=lambda c: c.chunk_id)
            embeddings = embedder.embed([c.text for c in existing_chunks])
            embeddings = _validate_embeddings(
                np.asarray(embeddings, dtype=np.float32),
                expected_rows=len(existing_chunks),
                dimension=embedder.dimension,
            )
            staged_repairs.append((doc.doc_id, existing_chunks, embeddings))
            continue

        chunks = chunk_document(
            doc,
            max_tokens=effective_max_tokens,
            overlap_tokens=effective_overlap,
            token_counter=token_counter,
        )
        if chunks:
            embeddings = embedder.embed([c.text for c in chunks])
            embeddings = _validate_embeddings(
                np.asarray(embeddings, dtype=np.float32),
                expected_rows=len(chunks),
                dimension=embedder.dimension,
            )
        else:
            embeddings = np.zeros((0, embedder.dimension), dtype=np.float32)
        staged_updates.append((doc, chunks, embeddings))

    # Commit phase: all embeddings succeeded and passed validation.
    if config_changed:
        vector_index.clear(
            dimension=embedder.dimension,
            model_name=embedder.model_name,
            model_revision=getattr(embedder, "model_revision", ""),
            max_seq_length=embedder.max_seq_length,
        )

    updated = 0
    chunks_indexed = 0
    for doc, chunks, embeddings in staged_updates:
        store.upsert_document(
            doc.doc_id,
            doc.source,
            doc.content_hash,
            chunks,
            doc.metadata,
            force=config_changed,
        )
        vector_index.replace_doc(doc.doc_id, chunks, embeddings)
        updated += 1
        chunks_indexed += len(chunks)

    repaired = 0
    for doc_id, existing_chunks, embeddings in staged_repairs:
        vector_index.replace_doc(doc_id, existing_chunks, embeddings)
        repaired += len(existing_chunks)

    pruned = 0
    if prune_missing:
        for stale_doc_id in store.all_doc_ids():
            if stale_doc_id not in active_doc_ids:
                store.delete_document(stale_doc_id)
                vector_index.delete_by_doc(stale_doc_id)
                pruned += 1

    store_ids = {c.chunk_id for c in store.all_chunks()}
    orphan_ids = vector_index.chunk_ids - store_ids
    if orphan_ids:
        vector_index.delete_chunks(orphan_ids)

    _write_index_meta(store, embedder, chunk_sig)
    return {
        "updated": updated,
        "skipped": skipped,
        "chunks_indexed": chunks_indexed,
        "repaired": repaired,
        "rebuilt": int(config_changed),
        "pruned": pruned,
    }
