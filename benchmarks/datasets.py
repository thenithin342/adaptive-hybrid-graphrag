"""Reusable dataset adapters for BEIR, HotpotQA distractor, and technical fixtures.

Strictly separates gold answers, supporting facts, and qrels from indexed
ParsedDocument objects so no label leakage can occur during indexing or routing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graphrag.ingestion import ParsedDocument, compute_text_hash, load_corpus_documents, normalize_text


@dataclass(frozen=True)
class BenchmarkQuery:
    """Evaluation query with labels kept strictly outside the indexed corpus."""

    query_id: str
    query: str
    query_type: str
    dataset: str
    split: str
    gold_doc_ids: tuple[str, ...]
    qrels: dict[str, int]
    answerable: bool
    setting: str
    notes: str = ""


@dataclass(frozen=True)
class DatasetBundle:
    """Shared corpus documents plus disjoint validation/test query splits."""

    name: str
    setting: str
    version: str
    docs: list[ParsedDocument]
    val_queries: list[BenchmarkQuery]
    test_queries: list[BenchmarkQuery]
    manifest: dict[str, Any] = field(default_factory=dict)


def _split_queries(
    queries: list[BenchmarkQuery], *, seed: int, val_fraction: float
) -> tuple[list[BenchmarkQuery], list[BenchmarkQuery]]:
    ordered = sorted(queries, key=lambda q: q.query_id)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    val_count = int(round(len(ordered) * val_fraction))
    if len(ordered) >= 2:
        val_count = max(1, min(len(ordered) - 1, val_count))
    val = [
        BenchmarkQuery(**{**q.__dict__, "split": "validation"})
        for q in sorted(ordered[:val_count], key=lambda x: x.query_id)
    ]
    test = [
        BenchmarkQuery(**{**q.__dict__, "split": "test"})
        for q in sorted(ordered[val_count:], key=lambda x: x.query_id)
    ]
    return val, test


def load_beir_collection(
    dataset_dir: Path,
    *,
    dataset_name: str = "beir_scifact",
    version: str = "beir-scifact",
    sample_size: int | None = None,
    max_corpus_docs: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.3,
    qrels_split: str = "test",
) -> DatasetBundle:
    """Load a BEIR collection preserving original doc IDs and qrels."""
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = dataset_dir / "qrels" / f"{qrels_split}.tsv"
    if not corpus_path.is_file() or not queries_path.is_file() or not qrels_path.is_file():
        raise FileNotFoundError(
            f"Incomplete BEIR directory {dataset_dir}: expected corpus.jsonl, queries.jsonl, qrels/{qrels_split}.tsv"
        )

    # 1. Load qrels (kept strictly separate from corpus docs).
    qrels_by_qid: dict[str, dict[str, int]] = {}
    with open(qrels_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"]).strip()
            did = str(row["corpus-id"]).strip()
            score = int(float(row["score"]))
            if score > 0:
                qrels_by_qid.setdefault(qid, {})[did] = score

    # 2. Load queries having positive qrels and sample deterministically.
    raw_queries: dict[str, str] = {}
    with open(queries_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item["_id"]).strip()
            if qid in qrels_by_qid:
                raw_queries[qid] = str(item["text"]).strip()

    all_qids = sorted(raw_queries.keys())
    rng = random.Random(seed)
    if sample_size is not None and sample_size < len(all_qids):
        selected_qids = sorted(rng.sample(all_qids, sample_size))
    else:
        selected_qids = all_qids

    needed_doc_ids = {
        did for qid in selected_qids for did in qrels_by_qid.get(qid, {}).keys()
    }

    # 3. Load corpus documents (NO qrels/labels attached to ParsedDocument).
    docs: list[ParsedDocument] = []
    distractor_docs: list[ParsedDocument] = []
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            orig_id = str(item["_id"]).strip()
            title = normalize_text(str(item.get("title", "")))
            body = normalize_text(str(item.get("text", "")))
            full_text = f"{title}\n{body}".strip() if title else body
            if not full_text:
                continue
            doc = ParsedDocument(
                doc_id=orig_id,
                source=orig_id,
                title=title or orig_id,
                text=full_text,
                content_hash=compute_text_hash(full_text),
                sections=((title, body),) if (title and body) else (("", full_text),),
                metadata={"file_type": "beir_jsonl", "orig_doc_id": orig_id},
            )
            if orig_id in needed_doc_ids:
                docs.append(doc)
            else:
                distractor_docs.append(doc)

    setting = "full_corpus"
    if max_corpus_docs is not None and len(docs) + len(distractor_docs) > max_corpus_docs:
        remaining = max(0, max_corpus_docs - len(docs))
        distractor_docs.sort(key=lambda d: d.doc_id)
        if remaining > 0:
            chosen_dist = sorted(rng.sample(distractor_docs, min(remaining, len(distractor_docs))), key=lambda d: d.doc_id)
            docs.extend(chosen_dist)
        setting = "gold_conditioned_sampled_corpus"
    else:
        docs.extend(distractor_docs)

    docs.sort(key=lambda d: d.doc_id)
    doc_id_set = {d.doc_id for d in docs}

    bq_list: list[BenchmarkQuery] = []
    for qid in selected_qids:
        qrels = {d: s for d, s in qrels_by_qid[qid].items() if d in doc_id_set}
        if not qrels:
            continue
        bq_list.append(
            BenchmarkQuery(
                query_id=f"{dataset_name}:{qid}",
                query=raw_queries[qid],
                query_type="beir_retrieval",
                dataset=dataset_name,
                split="all",
                gold_doc_ids=tuple(sorted(qrels.keys())),
                qrels=qrels,
                answerable=True,
                setting=setting,
            )
        )

    val_q, test_q = _split_queries(bq_list, seed=seed, val_fraction=val_fraction)
    manifest = {
        "dataset": dataset_name,
        "version": version,
        "setting": setting,
        "qrels_split": qrels_split,
        "seed": seed,
        "sample_size_requested": sample_size,
        "max_corpus_docs": max_corpus_docs,
        "val_fraction": val_fraction,
        "doc_count": len(docs),
        "val_count": len(val_q),
        "test_count": len(test_q),
    }
    return DatasetBundle(
        name=dataset_name,
        setting=setting,
        version=version,
        docs=docs,
        val_queries=val_q,
        test_queries=test_q,
        manifest=manifest,
    )


def _hotpot_doc_id(title: str) -> str:
    digest = hashlib.sha256(title.strip().lower().encode("utf-8")).hexdigest()[:10]
    return f"hp_{digest}"


def load_hotpotqa_distractor(
    json_path: Path,
    *,
    dataset_name: str = "hotpotqa_dev_distractor",
    version: str = "hotpot_dev_distractor_v1",
    sample_size: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.3,
) -> DatasetBundle:
    """Load HotpotQA distractor split as a closed-context multi-hop benchmark.

    Never ingests 'answer' or 'supporting_facts' into ParsedDocument content.
    """
    if not json_path.is_file():
        raise FileNotFoundError(f"HotpotQA JSON not found: {json_path}")

    items = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("HotpotQA JSON must be a list of examples")

    items_sorted = sorted(items, key=lambda x: str(x["_id"]))
    rng = random.Random(seed)
    if sample_size is not None and sample_size < len(items_sorted):
        selected = sorted(rng.sample(items_sorted, sample_size), key=lambda x: str(x["_id"]))
    else:
        selected = items_sorted

    docs_by_id: dict[str, ParsedDocument] = {}
    bq_list: list[BenchmarkQuery] = []

    for item in selected:
        qid = str(item["_id"])
        question = str(item["question"]).strip()
        q_type = str(item.get("type", "multi_hop"))
        # Context paragraphs only — ignore 'answer' and 'supporting_facts' for indexing.
        title_to_doc_id: dict[str, str] = {}
        for ctx_entry in item.get("context", []):
            if not isinstance(ctx_entry, list) or len(ctx_entry) != 2:
                continue
            title = normalize_text(str(ctx_entry[0]))
            sentences = ctx_entry[1]
            if not isinstance(sentences, list):
                continue
            body = normalize_text(" ".join(str(s) for s in sentences))
            full_text = f"{title}\n{body}".strip() if title else body
            if not full_text:
                continue
            doc_id = _hotpot_doc_id(title or full_text)
            title_to_doc_id[title] = doc_id
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = ParsedDocument(
                    doc_id=doc_id,
                    source=title or doc_id,
                    title=title or doc_id,
                    text=full_text,
                    content_hash=compute_text_hash(full_text),
                    sections=((title, body),) if (title and body) else (("", full_text),),
                    metadata={"file_type": "hotpotqa", "orig_title": title},
                )

        gold_ids = sorted(
            {
                title_to_doc_id[normalize_text(str(sf[0]))]
                for sf in item.get("supporting_facts", [])
                if isinstance(sf, list)
                and sf
                and normalize_text(str(sf[0])) in title_to_doc_id
            }
        )
        qrels = {did: 1 for did in gold_ids}
        bq_list.append(
            BenchmarkQuery(
                query_id=f"{dataset_name}:{qid}",
                query=question,
                query_type=f"hotpot_{q_type}",
                dataset=dataset_name,
                split="all",
                gold_doc_ids=tuple(gold_ids),
                qrels=qrels,
                answerable=bool(gold_ids),
                setting="pooled_sampled_distractor_corpus",
            )
        )

    docs = sorted(docs_by_id.values(), key=lambda d: d.doc_id)
    val_q, test_q = _split_queries(bq_list, seed=seed, val_fraction=val_fraction)
    manifest = {
        "dataset": dataset_name,
        "version": version,
        "setting": "pooled_sampled_distractor_corpus",
        "seed": seed,
        "sample_size_requested": sample_size,
        "val_fraction": val_fraction,
        "doc_count": len(docs),
        "val_count": len(val_q),
        "test_count": len(test_q),
    }
    return DatasetBundle(
        name=dataset_name,
        setting="pooled_sampled_distractor_corpus",
        version=version,
        docs=docs,
        val_queries=val_q,
        test_queries=test_q,
        manifest=manifest,
    )


def load_technical_supplemental(
    corpus_dir: Path,
    queries_json: Path,
    *,
    dataset_name: str = "tech_supplemental",
    version: str = "v1",
) -> DatasetBundle:
    """Load the supplemental technical fixture (exact IDs, partial, unanswerable)."""
    docs = load_corpus_documents(corpus_dir)
    source_to_doc_id = {d.source: d.doc_id for d in docs}
    raw = json.loads(queries_json.read_text(encoding="utf-8"))
    queries: list[BenchmarkQuery] = []
    for item in raw:
        gold = tuple(
            sorted(
                source_to_doc_id[src]
                for src in item.get("expected_sources", [])
                if src in source_to_doc_id
            )
        )
        answerable = bool(item.get("answerable", bool(gold)))
        qrels = {did: 1 for did in gold}
        queries.append(
            BenchmarkQuery(
                query_id=f"{dataset_name}:{item['query_id']}",
                query=str(item["query"]),
                query_type=str(item.get("query_type", "technical")),
                dataset=dataset_name,
                split="test",
                gold_doc_ids=gold,
                qrels=qrels,
                answerable=answerable,
                setting="synthetic_supplemental",
                notes=str(item.get("notes", "")),
            )
        )
    manifest = {
        "dataset": dataset_name,
        "version": version,
        "setting": "synthetic_supplemental",
        "doc_count": len(docs),
        "val_count": 0,
        "test_count": len(queries),
    }
    return DatasetBundle(
        name=dataset_name,
        setting="synthetic_supplemental",
        version=version,
        docs=docs,
        val_queries=[],
        test_queries=queries,
        manifest=manifest,
    )
