"""Document parsing, normalization, stable IDs, and strict token-aware chunking."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from graphrag.models import Chunk

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".html", ".htm"})
CHUNK_ID_SCHEME = "v2_content_hash"

# Conservative word/punctuation tokenizer approximating subword inflation
# for offline chunking when no model tokenizer is attached.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*|[^\s\w]")
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized document produced before chunking."""

    doc_id: str
    source: str
    title: str
    text: str
    content_hash: str
    sections: tuple[tuple[str, str], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def compute_doc_id(source: str) -> str:
    """Compute a stable document ID from a normalized relative source string."""
    canonical = source.replace("\\", "/").strip().lower()
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^a-z0-9]+", "_", Path(canonical).stem).strip("_") or "doc"
    return f"{stem}_{digest}"


def compute_text_hash(text: str) -> str:
    """Compute a stable content hash for change detection and deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compute_chunk_id(doc_id: str, chunk_index: int, chunk_hash: str) -> str:
    """Compute a content-aware chunk ID so edits never reuse old provenance IDs."""
    return f"{doc_id}:{chunk_index}:{chunk_hash[:8]}"


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively using punctuation-aware splitting."""
    return len(_TOKEN_RE.findall(text))


def _parse_markdown_sections(text: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    matches = list(_MD_HEADING_RE.finditer(text))
    if not matches:
        return "", (("", text),)

    title = matches[0].group(2).strip()
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    return title, tuple(sections) if sections else (("", text),)


def _parse_html(raw: str) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)

    root = soup.find("main") or soup.find("body") or soup
    heading_tag = root.find(["h1", "h2"])
    section = normalize_text(heading_tag.get_text(" ")) if heading_tag else title
    if not title and section:
        title = section

    # Extract readable text blocks without executing or interpreting content.
    text = normalize_text(root.get_text("\n"))
    return title, text, ((section, text),) if text else ()


def parse_file(path: Path, *, root_dir: Path | None = None) -> ParsedDocument:
    """Parse a TXT, Markdown, or HTML file into a normalized ParsedDocument."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix!r} for {path}")

    raw = path.read_text(encoding="utf-8", errors="replace")
    source = (
        path.resolve().relative_to(root_dir.resolve()).as_posix()
        if root_dir is not None
        else path.name
    )
    doc_id = compute_doc_id(source)

    if suffix == ".md":
        normalized = normalize_text(raw)
        title, sections = _parse_markdown_sections(normalized)
    elif suffix in {".html", ".htm"}:
        title, normalized, sections = _parse_html(raw)
    else:
        normalized = normalize_text(raw)
        first_line = normalized.split("\n", 1)[0].strip() if normalized else ""
        title = first_line[:80] if first_line else path.stem
        sections = (("", normalized),) if normalized else ()

    content_hash = compute_text_hash(normalized)
    return ParsedDocument(
        doc_id=doc_id,
        source=source,
        title=title or path.stem,
        text=normalized,
        content_hash=content_hash,
        sections=sections,
        metadata={"file_type": suffix.lstrip("."), "title": title or path.stem},
    )


def _split_oversized_atom(
    atom: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split a single oversized word/identifier/Unicode string without truncation."""
    if token_counter(atom) <= max_tokens:
        return [atom]

    pieces: list[str] = []
    pos = 0
    length = len(atom)
    while pos < length:
        if token_counter(atom[pos : pos + 1]) > max_tokens:
            raise ValueError(
                f"Single character at offset {pos} exceeds max_tokens={max_tokens}"
            )
        low = pos + 1
        high = length
        best = pos + 1
        while low <= high:
            mid = (low + high) // 2
            if token_counter(atom[pos:mid]) <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(atom[pos:best])
        pos = best
    return pieces


def _split_text_with_overlap(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    if not text.strip():
        return []
    if token_counter(text) <= max_tokens:
        return [text]

    # Pre-split any individual word/identifier/Unicode sequence exceeding max_tokens
    # so no downstream chunk can ever exceed the model token budget.
    atoms: list[str] = []
    for word in text.split():
        atoms.extend(_split_oversized_atom(word, max_tokens, token_counter))

    chunks: list[str] = []
    start = 0
    while start < len(atoms):
        end = start
        while end < len(atoms):
            candidate = " ".join(atoms[start : end + 1])
            if token_counter(candidate) > max_tokens:
                break
            end += 1
        if end == start:
            raise ValueError(
                f"Atom exceeds max_tokens={max_tokens}: {atoms[start][:40]!r}"
            )
        chunk_text = " ".join(atoms[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(atoms):
            break
        if overlap_tokens <= 0:
            start = end
        else:
            next_start = end
            while next_start > start:
                overlap_text = " ".join(atoms[next_start - 1 : end])
                if token_counter(overlap_text) > overlap_tokens:
                    break
                next_start -= 1
            # Verify overlap + next atom still allows forward progress.
            start = next_start if next_start > start else end
    return chunks


def chunk_document(
    doc: ParsedDocument,
    *,
    max_tokens: int = 180,
    overlap_tokens: int = 32,
    token_counter: Callable[[str], int] = estimate_tokens,
    deduplicate: bool = True,
) -> list[Chunk]:
    """Split a ParsedDocument into content-aware, strictly token-bounded chunks.

    Every emitted chunk satisfies token_counter(chunk.text) <= max_tokens,
    including oversized words, long identifiers, and dense Unicode text.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")

    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    chunk_index = 0

    for section, section_text in doc.sections:
        body = normalize_text(section_text)
        if not body:
            continue
        pieces = _split_text_with_overlap(body, max_tokens, overlap_tokens, token_counter)
        for piece in pieces:
            chunk_hash = compute_text_hash(piece)
            if deduplicate and chunk_hash in seen_hashes:
                continue
            seen_hashes.add(chunk_hash)
            token_count = token_counter(piece)
            if token_count > max_tokens:
                raise ValueError(
                    f"Chunk exceeded strict token budget ({token_count} > {max_tokens})"
                )
            chunk_id = compute_chunk_id(doc.doc_id, chunk_index, chunk_hash)
            meta = {
                **doc.metadata,
                "content_hash": doc.content_hash,
                "chunk_hash": chunk_hash,
                "chunk_id_scheme": CHUNK_ID_SCHEME,
                "token_count": token_count,
                "token_estimate": token_count,
                "chunk_index": chunk_index,
            }
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=piece,
                    source=doc.source,
                    section=section,
                    metadata=meta,
                )
            )
            chunk_index += 1
    return chunks


def load_corpus_documents(corpus_dir: Path) -> list[ParsedDocument]:
    """Load and parse all supported files in a directory in deterministic order."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    paths = sorted(
        p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [parse_file(p, root_dir=corpus_dir) for p in paths]
