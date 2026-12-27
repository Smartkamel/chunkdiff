"""Chunking strategies with exact character offset tracking and structural quality checks."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Any

STRATEGIES = ("fixed", "sentence", "recursive", "markdown")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass(frozen=True)
class Document:
    """Source document to be chunked and indexed."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Single chunk with exact character offsets [start, end) in its parent document."""

    chunk_id: str
    doc_id: str
    index: int
    start: int
    end: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkSpec:
    """Configuration for a chunking strategy."""

    strategy: str = "recursive"
    chunk_size: int = 400
    overlap: int = 60

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown chunking strategy '{self.strategy}'. Choose from: {', '.join(STRATEGIES)}"
            )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.overlap < 0:
            raise ValueError(f"overlap must be non-negative, got {self.overlap}")
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be strictly smaller than "
                f"chunk_size ({self.chunk_size})"
            )

    @property
    def label(self) -> str:
        return f"{self.strategy}:{self.chunk_size}:{self.overlap}"


@dataclass(frozen=True)
class ChunkQualityStats:
    """Structural diagnostics for a set of chunks."""

    chunk_count: int
    doc_count: int
    min_chars: int
    median_chars: float
    p95_chars: float
    max_chars: int
    mean_est_tokens: float
    mid_sentence_splits: int
    broken_code_blocks: int
    tiny_chunks: int
    overlap_redundancy_ratio: float
    total_code_blocks: int = 0
    broken_source_code_blocks: int = 0


def parse_strategy_spec(spec_str: str) -> ChunkSpec:
    """Parse a compact CLI spec like 'markdown:420:60' or 'recursive:300'."""
    parts = [p.strip() for p in spec_str.split(":")]
    if not parts or not parts[0]:
        raise ValueError(f"Invalid strategy spec '{spec_str}'")
    strategy = parts[0].lower()
    chunk_size = int(parts[1]) if len(parts) >= 2 and parts[1] else 400
    overlap = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
    if len(parts) > 3:
        raise ValueError(
            f"Invalid strategy spec '{spec_str}'. Expected 'strategy[:size[:overlap]]'."
        )
    return ChunkSpec(strategy=strategy, chunk_size=chunk_size, overlap=overlap)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading/trailing whitespace while keeping exact character offsets."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _chunk_fixed(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    n = len(text)
    if n == 0:
        return []
    step = max(1, size - overlap)
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + size)
        trimmed = _trim_span(text, pos, end)
        if trimmed is not None:
            spans.append(trimmed)
        if end >= n:
            break
        pos += step
    return spans


def _split_atomic_spans(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Split text into contiguous non-empty (start, end) spans using a regex separator."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in pattern.finditer(text):
        seg = _trim_span(text, pos, match.start())
        if seg is not None:
            spans.append(seg)
        pos = match.end()
    tail = _trim_span(text, pos, len(text))
    if tail is not None:
        spans.append(tail)
    return spans


def _pack_spans(
    text: str,
    units: list[tuple[int, int]],
    size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Greedily pack ordered (start, end) units into windows <= size with trailing unit overlap."""
    if not units:
        return []

    # Break any single oversized unit with fixed windowing so size bound is respected.
    bounded: list[tuple[int, int]] = []
    for u_start, u_end in units:
        if u_end - u_start <= size:
            bounded.append((u_start, u_end))
        else:
            for sub_s, sub_e in _chunk_fixed(text[u_start:u_end], size, overlap):
                bounded.append((u_start + sub_s, u_start + sub_e))

    result: list[tuple[int, int]] = []
    i = 0
    n = len(bounded)
    while i < n:
        win_start = bounded[i][0]
        win_end = bounded[i][1]
        j = i + 1
        while j < n and (bounded[j][1] - win_start) <= size:
            win_end = bounded[j][1]
            j += 1

        trimmed = _trim_span(text, win_start, win_end)
        if trimmed is not None:
            result.append(trimmed)

        if j >= n:
            break

        if overlap <= 0:
            i = j
        else:
            # Step backward to retain units whose span overlaps the trailing `overlap` chars.
            next_i = j
            while next_i > i + 1 and (win_end - bounded[next_i - 1][0]) <= overlap:
                next_i -= 1
            i = next_i if next_i < j else j

    return result


def _chunk_sentence(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    for p_start, p_end in _split_atomic_spans(text, re.compile(r"\n\s*\n")):
        para = text[p_start:p_end]
        for s_start, s_end in _split_atomic_spans(para, _SENTENCE_SPLIT_RE):
            units.append((p_start + s_start, p_start + s_end))
    return _pack_spans(text, units, size, overlap)


def _recursive_split_span(
    text: str,
    start: int,
    end: int,
    size: int,
    overlap: int,
    separators: tuple[str, ...],
) -> list[tuple[int, int]]:
    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    s, e = trimmed
    if e - s <= size:
        return [(s, e)]
    if not separators:
        return [(s + a, s + b) for a, b in _chunk_fixed(text[s:e], size, overlap)]

    sep = separators[0]
    rest = separators[1:]
    sub = text[s:e]
    parts: list[tuple[int, int]] = []
    pos = 0
    while True:
        idx = sub.find(sep, pos)
        if idx == -1:
            t = _trim_span(text, s + pos, e)
            if t is not None:
                parts.append(t)
            break
        # Keep punctuation separator (like '. ') attached to the preceding unit
        cut = idx + len(sep) if sep.startswith(".") else idx
        t = _trim_span(text, s + pos, s + cut)
        if t is not None:
            parts.append(t)
        pos = idx + len(sep)

    if len(parts) <= 1:
        return _recursive_split_span(text, s, e, size, overlap, rest)

    refined: list[tuple[int, int]] = []
    for ps, pe in parts:
        if pe - ps <= size:
            refined.append((ps, pe))
        else:
            refined.extend(_recursive_split_span(text, ps, pe, size, overlap, rest))
    return _pack_spans(text, refined, size, overlap)


def _chunk_recursive(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    return _recursive_split_span(text, 0, len(text), size, overlap, ("\n\n", "\n", ". ", " "))


def _chunk_markdown(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Markdown-aware chunker that keeps headings attached and avoids splitting fenced blocks."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    # Build atomic blocks: heading sections, fenced code blocks, and paragraphs.
    blocks: list[tuple[int, int, str]] = []  # (start, end, kind)
    offset = 0
    in_fence = False
    block_start: int | None = None
    block_kind = "para"

    def flush(end_offset: int) -> None:
        nonlocal block_start
        if block_start is not None:
            t = _trim_span(text, block_start, end_offset)
            if t is not None:
                blocks.append((t[0], t[1], block_kind))
            block_start = None

    for line in lines:
        line_start = offset
        line_end = offset + len(line)
        stripped = line.strip()

        if stripped.startswith("```"):
            if not in_fence:
                flush(line_start)
                in_fence = True
                block_start = line_start
                block_kind = "code"
            else:
                in_fence = False
                flush(line_end)
            offset = line_end
            continue

        if in_fence:
            offset = line_end
            continue

        if _HEADING_RE.match(stripped):
            flush(line_start)
            blocks.append((line_start, line_end, "heading"))
            offset = line_end
            continue

        if stripped == "":
            flush(line_start)
            offset = line_end
            continue

        if block_start is None:
            block_start = line_start
            block_kind = "para"
        offset = line_end

    flush(len(text))

    # Group blocks into sections starting at each heading, keeping heading with its content.
    sections: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for b_start, b_end, kind in blocks:
        if kind == "heading" and current:
            sections.append(current)
            current = [(b_start, b_end)]
        else:
            current.append((b_start, b_end))
    if current:
        sections.append(current)

    spans: list[tuple[int, int]] = []
    for sec in sections:
        sec_start = sec[0][0]
        sec_end = sec[-1][1]
        if sec_end - sec_start <= size:
            t = _trim_span(text, sec_start, sec_end)
            if t is not None:
                spans.append(t)
        else:
            # Pack blocks inside the section so fenced code blocks stay intact when <= size.
            spans.extend(_pack_spans(text, sec, size, overlap))

    return spans


def chunk_document(doc: Document, spec: ChunkSpec) -> list[Chunk]:
    """Split a single Document into Chunks according to spec."""
    text = doc.text
    if not text or not text.strip():
        return []

    if spec.strategy == "fixed":
        spans = _chunk_fixed(text, spec.chunk_size, spec.overlap)
    elif spec.strategy == "sentence":
        spans = _chunk_sentence(text, spec.chunk_size, spec.overlap)
    elif spec.strategy == "recursive":
        spans = _chunk_recursive(text, spec.chunk_size, spec.overlap)
    elif spec.strategy == "markdown":
        spans = _chunk_markdown(text, spec.chunk_size, spec.overlap)
    else:
        raise ValueError(f"Unsupported strategy: {spec.strategy}")

    chunks: list[Chunk] = []
    for idx, (start, end) in enumerate(spans):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#c{idx}",
                doc_id=doc.doc_id,
                index=idx,
                start=start,
                end=end,
                text=text[start:end],
                metadata=dict(doc.metadata),
            )
        )
    return chunks


def chunk_documents(docs: list[Document], spec: ChunkSpec) -> list[Chunk]:
    """Chunk an entire corpus of Documents."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, spec))
    return all_chunks


def _extract_code_block_spans(doc_text: str) -> list[tuple[int, int]]:
    """Return exact [start, end) character spans for fenced code blocks in a document."""
    spans: list[tuple[int, int]] = []
    offset = 0
    in_fence = False
    fence_start = 0
    for line in doc_text.splitlines(keepends=True):
        if line.strip().startswith("```"):
            if not in_fence:
                in_fence = True
                fence_start = offset
            else:
                in_fence = False
                spans.append((fence_start, offset + len(line)))
        offset += len(line)
    if in_fence:
        spans.append((fence_start, len(doc_text)))
    return spans


def _is_mid_sentence_boundary(doc_text: str, start: int, end: int) -> bool:
    """Detect whether a chunk cuts awkwardly inside a word or mid-sentence."""
    if start > 0 and start < len(doc_text):
        prev_ch = doc_text[start - 1]
        curr_ch = doc_text[start]
        if prev_ch.isalnum() and curr_ch.isalnum():
            return True
    if end < len(doc_text) and end > 0:
        prev_ch = doc_text[end - 1]
        next_ch = doc_text[end]
        if prev_ch.isalnum() and next_ch.isalnum():
            return True
        if prev_ch not in '.!?:`"\n)]}' and next_ch != "\n":
            return True
    return False


def analyze_chunks(
    docs: list[Document],
    chunks: list[Chunk],
    spec: ChunkSpec,
) -> ChunkQualityStats:
    """Compute length distribution and structural split-quality metrics."""
    doc_code_spans = {d.doc_id: _extract_code_block_spans(d.text) for d in docs}
    total_code_blocks = sum(len(spans) for spans in doc_code_spans.values())

    if not chunks:
        return ChunkQualityStats(
            chunk_count=0,
            doc_count=len(docs),
            min_chars=0,
            median_chars=0.0,
            p95_chars=0.0,
            max_chars=0,
            mean_est_tokens=0.0,
            mid_sentence_splits=0,
            broken_code_blocks=0,
            tiny_chunks=0,
            overlap_redundancy_ratio=0.0,
            total_code_blocks=total_code_blocks,
            broken_source_code_blocks=total_code_blocks,
        )

    doc_map = {d.doc_id: d.text for d in docs}
    chunks_by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        chunks_by_doc.setdefault(c.doc_id, []).append(c)

    broken_source_blocks = 0
    for doc_id, spans in doc_code_spans.items():
        doc_chunks = chunks_by_doc.get(doc_id, [])
        for b_start, b_end in spans:
            trimmed = _trim_span(doc_map[doc_id], b_start, b_end)
            if trimmed is None:
                continue
            ts, te = trimmed
            if not any(c.start <= ts and c.end >= te for c in doc_chunks):
                broken_source_blocks += 1

    lengths = sorted(len(c.text) for c in chunks)
    p95_idx = min(len(lengths) - 1, int(0.95 * (len(lengths) - 1)))
    tiny_limit = max(20, int(spec.chunk_size * 0.2))

    mid_splits = 0
    broken_code = 0
    tiny = 0
    total_chars = 0
    overlap_chars = 0

    prev_by_doc: dict[str, Chunk] = {}
    for c in chunks:
        total_chars += len(c.text)
        if len(c.text) < tiny_limit:
            tiny += 1
        # Unbalanced fenced code markers (odd count of triple backticks)
        fence_count = sum(1 for line in c.text.splitlines() if line.strip().startswith("```"))
        if fence_count % 2 == 1:
            broken_code += 1
        doc_text = doc_map.get(c.doc_id)
        if doc_text is not None and _is_mid_sentence_boundary(doc_text, c.start, c.end):
            mid_splits += 1

        prev = prev_by_doc.get(c.doc_id)
        if prev is not None and c.start < prev.end:
            overlap_chars += min(prev.end, c.end) - c.start
        prev_by_doc[c.doc_id] = c

    est_tokens = [max(1, len(c.text.split())) for c in chunks]
    return ChunkQualityStats(
        chunk_count=len(chunks),
        doc_count=len(docs),
        min_chars=lengths[0],
        median_chars=float(statistics.median(lengths)),
        p95_chars=float(lengths[p95_idx]),
        max_chars=lengths[-1],
        mean_est_tokens=sum(est_tokens) / len(est_tokens),
        mid_sentence_splits=mid_splits,
        broken_code_blocks=broken_code,
        tiny_chunks=tiny,
        overlap_redundancy_ratio=(overlap_chars / total_chars) if total_chars > 0 else 0.0,
        total_code_blocks=total_code_blocks,
        broken_source_code_blocks=broken_source_blocks,
    )
