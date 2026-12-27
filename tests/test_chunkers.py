"""Tests for chunking strategies, exact character offsets, and split-quality metrics."""

from __future__ import annotations

import pytest

from chunkdiff.chunkers import (
    STRATEGIES,
    ChunkSpec,
    Document,
    analyze_chunks,
    chunk_document,
    chunk_documents,
    parse_strategy_spec,
)
from chunkdiff.demo import get_demo_data


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(("size", "overlap"), [(120, 0), (220, 40), (450, 80)])
def test_exact_character_offsets_invariant(strategy: str, size: int, overlap: int) -> None:
    docs, _ = get_demo_data()
    spec = ChunkSpec(strategy=strategy, chunk_size=size, overlap=overlap)
    chunks = chunk_documents(docs, spec)
    assert chunks

    doc_map = {d.doc_id: d.text for d in docs}
    for c in chunks:
        assert 0 <= c.start < c.end <= len(doc_map[c.doc_id])
        assert doc_map[c.doc_id][c.start : c.end] == c.text
        assert c.text == c.text.strip()


def test_markdown_preserves_code_blocks_better_than_fixed() -> None:
    docs, _ = get_demo_data()
    fixed_spec = ChunkSpec("fixed", 200, 0)
    md_spec = ChunkSpec("markdown", 450, 60)

    fixed_stats = analyze_chunks(docs, chunk_documents(docs, fixed_spec), fixed_spec)
    md_stats = analyze_chunks(docs, chunk_documents(docs, md_spec), md_spec)

    assert fixed_stats.broken_code_blocks > 0
    assert md_stats.broken_code_blocks == 0
    assert fixed_stats.total_code_blocks == 5
    assert md_stats.total_code_blocks == 5
    assert 0 < fixed_stats.broken_source_code_blocks <= fixed_stats.total_code_blocks
    assert md_stats.broken_source_code_blocks == 0


def test_broken_source_code_blocks_bounded_by_total_code_blocks() -> None:
    docs, _ = get_demo_data()
    spec = ChunkSpec("fixed", 420, 60)
    stats = analyze_chunks(docs, chunk_documents(docs, spec), spec)
    assert stats.total_code_blocks == 5
    # Unbalanced chunks can exceed source blocks (6 > 5), while broken source blocks cannot.
    assert stats.broken_code_blocks > stats.total_code_blocks
    assert 0 < stats.broken_source_code_blocks <= stats.total_code_blocks

    plain_docs = [Document("plain", "No fenced code blocks here at all.")]
    plain_stats = analyze_chunks(plain_docs, chunk_documents(plain_docs, spec), spec)
    assert plain_stats.total_code_blocks == 0
    assert plain_stats.broken_source_code_blocks == 0


def test_empty_and_whitespace_documents_produce_no_chunks() -> None:
    docs = [Document("empty", ""), Document("ws", "   \n\t\n  ")]
    spec = ChunkSpec("recursive", 100, 20)
    chunks = chunk_documents(docs, spec)
    assert chunks == []
    stats = analyze_chunks(docs, chunks, spec)
    assert stats.chunk_count == 0
    assert stats.doc_count == 2


def test_oversized_single_token_and_unicode_text() -> None:
    text = ("alpha" * 80) + " سلام دنیا 🚀 " + ("beta" * 80)
    doc = Document("uni", text)
    for strat in STRATEGIES:
        spec = ChunkSpec(strat, 100, 20)
        chunks = chunk_document(doc, spec)
        assert len(chunks) >= 4
        for c in chunks:
            assert text[c.start : c.end] == c.text


def test_parse_strategy_spec_and_validation() -> None:
    assert parse_strategy_spec("markdown:420:60") == ChunkSpec("markdown", 420, 60)
    assert parse_strategy_spec("fixed:250") == ChunkSpec("fixed", 250, 0)
    assert parse_strategy_spec("sentence") == ChunkSpec("sentence", 400, 0)

    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        parse_strategy_spec("bogus:100:0")
    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkSpec("fixed", 100, 100)
    with pytest.raises(ValueError, match="positive"):
        ChunkSpec("fixed", 0, 0)
