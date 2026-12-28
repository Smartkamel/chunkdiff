"""Tests for BM25, TF-IDF, Hybrid RRF retrievers, IR metrics, and loaders."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from chunkdiff import (
    Chunk,
    ChunkSpec,
    Document,
    EvalQuery,
    build_retriever,
    compare_strategies,
    evaluate_strategy,
    load_documents,
    load_queries,
)
from chunkdiff.demo import get_demo_data


@pytest.mark.parametrize("name", ["bm25", "tfidf", "hybrid"])
def test_retrievers_rank_exact_match_first(name: str) -> None:
    chunks = [
        Chunk("a#c0", "a", 0, 0, 40, "SQLite WAL mode prevents SQLITE_BUSY errors."),
        Chunk("b#c0", "b", 0, 0, 40, "Docker multi-stage builds shrink container images."),
        Chunk("c#c0", "c", 0, 0, 40, "PyTorch GradScaler avoids float16 underflow."),
    ]
    ret = build_retriever(name)
    ret.index(chunks)

    hits = ret.search("SQLite WAL SQLITE_BUSY", k=3)
    assert hits and hits[0].chunk.doc_id == "a"
    assert hits[0].rank == 1
    assert ret.search("completely_unmatched_xyz_token", k=3) == []
    assert ret.search("SQLite", k=0) == []


def test_ir_metrics_exact_values() -> None:
    docs = [
        Document("d1", "alpha beta gamma delta"),
        Document("d2", "epsilon zeta eta theta"),
        Document("d3", "alpha epsilon omega"),
    ]
    queries = [
        EvalQuery("beta gamma", relevant_docs=("d1",), relevant_substrings=("beta", "gamma")),
        EvalQuery("nonexistent_zzz", relevant_docs=("d2",)),
    ]
    rep = evaluate_strategy(docs, queries, ChunkSpec("fixed", 200, 0), retriever_name="bm25", k=3)
    assert rep.query_count == 2
    assert math.isclose(rep.hit_rate_at_k, 0.5)
    assert math.isclose(rep.recall_at_k, 0.5)
    assert math.isclose(rep.mrr_at_k, 0.5)
    assert math.isclose(rep.ndcg_at_k, 0.5)


def test_demo_markdown_beats_tiny_fixed_chunks() -> None:
    docs, queries = get_demo_data()
    comp = compare_strategies(
        docs,
        queries,
        ChunkSpec("fixed", 200, 0),
        ChunkSpec("markdown", 420, 60),
        retriever_name="hybrid",
        k=3,
    )
    assert comp.report_b.quality.broken_code_blocks == 0
    assert comp.report_a.quality.broken_code_blocks > 0
    assert comp.report_b.recall_at_k >= comp.report_a.recall_at_k


def test_loaders_for_dir_json_and_jsonl(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("# A\nhello world", encoding="utf-8")
    (docs_dir / ".hidden.md").write_text("ignored", encoding="utf-8")
    loaded_dir = load_documents(docs_dir)
    assert [d.doc_id for d in loaded_dir] == ["a.md"]

    j_docs = tmp_path / "docs.json"
    j_docs.write_text(json.dumps([{"id": "x", "text": "one two"}]), encoding="utf-8")
    assert load_documents(j_docs)[0].doc_id == "x"

    jl_docs = tmp_path / "docs.jsonl"
    jl_docs.write_text('{"doc_id": "y", "content": "three four"}\n', encoding="utf-8")
    assert load_documents(jl_docs)[0].text == "three four"

    q_path = tmp_path / "queries.jsonl"
    q_path.write_text(
        '{"query": "one", "relevant_docs": ["x"], "relevant_substrings": ["two"], '
        '"tags": [" code ", "code", ""]}\n'
        '{"query": "two", "relevant_docs": ["x"], "tag": "prose"}\n',
        encoding="utf-8",
    )
    qs = load_queries(q_path)
    assert len(qs) == 2
    assert qs[0].relevant_docs == ("x",)
    assert qs[0].tags == ("code",)
    assert qs[1].tags == ("prose",)


def test_per_tag_slices_and_untagged_bucket() -> None:
    docs = [
        Document("d1", "alpha beta gamma delta"),
        Document("d2", "epsilon zeta eta theta"),
    ]
    # All untagged -> by_tag stays empty.
    untagged_only = [
        EvalQuery("alpha beta", relevant_docs=("d1",)),
        EvalQuery("epsilon zeta", relevant_docs=("d2",)),
    ]
    rep_plain = evaluate_strategy(
        docs, untagged_only, ChunkSpec("fixed", 200, 0), retriever_name="bm25", k=2
    )
    assert rep_plain.by_tag == []

    # All tagged -> untagged still appears with query_count=0 so zero untagged is explicit.
    all_tagged = [
        EvalQuery("alpha beta", relevant_docs=("d1",), tags=("code",)),
        EvalQuery("epsilon zeta", relevant_docs=("d2",), tags=("prose",)),
    ]
    rep_tagged = evaluate_strategy(
        docs, all_tagged, ChunkSpec("fixed", 200, 0), retriever_name="bm25", k=2
    )
    assert [s.tag for s in rep_tagged.by_tag] == ["code", "prose", "untagged"]
    assert rep_tagged.by_tag[-1].query_count == 0

    # Mixed tagged + untagged -> untagged forms its own trailing slice instead of dropping.
    mixed = [
        EvalQuery("alpha beta", relevant_docs=("d1",), tags=("code", "alpha")),
        EvalQuery("epsilon zeta", relevant_docs=("d2",), tags=("prose",)),
        EvalQuery("nonexistent_zzz", relevant_docs=("d2",)),
    ]
    comp = compare_strategies(
        docs,
        mixed,
        ChunkSpec("fixed", 200, 0),
        ChunkSpec("markdown", 200, 0),
        retriever_name="bm25",
        k=2,
    )
    tags = [s.tag for s in comp.report_a.by_tag]
    assert tags == ["alpha", "code", "prose", "untagged"]
    by_name = {s.tag: s for s in comp.report_a.by_tag}
    assert by_name["code"].query_count == 1
    assert math.isclose(by_name["code"].hit_rate_at_k, 1.0)
    assert by_name["untagged"].query_count == 1
    assert math.isclose(by_name["untagged"].hit_rate_at_k, 0.0)
    assert [s.tag for s in comp.by_tag] == tags
