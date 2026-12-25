"""Retrieval evaluation metrics (Hit@K, Recall@K, MRR@K, NDCG@K) and strategy comparison."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from .chunkers import Chunk, ChunkQualityStats, ChunkSpec, Document, analyze_chunks, chunk_documents
from .retrievers import SearchHit, build_retriever


@dataclass(frozen=True)
class EvalQuery:
    """Evaluation query with ground-truth relevant doc IDs and/or required answer substrings."""

    query: str
    relevant_docs: tuple[str, ...] = ()
    relevant_substrings: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalQuery:
        q = str(data.get("query", "")).strip()
        if not q:
            raise ValueError("Evaluation query item is missing a non-empty 'query' field.")
        docs = tuple(str(x) for x in (data.get("relevant_docs") or ()))
        subs = tuple(str(x) for x in (data.get("relevant_substrings") or ()))
        return cls(query=q, relevant_docs=docs, relevant_substrings=subs)


@dataclass(frozen=True)
class QueryEvalResult:
    """Retrieval outcome and IR metrics for a single query."""

    query: str
    hit: bool
    first_relevant_rank: int | None
    reciprocal_rank: float
    recall_at_k: float
    ndcg_at_k: float
    top_hits: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvalReport:
    """Aggregate evaluation report for a chunking + retrieval configuration."""

    spec: ChunkSpec
    retriever_name: str
    k: int
    quality: ChunkQualityStats
    query_count: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    queries: list[QueryEvalResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryComparison:
    """Side-by-side per-query rank shift between strategy A and strategy B."""

    query: str
    rank_a: int | None
    rank_b: int | None
    mrr_a: float
    mrr_b: float
    recall_a: float
    recall_b: float
    outcome: str  # "improved" | "regressed" | "unchanged"


@dataclass
class StrategyComparison:
    """Side-by-side comparison of two chunking strategies on the same corpus and queries."""

    report_a: EvalReport
    report_b: EvalReport
    delta_hit_rate: float
    delta_recall: float
    delta_mrr: float
    delta_ndcg: float
    improved_queries: int
    regressed_queries: int
    unchanged_queries: int
    per_query: list[QueryComparison]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _chunk_matches_query(chunk: Chunk, query: EvalQuery) -> bool:
    doc_match = (not query.relevant_docs) or (chunk.doc_id in query.relevant_docs)
    if not doc_match:
        return False
    if query.relevant_substrings:
        lowered = chunk.text.lower()
        return any(sub.lower() in lowered for sub in query.relevant_substrings)
    return bool(query.relevant_docs)


def _evaluate_single_query(
    query: EvalQuery,
    hits: list[SearchHit],
    k: int,
    total_relevant_chunks: int,
) -> QueryEvalResult:
    relevance: list[int] = []
    first_rank: int | None = None

    found_docs: set[str] = set()
    found_subs: set[str] = set()

    for hit in hits[:k]:
        is_rel = _chunk_matches_query(hit.chunk, query)
        relevance.append(1 if is_rel else 0)
        if is_rel and first_rank is None:
            first_rank = hit.rank
        if is_rel:
            if hit.chunk.doc_id in query.relevant_docs:
                found_docs.add(hit.chunk.doc_id)
            lowered = hit.chunk.text.lower()
            for sub in query.relevant_substrings:
                if sub.lower() in lowered:
                    found_subs.add(sub)

    hit_bool = first_rank is not None
    rr = (1.0 / first_rank) if first_rank is not None else 0.0

    # Recall@K: fraction of ground-truth targets covered in top-K
    if query.relevant_substrings:
        recall = len(found_subs) / len(query.relevant_substrings)
    elif query.relevant_docs:
        recall = len(found_docs) / len(query.relevant_docs)
    else:
        recall = 0.0

    # Exact binary NDCG@K against the actual number of relevant chunks in the index
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevance))
    ideal_count = min(k, max(total_relevant_chunks, sum(relevance)))
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_count))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    serialized_hits = [
        {
            "rank": h.rank,
            "chunk_id": h.chunk.chunk_id,
            "doc_id": h.chunk.doc_id,
            "score": round(h.score, 6),
            "relevant": _chunk_matches_query(h.chunk, query),
            "start": h.chunk.start,
            "end": h.chunk.end,
            "matched_terms": list(h.matched_terms),
            "preview": h.chunk.text[:160].replace("\n", " "),
        }
        for h in hits[:k]
    ]

    return QueryEvalResult(
        query=query.query,
        hit=hit_bool,
        first_relevant_rank=first_rank,
        reciprocal_rank=rr,
        recall_at_k=recall,
        ndcg_at_k=ndcg,
        top_hits=serialized_hits,
    )


def evaluate_strategy(
    docs: list[Document],
    queries: list[EvalQuery],
    spec: ChunkSpec,
    *,
    retriever_name: str = "bm25",
    st_model: str | None = None,
    k: int = 5,
) -> EvalReport:
    """Chunk documents, index with the selected retriever, and evaluate queries."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    chunks = chunk_documents(docs, spec)
    quality = analyze_chunks(docs, chunks, spec)
    retriever = build_retriever(retriever_name, st_model=st_model)
    retriever.index(chunks)

    results = [
        _evaluate_single_query(
            q,
            retriever.search(q.query, k=k),
            k,
            total_relevant_chunks=sum(1 for c in chunks if _chunk_matches_query(c, q)),
        )
        for q in queries
    ]
    n = len(results)
    return EvalReport(
        spec=spec,
        retriever_name=retriever.name,
        k=k,
        quality=quality,
        query_count=n,
        hit_rate_at_k=(sum(1 for r in results if r.hit) / n) if n > 0 else 0.0,
        recall_at_k=(sum(r.recall_at_k for r in results) / n) if n > 0 else 0.0,
        mrr_at_k=(sum(r.reciprocal_rank for r in results) / n) if n > 0 else 0.0,
        ndcg_at_k=(sum(r.ndcg_at_k for r in results) / n) if n > 0 else 0.0,
        queries=results,
    )


def compare_strategies(
    docs: list[Document],
    queries: list[EvalQuery],
    spec_a: ChunkSpec,
    spec_b: ChunkSpec,
    *,
    retriever_name: str = "bm25",
    st_model: str | None = None,
    k: int = 5,
) -> StrategyComparison:
    """Run two chunking strategies on the same corpus/queries and compute rank shifts."""
    rep_a = evaluate_strategy(
        docs, queries, spec_a, retriever_name=retriever_name, st_model=st_model, k=k
    )
    rep_b = evaluate_strategy(
        docs, queries, spec_b, retriever_name=retriever_name, st_model=st_model, k=k
    )

    per_query: list[QueryComparison] = []
    improved = regressed = unchanged = 0

    for qa, qb in zip(rep_a.queries, rep_b.queries, strict=True):
        score_a = (qa.recall_at_k, qa.reciprocal_rank)
        score_b = (qb.recall_at_k, qb.reciprocal_rank)
        if score_b > score_a and (
            abs(qb.recall_at_k - qa.recall_at_k) > 1e-9
            or abs(qb.reciprocal_rank - qa.reciprocal_rank) > 1e-9
        ):
            outcome = "improved"
            improved += 1
        elif score_b < score_a and (
            abs(qb.recall_at_k - qa.recall_at_k) > 1e-9
            or abs(qb.reciprocal_rank - qa.reciprocal_rank) > 1e-9
        ):
            outcome = "regressed"
            regressed += 1
        else:
            outcome = "unchanged"
            unchanged += 1

        per_query.append(
            QueryComparison(
                query=qa.query,
                rank_a=qa.first_relevant_rank,
                rank_b=qb.first_relevant_rank,
                mrr_a=qa.reciprocal_rank,
                mrr_b=qb.reciprocal_rank,
                recall_a=qa.recall_at_k,
                recall_b=qb.recall_at_k,
                outcome=outcome,
            )
        )

    return StrategyComparison(
        report_a=rep_a,
        report_b=rep_b,
        delta_hit_rate=rep_b.hit_rate_at_k - rep_a.hit_rate_at_k,
        delta_recall=rep_b.recall_at_k - rep_a.recall_at_k,
        delta_mrr=rep_b.mrr_at_k - rep_a.mrr_at_k,
        delta_ndcg=rep_b.ndcg_at_k - rep_a.ndcg_at_k,
        improved_queries=improved,
        regressed_queries=regressed,
        unchanged_queries=unchanged,
        per_query=per_query,
    )
