"""chunkdiff: zero-dependency RAG chunking and retrieval debugger."""

from .chunkers import (
    Chunk,
    ChunkQualityStats,
    ChunkSpec,
    Document,
    analyze_chunks,
    chunk_documents,
    parse_strategy_spec,
)
from .evaluator import (
    UNTAGGED_SLICE,
    EvalQuery,
    EvalReport,
    QueryComparison,
    QueryEvalResult,
    StrategyComparison,
    TagSliceComparison,
    TagSliceReport,
    compare_strategies,
    evaluate_strategy,
)
from .loader import load_documents, load_queries
from .retrievers import (
    BM25Retriever,
    HybridRetriever,
    Retriever,
    SearchHit,
    SentenceTransformerRetriever,
    TFIDFRetriever,
    build_retriever,
)

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "BM25Retriever",
    "Chunk",
    "ChunkQualityStats",
    "ChunkSpec",
    "Document",
    "EvalQuery",
    "EvalReport",
    "HybridRetriever",
    "QueryComparison",
    "QueryEvalResult",
    "Retriever",
    "SearchHit",
    "SentenceTransformerRetriever",
    "StrategyComparison",
    "TFIDFRetriever",
    "TagSliceComparison",
    "TagSliceReport",
    "UNTAGGED_SLICE",
    "analyze_chunks",
    "build_retriever",
    "chunk_documents",
    "compare_strategies",
    "evaluate_strategy",
    "load_documents",
    "load_queries",
    "parse_strategy_spec",
]
