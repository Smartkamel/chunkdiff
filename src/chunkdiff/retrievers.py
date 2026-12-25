"""Zero-dependency lexical/hybrid retrievers and optional SentenceTransformer dense backend."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

from .chunkers import Chunk

RETRIEVERS = ("bm25", "tfidf", "hybrid")

_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:[-'][a-z0-9_]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenizer suitable for prose and technical docs."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class SearchHit:
    """Single ranked retrieval result."""

    chunk: Chunk
    rank: int
    score: float
    matched_terms: tuple[str, ...] = ()


class Retriever(ABC):
    """Abstract retriever interface."""

    name: str = "base"

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None:
        """Build an index over the given chunks."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return top-k ranked chunks for the query."""


class BM25Retriever(Retriever):
    """Exact Okapi BM25 retriever (k1=1.5, b=0.75) in pure Python."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._tf = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for c in self._chunks:
            tokens = tokenize(c.text)
            counts = Counter(tokens)
            self._tf.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n = len(self._chunks)
        self._avgdl = (sum(self._doc_lens) / n) if n > 0 else 0.0
        self._idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()
        }

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not self._chunks or k <= 0:
            return []
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms:
            return []

        scored: list[tuple[float, int, tuple[str, ...]]] = []
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0

        for idx, counts in enumerate(self._tf):
            dl = self._doc_lens[idx]
            score = 0.0
            matched: list[str] = []
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                matched.append(term)
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx, tuple(matched)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(chunk=self._chunks[idx], rank=rank, score=score, matched_terms=matched)
            for rank, (score, idx, matched) in enumerate(scored[:k], start=1)
        ]


class TFIDFRetriever(Retriever):
    """Sublinear TF-IDF cosine similarity retriever in pure Python."""

    name = "tfidf"

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._doc_vecs: list[dict[str, float]] = []
        self._doc_norms: list[float] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        raw_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for c in self._chunks:
            counts = Counter(tokenize(c.text))
            raw_tfs.append(counts)
            for term in counts:
                df[term] += 1

        n = len(self._chunks)
        self._idf = {term: math.log((n + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}
        self._doc_vecs = []
        self._doc_norms = []
        for counts in raw_tfs:
            vec = {term: (1.0 + math.log(tf)) * self._idf[term] for term, tf in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values()))
            self._doc_vecs.append(vec)
            self._doc_norms.append(norm)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not self._chunks or k <= 0:
            return []
        q_counts = Counter(tokenize(query))
        if not q_counts:
            return []

        q_vec: dict[str, float] = {}
        for term, tf in q_counts.items():
            idf = self._idf.get(term)
            if idf is not None:
                q_vec[term] = (1.0 + math.log(tf)) * idf
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return []

        scored: list[tuple[float, int, tuple[str, ...]]] = []
        for idx, d_vec in enumerate(self._doc_vecs):
            d_norm = self._doc_norms[idx]
            if d_norm == 0.0:
                continue
            dot = 0.0
            matched: list[str] = []
            for term, q_w in q_vec.items():
                d_w = d_vec.get(term)
                if d_w is not None:
                    dot += q_w * d_w
                    matched.append(term)
            if dot > 0.0:
                scored.append((dot / (q_norm * d_norm), idx, tuple(matched)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(chunk=self._chunks[idx], rank=rank, score=score, matched_terms=matched)
            for rank, (score, idx, matched) in enumerate(scored[:k], start=1)
        ]


class SentenceTransformerRetriever(Retriever):
    """Optional dense cosine retriever powered by sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.name = f"st:{model_name}"
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense SentenceTransformer retrieval requires sentence-transformers. "
                "Install with: pip install 'chunkdiff[st]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._chunks: list[Chunk] = []
        self._embeddings = None

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._embeddings = None
            return
        self._embeddings = self._model.encode(
            [c.text for c in self._chunks],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not self._chunks or self._embeddings is None or k <= 0:
            return []
        q_emb = self._model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = (self._embeddings @ q_emb).tolist()
        q_terms = set(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        hits: list[SearchHit] = []
        for rank, idx in enumerate(order, start=1):
            c_terms = set(tokenize(self._chunks[idx].text))
            matched = tuple(sorted(q_terms & c_terms))
            hits.append(
                SearchHit(
                    chunk=self._chunks[idx],
                    rank=rank,
                    score=float(scores[idx]),
                    matched_terms=matched,
                )
            )
        return hits


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion (RRF) combining two or more retrievers."""

    name = "hybrid"

    def __init__(
        self,
        retrievers: list[Retriever] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._retrievers = (
            retrievers
            if retrievers is not None
            else [
                BM25Retriever(),
                TFIDFRetriever(),
            ]
        )
        self.rrf_k = rrf_k
        self._chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        for ret in self._retrievers:
            ret.index(self._chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not self._chunks or k <= 0:
            return []
        pool_k = max(k * 4, 20)
        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}
        matched_by_id: dict[str, set[str]] = {}

        for ret in self._retrievers:
            for hit in ret.search(query, k=pool_k):
                cid = hit.chunk.chunk_id
                chunk_by_id[cid] = hit.chunk
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + hit.rank)
                matched_by_id.setdefault(cid, set()).update(hit.matched_terms)

        ordered = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            SearchHit(
                chunk=chunk_by_id[cid],
                rank=rank,
                score=score,
                matched_terms=tuple(sorted(matched_by_id[cid])),
            )
            for rank, (cid, score) in enumerate(ordered[:k], start=1)
        ]


def build_retriever(name: str = "bm25", *, st_model: str | None = None) -> Retriever:
    """Instantiate a retriever by name ('bm25', 'tfidf', 'hybrid', or 'st:<model>')."""
    if st_model:
        if name == "hybrid":
            return HybridRetriever([BM25Retriever(), SentenceTransformerRetriever(st_model)])
        return SentenceTransformerRetriever(st_model)

    key = name.strip()
    if key.startswith("st:"):
        return SentenceTransformerRetriever(key[3:])

    low = key.lower()
    if low == "bm25":
        return BM25Retriever()
    if low == "tfidf":
        return TFIDFRetriever()
    if low == "hybrid":
        return HybridRetriever()
    raise ValueError(
        f"Unknown retriever '{name}'. Choose from: {', '.join(RETRIEVERS)}, or 'st:<model_name>'."
    )
