"""Load document corpora and evaluation query sets from local files or directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chunkers import Document
from .evaluator import EvalQuery

_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".py", ".ts", ".js"}


def _doc_from_record(rec: dict[str, Any], fallback_id: str) -> Document:
    doc_id = str(rec.get("doc_id") or rec.get("id") or fallback_id)
    text = rec.get("text")
    if text is None:
        text = rec.get("content", "")
    meta = rec.get("metadata")
    return Document(
        doc_id=doc_id,
        text=str(text),
        metadata=dict(meta) if isinstance(meta, dict) else {},
    )


def load_documents(source: str | Path) -> list[Document]:
    """Load documents from a directory of text/markdown files, a single file, or JSON/JSONL."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Document source not found: {source}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "documents" in raw:
                raw = raw["documents"]
            if not isinstance(raw, list):
                raise ValueError(f"Expected a JSON list of documents in {path}")
            return [
                _doc_from_record(item, f"doc_{idx}")
                for idx, item in enumerate(raw)
                if isinstance(item, dict)
            ]
        if suffix == ".jsonl":
            docs: list[Document] = []
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                if isinstance(rec, dict):
                    docs.append(_doc_from_record(rec, f"doc_{idx}"))
            return docs
        return [Document(doc_id=path.name, text=path.read_text(encoding="utf-8"))]

    docs = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file():
            continue
        if any(part.startswith(".") for part in file_path.relative_to(path).parts):
            continue
        if file_path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        rel_id = file_path.relative_to(path).as_posix()
        docs.append(Document(doc_id=rel_id, text=file_path.read_text(encoding="utf-8")))

    if not docs:
        raise ValueError(
            f"No readable documents found under {path}. "
            f"Supported extensions: {', '.join(sorted(_TEXT_SUFFIXES))}"
        )
    return docs


def load_queries(source: str | Path) -> list[EvalQuery]:
    """Load evaluation queries from a .json or .jsonl file."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Queries file not found: {source}")

    if path.suffix.lower() == ".jsonl":
        items = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "queries" in raw:
            raw = raw["queries"]
        if not isinstance(raw, list):
            raise ValueError(f"Expected a JSON list of queries in {path}")
        items = raw

    queries = [EvalQuery.from_dict(item) for item in items if isinstance(item, dict)]
    if not queries:
        raise ValueError(f"No evaluation queries found in {path}")
    return queries
