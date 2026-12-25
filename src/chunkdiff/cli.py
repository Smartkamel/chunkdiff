"""Command-line interface for chunkdiff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .chunkers import STRATEGIES, ChunkSpec, analyze_chunks, chunk_documents, parse_strategy_spec
from .demo import get_demo_data
from .evaluator import compare_strategies, evaluate_strategy
from .formatters import (
    format_chunk_terminal,
    format_compare_terminal,
    format_eval_terminal,
    render_comparison_html,
    to_json,
)
from .loader import load_documents, load_queries
from .server import serve_studio


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chunkdiff",
        description=(
            "Zero-dependency RAG chunking and retrieval debugger with CLI evaluation, "
            "CI gates, and a local interactive web UI."
        ),
    )
    parser.add_argument("--version", action="version", version=f"chunkdiff {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo", help="Compare fixed vs markdown chunking on the built-in corpus."
    )
    p_demo.add_argument("--a", default="fixed:200:0", help="Baseline spec (default: fixed:200:0).")
    p_demo.add_argument(
        "--b", default="markdown:420:60", help="Candidate spec (default: markdown:420:60)."
    )
    p_demo.add_argument("--retriever", default="hybrid", help="Retriever: bm25, tfidf, hybrid.")
    p_demo.add_argument("--k", type=int, default=3, help="Cutoff K for metrics (default: 3).")
    p_demo.add_argument(
        "--html", dest="html_out", default=None, help="Write HTML comparison report."
    )
    p_demo.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_demo.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_chunk = sub.add_parser(
        "chunk", help="Inspect chunk sizes and split quality for a document set."
    )
    p_chunk.add_argument("docs", help="Path to documents directory, file, or .json/.jsonl.")
    p_chunk.add_argument("--strategy", default="recursive", choices=STRATEGIES)
    p_chunk.add_argument("--size", type=int, default=400, help="Target chunk size in chars.")
    p_chunk.add_argument("--overlap", type=int, default=60, help="Chunk overlap in chars.")
    p_chunk.add_argument("--samples", type=int, default=5, help="Sample chunks to print.")
    p_chunk.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_chunk.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_eval = sub.add_parser("eval", help="Evaluate one chunking strategy against labeled queries.")
    p_eval.add_argument("docs", help="Path to documents directory, file, or .json/.jsonl.")
    p_eval.add_argument("--queries", required=True, help="Path to evaluation queries .json/.jsonl.")
    p_eval.add_argument(
        "--spec", default="recursive:400:60", help="Chunk spec 'strategy:size:overlap'."
    )
    p_eval.add_argument("--retriever", default="hybrid", help="bm25, tfidf, hybrid, or st:<model>.")
    p_eval.add_argument("--k", type=int, default=5, help="Top-K cutoff (default: 5).")
    p_eval.add_argument(
        "--fail-under-mrr", type=float, default=None, help="Exit 1 if MRR@K < threshold."
    )
    p_eval.add_argument(
        "--fail-under-recall", type=float, default=None, help="Exit 1 if Recall@K < threshold."
    )
    p_eval.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_eval.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_cmp = sub.add_parser("compare", help="Compare two chunking strategies side-by-side.")
    p_cmp.add_argument("docs", help="Path to documents directory, file, or .json/.jsonl.")
    p_cmp.add_argument("--queries", required=True, help="Path to evaluation queries .json/.jsonl.")
    p_cmp.add_argument("--a", required=True, help="Baseline spec, e.g. fixed:250:0.")
    p_cmp.add_argument("--b", required=True, help="Candidate spec, e.g. markdown:450:60.")
    p_cmp.add_argument("--retriever", default="hybrid", help="bm25, tfidf, hybrid, or st:<model>.")
    p_cmp.add_argument("--k", type=int, default=5, help="Top-K cutoff (default: 5).")
    p_cmp.add_argument(
        "--html", dest="html_out", default=None, help="Write HTML comparison report."
    )
    p_cmp.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 if candidate MRR@K or Recall@K regresses below baseline.",
    )
    p_cmp.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_cmp.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_srv = sub.add_parser("serve", help="Launch the local interactive chunkdiff web studio.")
    p_srv.add_argument(
        "--docs", default=None, help="Optional documents path (defaults to demo corpus)."
    )
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Port number (default: 8765).")
    p_srv.add_argument(
        "--no-open", action="store_true", help="Do not open a browser automatically."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    color = False if getattr(args, "no_color", False) else None

    try:
        if args.command == "demo":
            docs, queries = get_demo_data()
            comp = compare_strategies(
                docs,
                queries,
                parse_strategy_spec(args.a),
                parse_strategy_spec(args.b),
                retriever_name=args.retriever,
                k=args.k,
            )
            if args.html_out:
                out = Path(args.html_out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(render_comparison_html(comp), encoding="utf-8")
            print(to_json(comp) if args.as_json else format_compare_terminal(comp, color=color))
            return 0

        if args.command == "chunk":
            docs = load_documents(args.docs)
            spec = ChunkSpec(strategy=args.strategy, chunk_size=args.size, overlap=args.overlap)
            chunks = chunk_documents(docs, spec)
            stats = analyze_chunks(docs, chunks, spec)
            if args.as_json:
                print(
                    to_json(
                        {
                            "spec": spec.__dict__,
                            "stats": stats.__dict__,
                            "chunks": [c.__dict__ for c in chunks],
                        }
                    )
                )
            else:
                print(
                    format_chunk_terminal(
                        spec, stats, chunks, show_samples=args.samples, color=color
                    )
                )
            return 0

        if args.command == "eval":
            docs = load_documents(args.docs)
            queries = load_queries(args.queries)
            rep = evaluate_strategy(
                docs,
                queries,
                parse_strategy_spec(args.spec),
                retriever_name=args.retriever,
                k=args.k,
            )
            print(to_json(rep) if args.as_json else format_eval_terminal(rep, color=color))
            if args.fail_under_mrr is not None and rep.mrr_at_k < args.fail_under_mrr:
                return 1
            if args.fail_under_recall is not None and rep.recall_at_k < args.fail_under_recall:
                return 1
            return 0

        if args.command == "compare":
            docs = load_documents(args.docs)
            queries = load_queries(args.queries)
            comp = compare_strategies(
                docs,
                queries,
                parse_strategy_spec(args.a),
                parse_strategy_spec(args.b),
                retriever_name=args.retriever,
                k=args.k,
            )
            if args.html_out:
                out = Path(args.html_out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(render_comparison_html(comp), encoding="utf-8")
            print(to_json(comp) if args.as_json else format_compare_terminal(comp, color=color))
            if args.fail_on_regression and (comp.delta_mrr < -1e-9 or comp.delta_recall < -1e-9):
                return 1
            return 0

        if args.command == "serve":
            docs = load_documents(args.docs) if args.docs else None
            serve_studio(docs, host=args.host, port=args.port, open_browser=not args.no_open)
            return 0

    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
