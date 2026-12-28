"""Terminal, JSON, and self-contained interactive HTML report formatters."""

from __future__ import annotations

import html
import json
import math
import os
import sys
from typing import Any

from .chunkers import Chunk, ChunkQualityStats, ChunkSpec
from .evaluator import EvalReport, StrategyComparison


def _use_color(force_color: bool | None = None) -> bool:
    if force_color is not None:
        return force_color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


class _Ansi:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")


def _render_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cols: list[str]) -> str:
        out = []
        for idx, col in enumerate(cols):
            out.append(col.rjust(widths[idx]) if idx in right_align else col.ljust(widths[idx]))
        return "  ".join(out)

    return [fmt_row(headers), "  ".join("-" * w for w in widths), *(fmt_row(r) for r in rows)]


def _fmt_delta(delta: float, is_pct: bool = True) -> str:
    sign = "+" if delta > 0 else ""
    if is_pct:
        return f"{sign}{delta * 100:.1f}%"
    return f"{sign}{delta:.4f}"


def _short(text: str, max_len: int = 52) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def format_chunk_terminal(
    spec: ChunkSpec,
    stats: ChunkQualityStats,
    chunks: list[Chunk],
    *,
    show_samples: int = 5,
    color: bool | None = None,
) -> str:
    ansi = _Ansi(_use_color(color))
    lines = [
        f"{ansi.bold('chunkdiff chunk')}  {ansi.cyan(spec.label)}",
        f"Docs: {stats.doc_count} | Chunks: {stats.chunk_count} | "
        f"Chars (min/med/p95/max): {stats.min_chars}/{stats.median_chars:.0f}/"
        f"{stats.p95_chars:.0f}/{stats.max_chars}",
        f"Quality: broken_code_blocks={stats.broken_source_code_blocks}/{stats.total_code_blocks} "
        f"(unbalanced_chunks={stats.broken_code_blocks}) | "
        f"mid_sentence_splits={stats.mid_sentence_splits} | "
        f"tiny_chunks={stats.tiny_chunks} | "
        f"overlap_redundancy={stats.overlap_redundancy_ratio * 100:.1f}%",
    ]
    if chunks and show_samples > 0:
        lines.append("")
        lines.append(
            ansi.bold(f"Sample Chunks ({min(show_samples, len(chunks))} of {len(chunks)})")
        )
        rows = [
            [
                c.chunk_id,
                f"{c.start}:{c.end}",
                str(len(c.text)),
                _short(c.text, 60),
            ]
            for c in chunks[:show_samples]
        ]
        lines.extend(
            _render_table(["Chunk ID", "Span", "Chars", "Preview"], rows, right_align={1, 2})
        )
    return "\n".join(lines)


def format_eval_terminal(report: EvalReport, *, color: bool | None = None) -> str:
    ansi = _Ansi(_use_color(color))
    q = report.quality
    lines = [
        f"{ansi.bold('chunkdiff eval')}  {ansi.cyan(report.spec.label)}  "
        f"{ansi.dim(f'(retriever={report.retriever_name}, k={report.k})')}",
        f"Hit@{report.k}: {report.hit_rate_at_k * 100:.1f}% | "
        f"Recall@{report.k}: {report.recall_at_k * 100:.1f}% | "
        f"MRR@{report.k}: {report.mrr_at_k:.4f} | "
        f"NDCG@{report.k}: {report.ndcg_at_k:.4f}",
        f"Chunks: {q.chunk_count} (med {q.median_chars:.0f} chars) | "
        f"broken_code={q.broken_source_code_blocks}/{q.total_code_blocks} "
        f"(unbalanced={q.broken_code_blocks}) | mid_splits={q.mid_sentence_splits}",
        "",
    ]
    if report.by_tag:
        lines.append(ansi.bold("Per-Tag Breakdown"))
        tag_rows = [
            [
                s.tag,
                str(s.query_count),
                f"{s.hit_rate_at_k * 100:.1f}%" if s.query_count > 0 else "-",
                f"{s.recall_at_k * 100:.1f}%" if s.query_count > 0 else "-",
                f"{s.mrr_at_k:.4f}" if s.query_count > 0 else "-",
                f"{s.ndcg_at_k:.4f}" if s.query_count > 0 else "-",
            ]
            for s in report.by_tag
        ]
        lines.extend(
            _render_table(
                [
                    "Tag",
                    "Queries",
                    f"Hit@{report.k}",
                    f"Recall@{report.k}",
                    f"MRR@{report.k}",
                    f"NDCG@{report.k}",
                ],
                tag_rows,
                right_align={1, 2, 3, 4, 5},
            )
        )
        lines.append("")
    rows = [
        [
            _short(item.query, 48),
            "HIT" if item.hit else "MISS",
            str(item.first_relevant_rank) if item.first_relevant_rank is not None else "-",
            f"{item.recall_at_k * 100:.0f}%",
            f"{item.reciprocal_rank:.3f}",
            f"{item.ndcg_at_k:.3f}",
        ]
        for item in report.queries
    ]
    lines.extend(
        _render_table(
            ["Query", "Hit", "Rank", "Recall", "RR", "NDCG"],
            rows,
            right_align={2, 3, 4, 5},
        )
    )
    return "\n".join(lines)


def format_compare_terminal(comp: StrategyComparison, *, color: bool | None = None) -> str:
    ansi = _Ansi(_use_color(color))
    ra, rb = comp.report_a, comp.report_b
    qa, qb = ra.quality, rb.quality
    k = ra.k

    lines = [
        f"{ansi.bold('chunkdiff compare')}  {ansi.cyan(ra.spec.label)}  vs  {ansi.cyan(rb.spec.label)}",
        ansi.dim(
            f"Retriever: {ra.retriever_name} | Top-K: {k} | Queries: {ra.query_count} | Docs: {qa.doc_count}"
        ),
        "",
        ansi.bold("Summary Metrics"),
    ]

    metric_rows = [
        [
            f"Hit@{k}",
            f"{ra.hit_rate_at_k * 100:.1f}%",
            f"{rb.hit_rate_at_k * 100:.1f}%",
            _fmt_delta(comp.delta_hit_rate),
        ],
        [
            f"Recall@{k}",
            f"{ra.recall_at_k * 100:.1f}%",
            f"{rb.recall_at_k * 100:.1f}%",
            _fmt_delta(comp.delta_recall),
        ],
        [
            f"MRR@{k}",
            f"{ra.mrr_at_k:.4f}",
            f"{rb.mrr_at_k:.4f}",
            _fmt_delta(comp.delta_mrr, is_pct=False),
        ],
        [
            f"NDCG@{k}",
            f"{ra.ndcg_at_k:.4f}",
            f"{rb.ndcg_at_k:.4f}",
            _fmt_delta(comp.delta_ndcg, is_pct=False),
        ],
        [
            "Chunks",
            str(qa.chunk_count),
            str(qb.chunk_count),
            f"{qb.chunk_count - qa.chunk_count:+d}",
        ],
        [
            "Broken code blocks",
            f"{qa.broken_source_code_blocks}/{qa.total_code_blocks}",
            f"{qb.broken_source_code_blocks}/{qb.total_code_blocks}",
            f"{qb.broken_source_code_blocks - qa.broken_source_code_blocks:+d}",
        ],
        [
            "Unbalanced fence chunks",
            str(qa.broken_code_blocks),
            str(qb.broken_code_blocks),
            f"{qb.broken_code_blocks - qa.broken_code_blocks:+d}",
        ],
        [
            "Mid-sentence splits",
            str(qa.mid_sentence_splits),
            str(qb.mid_sentence_splits),
            f"{qb.mid_sentence_splits - qa.mid_sentence_splits:+d}",
        ],
    ]
    lines.extend(
        _render_table(
            ["Metric", "A (baseline)", "B (candidate)", "Delta"], metric_rows, right_align={1, 2, 3}
        )
    )

    lines.append("")
    lines.append(
        f"Queries: {ansi.green(f'{comp.improved_queries} improved')} | "
        f"{ansi.red(f'{comp.regressed_queries} regressed')} | "
        f"{comp.unchanged_queries} unchanged"
    )
    if comp.by_tag:
        lines.append("")
        lines.append(ansi.bold("Per-Tag Breakdown"))
        tag_rows = [
            [
                s.tag,
                str(s.query_count),
                f"{s.hit_rate_a * 100:.1f}% -> {s.hit_rate_b * 100:.1f}%"
                if s.query_count > 0
                else "-",
                f"{s.recall_a * 100:.1f}% -> {s.recall_b * 100:.1f}%" if s.query_count > 0 else "-",
                f"{s.mrr_a:.4f} -> {s.mrr_b:.4f}" if s.query_count > 0 else "-",
                _fmt_delta(s.delta_mrr, is_pct=False) if s.query_count > 0 else "-",
            ]
            for s in comp.by_tag
        ]
        lines.extend(
            _render_table(
                [
                    "Tag",
                    "Queries",
                    f"Hit@{k} A -> B",
                    f"Recall@{k} A -> B",
                    f"MRR@{k} A -> B",
                    "Delta MRR",
                ],
                tag_rows,
                right_align={1, 2, 3, 4, 5},
            )
        )
    lines.append("")
    lines.append(ansi.bold("Per-Query Rank Shift"))

    q_rows = [
        [
            _short(pq.query, 46),
            str(pq.rank_a) if pq.rank_a is not None else "MISS",
            str(pq.rank_b) if pq.rank_b is not None else "MISS",
            f"{pq.recall_a * 100:.0f}% -> {pq.recall_b * 100:.0f}%",
            pq.outcome.upper(),
        ]
        for pq in comp.per_query
    ]
    lines.extend(
        _render_table(
            ["Query", "Rank A", "Rank B", "Recall A -> B", "Outcome"], q_rows, right_align={1, 2, 3}
        )
    )
    return "\n".join(lines)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def to_json(data: Any) -> str:
    payload = data.to_dict() if hasattr(data, "to_dict") else data
    return json.dumps(_sanitize_for_json(payload), indent=2)


def render_comparison_html(comp: StrategyComparison) -> str:
    """Render a self-contained dark-mode HTML comparison dashboard."""
    esc = html.escape
    ra, rb = comp.report_a, comp.report_b
    qa, qb = ra.quality, rb.quality
    k = ra.k

    def delta_badge(val: float, invert: bool = False, is_pct: bool = True) -> str:
        good = val < 0 if invert else val > 0
        bad = val > 0 if invert else val < 0
        cls = "ok" if good else ("err" if bad else "neu")
        txt = _fmt_delta(val, is_pct=is_pct)
        return f'<span class="badge {cls}">{esc(txt)}</span>'

    q_rows: list[str] = []
    for pq, qa_res, qb_res in zip(comp.per_query, ra.queries, rb.queries, strict=True):
        cls = {"improved": "ok", "regressed": "err", "unchanged": "neu"}[pq.outcome]
        top_a = qa_res.top_hits[0]["preview"] if qa_res.top_hits else "(no hits)"
        top_b = qb_res.top_hits[0]["preview"] if qb_res.top_hits else "(no hits)"
        q_rows.append(
            f"""
            <tr data-outcome="{esc(pq.outcome)}">
              <td>{esc(pq.query)}</td>
              <td class="num">{pq.rank_a if pq.rank_a is not None else "MISS"}</td>
              <td class="num">{pq.rank_b if pq.rank_b is not None else "MISS"}</td>
              <td class="num">{pq.recall_a * 100:.0f}% &rarr; {pq.recall_b * 100:.0f}%</td>
              <td><span class="badge {cls}">{esc(pq.outcome.upper())}</span></td>
              <td class="preview">{esc(top_a[:110])}</td>
              <td class="preview">{esc(top_b[:110])}</td>
            </tr>
            """
        )

    tag_panel = ""
    if comp.by_tag:
        tag_tr_rows: list[str] = []
        for s in comp.by_tag:
            if s.query_count > 0:
                hit_cell = f"{s.hit_rate_a * 100:.1f}% &rarr; {s.hit_rate_b * 100:.1f}%"
                rec_cell = f"{s.recall_a * 100:.1f}% &rarr; {s.recall_b * 100:.1f}%"
                mrr_cell = (
                    f"{s.mrr_a:.4f} &rarr; {s.mrr_b:.4f} {delta_badge(s.delta_mrr, is_pct=False)}"
                )
            else:
                hit_cell = "-"
                rec_cell = "-"
                mrr_cell = "-"
            tag_tr_rows.append(
                f"""
            <tr>
              <td class="mono">{esc(s.tag)}</td>
              <td class="num">{s.query_count}</td>
              <td class="num">{hit_cell}</td>
              <td class="num">{rec_cell}</td>
              <td class="num">{mrr_cell}</td>
            </tr>
            """
            )
        tag_tr = "".join(tag_tr_rows)
        tag_panel = f"""
  <section class="panel">
    <h2>Per-Tag Breakdown</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Tag</th>
            <th class="num">Queries</th>
            <th class="num">Hit@{k} (A &rarr; B)</th>
            <th class="num">Recall@{k} (A &rarr; B)</th>
            <th class="num">MRR@{k} (A &rarr; B)</th>
          </tr>
        </thead>
        <tbody>
          {tag_tr}
        </tbody>
      </table>
    </div>
  </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>chunkdiff report: {esc(ra.spec.label)} vs {esc(rb.spec.label)}</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
    --ok: #22c55e; --err: #ef4444; --neu: #64748b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 28px; line-height: 1.45; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 22px; }}
  h1 {{ margin: 0; font-size: 1.45rem; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.85rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card, .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .panel {{ margin-bottom: 20px; }}
  .k {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .v {{ font-size: 1.35rem; font-weight: 600; margin-top: 4px; display: flex; align-items: center; gap: 8px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }}
  .badge.ok {{ background: rgba(34,197,94,0.16); color: #86efac; }}
  .badge.err {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .badge.neu {{ background: rgba(148,163,184,0.16); color: #cbd5e1; }}
  .controls {{ display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  select, input {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.88rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; white-space: nowrap; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  td.preview {{ color: var(--muted); max-width: 260px; font-size: 0.8rem; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>chunkdiff comparison</h1>
      <div class="muted mono">A: {esc(ra.spec.label)} vs B: {esc(rb.spec.label)} | retriever={esc(ra.retriever_name)} | k={k}</div>
    </div>
    <div class="muted">{qa.doc_count} docs | {ra.query_count} queries</div>
  </header>

  <section class="cards">
    <div class="card"><div class="k">Recall@{k} (A &rarr; B)</div><div class="v">{ra.recall_at_k * 100:.1f}% &rarr; {rb.recall_at_k * 100:.1f}% {delta_badge(comp.delta_recall)}</div></div>
    <div class="card"><div class="k">MRR@{k} (A &rarr; B)</div><div class="v">{ra.mrr_at_k:.3f} &rarr; {rb.mrr_at_k:.3f} {delta_badge(comp.delta_mrr, is_pct=False)}</div></div>
    <div class="card"><div class="k">NDCG@{k} (A &rarr; B)</div><div class="v">{ra.ndcg_at_k:.3f} &rarr; {rb.ndcg_at_k:.3f} {delta_badge(comp.delta_ndcg, is_pct=False)}</div></div>
    <div class="card"><div class="k">Broken Code Blocks</div><div class="v">{qa.broken_source_code_blocks}/{qa.total_code_blocks} &rarr; {qb.broken_source_code_blocks}/{qb.total_code_blocks}</div></div>
    <div class="card"><div class="k">Query Outcomes</div><div class="v"><span class="badge ok">+{comp.improved_queries}</span><span class="badge err">-{comp.regressed_queries}</span><span class="badge neu">={comp.unchanged_queries}</span></div></div>
  </section>{tag_panel}

  <section class="panel">
    <h2>Per-Query Rank Shift</h2>
    <div class="controls">
      <input id="qSearch" type="text" placeholder="Filter queries..." />
      <select id="outcomeFilter">
        <option value="all">All outcomes</option>
        <option value="improved">Improved</option>
        <option value="regressed">Regressed</option>
        <option value="unchanged">Unchanged</option>
      </select>
    </div>
    <div class="table-wrap">
      <table id="diffTable">
        <thead>
          <tr>
            <th>Query</th>
            <th class="num">Rank A</th>
            <th class="num">Rank B</th>
            <th class="num">Recall</th>
            <th>Outcome</th>
            <th>Top Hit (A)</th>
            <th>Top Hit (B)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(q_rows)}
        </tbody>
      </table>
    </div>
  </section>
</div>
<script>
  const qSearch = document.getElementById('qSearch');
  const outcomeFilter = document.getElementById('outcomeFilter');
  const rows = Array.from(document.querySelectorAll('#diffTable tbody tr'));
  function filterRows() {{
    const q = qSearch.value.toLowerCase();
    const oc = outcomeFilter.value;
    for (const r of rows) {{
      const matchQ = !q || r.cells[0].textContent.toLowerCase().includes(q);
      const matchO = oc === 'all' || r.dataset.outcome === oc;
      r.style.display = (matchQ && matchO) ? '' : 'none';
    }}
  }}
  qSearch.addEventListener('input', filterRows);
  outcomeFilter.addEventListener('change', filterRows);
</script>
</body>
</html>
"""
