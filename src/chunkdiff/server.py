"""Zero-dependency local HTTP studio for interactive RAG chunking and retrieval diffing."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .chunkers import ChunkSpec, Document, analyze_chunks, chunk_documents
from .demo import get_demo_data
from .retrievers import build_retriever

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>chunkdiff studio</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --panel2: #0f172a; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
  .wrap { max-width: 1320px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }
  h1 { margin: 0; font-size: 1.35rem; }
  .muted { color: var(--muted); font-size: 0.88rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
  label { font-size: 0.8rem; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  input, select, textarea, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 10px; font-size: 0.88rem; font-family: inherit;
  }
  button { background: #0284c7; border-color: #0284c7; color: #fff; font-weight: 600; cursor: pointer; }
  button:hover { background: #0369a1; }
  textarea { width: 100%; min-height: 110px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem; }
  .stats { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.84rem; margin-bottom: 10px; }
  .hit { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; }
  .hit-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.82rem; margin-bottom: 6px; }
  .hit-body { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; white-space: pre-wrap; color: #cbd5e1; max-height: 170px; overflow-y: auto; }
  .badge { padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }
  .ok { background: rgba(34,197,94,0.16); color: #86efac; }
  .warn { background: rgba(245,158,11,0.18); color: #fcd34d; }
  .err { background: rgba(239,68,68,0.18); color: #fca5a5; }
  .neu { background: rgba(148,163,184,0.16); color: #cbd5e1; }
  mark { background: rgba(56,189,248,0.28); color: #e0f2fe; border-radius: 3px; padding: 0 2px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>chunkdiff studio</h1>
      <div class="muted">Compare RAG chunking strategies and Top-K retrieval side-by-side in real time</div>
    </div>
    <div id="corpusInfo" class="muted">Loading corpus...</div>
  </header>

  <section class="panel">
    <div class="row">
      <label style="flex:1; min-width:260px;">Query
        <input id="queryInput" type="text" value="how to clip gradients with GradScaler in float16 autocast" />
      </label>
      <label>Retriever
        <select id="retriever">
          <option value="bm25">BM25</option>
          <option value="tfidf">TF-IDF</option>
          <option value="hybrid" selected>Hybrid (RRF)</option>
        </select>
      </label>
      <label>Top-K
        <input id="topK" type="number" value="4" min="1" max="20" style="width:70px;" />
      </label>
      <label>&nbsp;
        <button id="runBtn" type="button">Compare</button>
      </label>
    </div>
    <details>
      <summary class="muted" style="cursor:pointer;">Optional: test on custom pasted document instead of loaded corpus</summary>
      <div style="margin-top:8px;">
        <textarea id="customDoc" placeholder="Leave empty to search the loaded corpus, or paste any Markdown/text document here..."></textarea>
      </div>
    </details>
  </section>

  <div class="grid">
    <section class="panel">
      <div class="row">
        <strong>Strategy A (Baseline)</strong>
        <select id="stratA"><option value="fixed" selected>fixed</option><option value="sentence">sentence</option><option value="recursive">recursive</option><option value="markdown">markdown</option></select>
        <input id="sizeA" type="number" value="200" min="40" max="4000" style="width:82px;" title="Chunk size" />
        <input id="ovA" type="number" value="0" min="0" max="1000" style="width:72px;" title="Overlap" />
      </div>
      <div id="statsA" class="stats muted"></div>
      <div id="hitsA"></div>
    </section>

    <section class="panel">
      <div class="row">
        <strong>Strategy B (Candidate)</strong>
        <select id="stratB"><option value="fixed">fixed</option><option value="sentence">sentence</option><option value="recursive">recursive</option><option value="markdown" selected>markdown</option></select>
        <input id="sizeB" type="number" value="420" min="40" max="4000" style="width:82px;" title="Chunk size" />
        <input id="ovB" type="number" value="60" min="0" max="1000" style="width:72px;" title="Overlap" />
      </div>
      <div id="statsB" class="stats muted"></div>
      <div id="hitsB"></div>
    </section>
  </div>
</div>
<script>
  function escHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function highlight(text, terms) {
    let out = escHtml(text);
    for (const t of terms || []) {
      if (!t || t.length < 2) continue;
      const re = new RegExp('(' + t.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&') + ')', 'gi');
      out = out.replace(re, '<mark>$1</mark>');
    }
    return out;
  }
  function renderSide(statsEl, hitsEl, side) {
    const st = side.stats;
    const codeCls = (st.broken_source_code_blocks > 0 || st.broken_code_blocks > 0) ? 'err' : 'ok';
    statsEl.innerHTML = `
      <span>Chunks: <b>${st.chunk_count}</b></span>
      <span>Med chars: <b>${Math.round(st.median_chars)}</b></span>
      <span class="badge ${codeCls}">broken code: ${st.broken_source_code_blocks}/${st.total_code_blocks} (${st.broken_code_blocks} chunks)</span>
      <span class="badge neu">mid splits: ${st.mid_sentence_splits}</span>
    `;
    if (!side.hits.length) {
      hitsEl.innerHTML = '<div class="muted">No matching chunks found.</div>';
      return;
    }
    hitsEl.innerHTML = side.hits.map(h => `
      <div class="hit">
        <div class="hit-head">
          <span><b>#${h.rank}</b> ${escHtml(h.chunk_id)} <span class="muted">[${h.start}:${h.end}]</span></span>
          <span class="badge ok">score ${h.score.toFixed(4)}</span>
        </div>
        <div class="hit-body">${highlight(h.text, h.matched_terms)}</div>
      </div>
    `).join('');
  }
  async function runCompare() {
    const payload = {
      query: document.getElementById('queryInput').value,
      retriever: document.getElementById('retriever').value,
      k: Number(document.getElementById('topK').value) || 4,
      custom_text: document.getElementById('customDoc').value,
      a: { strategy: document.getElementById('stratA').value, chunk_size: Number(document.getElementById('sizeA').value), overlap: Number(document.getElementById('ovA').value) },
      b: { strategy: document.getElementById('stratB').value, chunk_size: Number(document.getElementById('sizeB').value), overlap: Number(document.getElementById('ovB').value) }
    };
    const res = await fetch('/api/compare', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok) { alert(data.error || 'Request failed'); return; }
    renderSide(document.getElementById('statsA'), document.getElementById('hitsA'), data.a);
    renderSide(document.getElementById('statsB'), document.getElementById('hitsB'), data.b);
  }
  async function init() {
    const res = await fetch('/api/corpus');
    const info = await res.json();
    document.getElementById('corpusInfo').textContent = `${info.doc_count} docs loaded (${info.doc_ids.slice(0, 4).join(', ')}${info.doc_count > 4 ? '...' : ''})`;
    await runCompare();
  }
  document.getElementById('runBtn').addEventListener('click', runCompare);
  document.getElementById('queryInput').addEventListener('keydown', e => { if (e.key === 'Enter') runCompare(); });
  init();
</script>
</body>
</html>
"""


def _run_side(
    docs: list[Document],
    spec: ChunkSpec,
    query: str,
    retriever_name: str,
    k: int,
) -> dict[str, Any]:
    chunks = chunk_documents(docs, spec)
    stats = analyze_chunks(docs, chunks, spec)
    ret = build_retriever(retriever_name)
    ret.index(chunks)
    hits = ret.search(query, k=k)
    return {
        "spec": {"strategy": spec.strategy, "chunk_size": spec.chunk_size, "overlap": spec.overlap},
        "stats": {
            "chunk_count": stats.chunk_count,
            "median_chars": stats.median_chars,
            "broken_code_blocks": stats.broken_code_blocks,
            "total_code_blocks": stats.total_code_blocks,
            "broken_source_code_blocks": stats.broken_source_code_blocks,
            "mid_sentence_splits": stats.mid_sentence_splits,
            "tiny_chunks": stats.tiny_chunks,
        },
        "hits": [
            {
                "rank": h.rank,
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "start": h.chunk.start,
                "end": h.chunk.end,
                "score": h.score,
                "matched_terms": list(h.matched_terms),
                "text": h.chunk.text,
            }
            for h in hits
        ],
    }


def create_server(
    docs: list[Document] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer hosting the chunkdiff studio."""
    corpus = docs if docs is not None else get_demo_data()[0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                raw = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/corpus":
                self._send_json(
                    {
                        "doc_count": len(corpus),
                        "doc_ids": [d.doc_id for d in corpus],
                    }
                )
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/compare":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 5_000_000:
                    raise ValueError("Request payload exceeds 5 MB limit.")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                custom_text = str(body.get("custom_text") or "").strip()
                active_docs = (
                    [Document(doc_id="custom.md", text=custom_text)] if custom_text else corpus
                )
                query = str(body.get("query") or "")
                retriever_name = str(body.get("retriever") or "bm25")
                k = max(1, min(50, int(body.get("k") or 5)))

                spec_a = ChunkSpec(
                    strategy=str(body["a"]["strategy"]),
                    chunk_size=int(body["a"]["chunk_size"]),
                    overlap=int(body["a"]["overlap"]),
                )
                spec_b = ChunkSpec(
                    strategy=str(body["b"]["strategy"]),
                    chunk_size=int(body["b"]["chunk_size"]),
                    overlap=int(body["b"]["overlap"]),
                )
                self._send_json(
                    {
                        "a": _run_side(active_docs, spec_a, query, retriever_name, k),
                        "b": _run_side(active_docs, spec_b, query, retriever_name, k),
                    }
                )
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def serve_studio(
    docs: list[Document] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local chunkdiff web studio and block until interrupted."""
    server = create_server(docs, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"chunkdiff studio running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
