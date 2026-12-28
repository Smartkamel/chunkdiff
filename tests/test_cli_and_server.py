"""End-to-end tests for CLI commands, HTML report validity, and the local HTTP studio."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from chunkdiff.cli import main
from chunkdiff.server import create_server


class _TagChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.void = {"meta", "input", "br", "hr", "img", "link"}
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.void:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.void:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"Unexpected </{tag}>")
        else:
            self.stack.pop()


def _strict_json(text: str) -> dict:
    def _reject(val: str) -> None:
        raise ValueError(f"Invalid JSON constant: {val}")

    return json.loads(text, parse_constant=_reject)


def test_cli_demo_terminal_json_and_valid_html(tmp_path: Path, capsys) -> None:
    html_file = tmp_path / "diff.html"
    assert main(["demo", "--no-color", "--html", str(html_file)]) == 0
    out = capsys.readouterr().out
    assert "chunkdiff compare" in out
    assert "Summary Metrics" in out
    assert "Per-Tag Breakdown" in out
    assert "untagged" in out
    assert "4/5" in out
    assert "0/5" in out

    html_text = html_file.read_text(encoding="utf-8")
    assert "{{" not in html_text and "}}" not in html_text
    assert "Per-Tag Breakdown" in html_text
    assert ">untagged<" in html_text
    checker = _TagChecker()
    checker.feed(html_text)
    assert not checker.errors
    assert not checker.stack

    assert main(["demo", "--json"]) == 0
    parsed = _strict_json(capsys.readouterr().out)
    assert parsed["report_a"]["query_count"] == 8
    assert parsed["report_b"]["quality"]["broken_code_blocks"] == 0
    assert parsed["report_b"]["quality"]["total_code_blocks"] == 5
    assert parsed["report_b"]["quality"]["broken_source_code_blocks"] == 0
    assert [s["tag"] for s in parsed["by_tag"]] == ["code", "prose", "untagged"]
    assert parsed["by_tag"][-1]["query_count"] == 0


def test_cli_chunk_eval_compare_and_ci_gates(tmp_path: Path, capsys) -> None:
    docs = tmp_path / "docs.json"
    docs.write_text(
        json.dumps(
            [
                {"id": "doc1", "text": "# Intro\nPython asyncio timeout cancels stalled calls."},
                {"id": "doc2", "text": "# DB\nSQLite WAL mode enables concurrent readers."},
            ]
        ),
        encoding="utf-8",
    )
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps(
            [
                {"query": "SQLite WAL concurrent", "relevant_docs": ["doc2"]},
                {"query": "missing_unrelated_xyz", "relevant_docs": ["doc1"]},
            ]
        ),
        encoding="utf-8",
    )

    assert main(["chunk", str(docs), "--strategy", "markdown", "--no-color"]) == 0
    assert "chunkdiff chunk" in capsys.readouterr().out

    # MRR is 0.5 -> threshold 0.4 passes, threshold 0.9 fails with exit code 1
    assert (
        main(
            ["eval", str(docs), "--queries", str(queries), "--fail-under-mrr", "0.4", "--no-color"]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert (
        main(
            ["eval", str(docs), "--queries", str(queries), "--fail-under-mrr", "0.9", "--no-color"]
        )
        == 1
    )
    _ = capsys.readouterr()

    assert (
        main(
            [
                "compare",
                str(docs),
                "--queries",
                str(queries),
                "--a",
                "fixed:100:0",
                "--b",
                "markdown:200:20",
                "--fail-on-regression",
                "--no-color",
            ]
        )
        == 0
    )
    assert "chunkdiff compare" in capsys.readouterr().out

    # Missing file returns exit code 2
    assert main(["chunk", str(tmp_path / "does_not_exist.md")]) == 2
    assert "error:" in capsys.readouterr().err


def test_local_http_studio_endpoints() -> None:
    server = create_server(port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "chunkdiff studio" in html_body

        with urllib.request.urlopen(f"{base}/api/corpus") as resp:
            assert resp.status == 200
            corpus_info = json.loads(resp.read().decode("utf-8"))
            assert corpus_info["doc_count"] == 6

        req_data = json.dumps(
            {
                "query": "GradScaler float16 clip gradients",
                "retriever": "hybrid",
                "k": 3,
                "a": {"strategy": "fixed", "chunk_size": 200, "overlap": 0},
                "b": {"strategy": "markdown", "chunk_size": 420, "overlap": 60},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/compare", data=req_data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            result = json.loads(resp.read().decode("utf-8"))
            assert len(result["a"]["hits"]) > 0
            assert len(result["b"]["hits"]) > 0
            assert result["b"]["stats"]["broken_code_blocks"] == 0
            assert result["b"]["stats"]["total_code_blocks"] == 5
            assert result["b"]["stats"]["broken_source_code_blocks"] == 0

        # Invalid overlap >= chunk_size returns HTTP 400
        bad_data = json.dumps(
            {
                "query": "test",
                "a": {"strategy": "fixed", "chunk_size": 100, "overlap": 100},
                "b": {"strategy": "markdown", "chunk_size": 200, "overlap": 20},
            }
        ).encode("utf-8")
        bad_req = urllib.request.Request(
            f"{base}/api/compare", data=bad_data, headers={"Content-Type": "application/json"}
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTP 400 for invalid overlap")
        except urllib.error.HTTPError as err:
            assert err.code == 400
            assert "error" in json.loads(err.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
