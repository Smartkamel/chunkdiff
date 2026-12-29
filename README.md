# chunkdiff

[![CI](https://github.com/Smartkamel/chunkdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/Smartkamel/chunkdiff/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/chunkdiff.svg)](https://pypi.org/project/chunkdiff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Zero-dependency RAG chunking and retrieval debugger with CLI evaluation, CI regression gates, and an interactive local web UI.

Project page and sample report: [monoguild.com/work/chunkdiff](https://monoguild.com/work/chunkdiff/)

![chunkdiff studio live comparison](assets/chunkdiff-demo.gif)

<details>
<summary>High-resolution screenshot of chunkdiff studio</summary>

![chunkdiff studio screenshot](assets/studio-preview.png)

</details>

## Why chunkdiff?

Most RAG failures start before the LLM ever runs: a naive splitter slices a code block in half, detaches a heading from its paragraph, or buries the exact answer chunk below Top-K.

`chunkdiff` lets you measure and diff chunking strategies side-by-side on your own docs in under a second on CPU with zero mandatory dependencies:

- **4 offset-exact chunkers** (`fixed`, `sentence`, `recursive`, `markdown`) that preserve exact `[start, end)` character spans and detect broken fenced code blocks and mid-sentence splits.
- **Built-in pure-Python retrievers** (`bm25`, `tfidf`, and `hybrid` Reciprocal Rank Fusion), plus optional dense retrieval via `sentence-transformers` (`--retriever st:BAAI/bge-small-en-v1.5`).
- **Standard IR metrics and per-query rank shifts**: Hit@K, Recall@K (doc and answer-substring level), MRR@K, and exact binary NDCG@K.
- **CI regression gates**: `--fail-under-mrr`, `--fail-under-recall`, and `--fail-on-regression`.
- **Interactive local web studio (`chunkdiff serve`)**: tweak Strategy A vs Strategy B and query your corpus live in the browser with highlighted matched terms.

## Installation

Pure Python 3.10+, zero required dependencies:

```bash
pip install chunkdiff
```

Optional dense embedding support with `sentence-transformers`:

```bash
pip install "chunkdiff[st]"
```

## Quick start

Run the built-in comparison demo immediately:

```bash
chunkdiff demo
```

Example output:

```text
chunkdiff compare  fixed:200:0  vs  markdown:420:60
Retriever: hybrid | Top-K: 3 | Queries: 8 | Docs: 6

Summary Metrics
Metric                   A (baseline)  B (candidate)    Delta
-----------------------  ------------  -------------  -------
Hit@3                           87.5%         100.0%   +12.5%
Recall@3                        81.2%         100.0%   +18.8%
MRR@3                          0.6458         0.8750  +0.2292
NDCG@3                         0.6938         0.9077  +0.2139
Chunks                             29             22       -7
Broken code blocks                4/5            0/5       -4
Unbalanced fence chunks             8              0       -8
Mid-sentence splits                25              0      -25

Queries: 4 improved | 0 regressed | 4 unchanged

Per-Tag Breakdown
Tag    Queries      Hit@3 A -> B   Recall@3 A -> B      MRR@3 A -> B  Delta MRR
-----  -------  ----------------  ----------------  ----------------  ---------
code         5   80.0% -> 100.0%   70.0% -> 100.0%  0.5333 -> 0.8000    +0.2667
prose        3  100.0% -> 100.0%  100.0% -> 100.0%  0.8333 -> 1.0000    +0.1667

Per-Query Rank Shift
Query                                           Rank A  Rank B  Recall A -> B  Outcome
----------------------------------------------  ------  ------  -------------  ---------
how to clip gradients with GradScaler in fl...       3       2   100% -> 100%  IMPROVED
why does dividing by 1e-9 in float16 poolin...       1       1   100% -> 100%  UNCHANGED
what scaling formula does use_rslora use in...       1       1   100% -> 100%  UNCHANGED
SQLite pragmas to enable WAL mode and avoid...    MISS       2     0% -> 100%  IMPROVED
multi-stage Dockerfile copy venv to slim ru...       3       1    50% -> 100%  IMPROVED
use asyncio.timeout with TaskGroup in Pytho...       1       1   100% -> 100%  UNCHANGED
Cache-Control header for mutable JSON API w...       1       1   100% -> 100%  UNCHANGED
how to truncate growing sqlite wal file              2       1   100% -> 100%  IMPROVED
```

## CLI usage

```bash
# Launch the interactive local web UI (defaults to built-in demo corpus)
chunkdiff serve
chunkdiff serve --docs ./docs --port 8765

# Inspect chunk size distribution and split quality
chunkdiff chunk ./docs --strategy markdown --size 420 --overlap 60

# Compare two strategies and export a standalone HTML report
chunkdiff compare ./docs --queries ./eval.json \
  --a fixed:250:0 --b markdown:450:60 --retriever hybrid --k 5 --html report.html

# Fail CI if MRR@5 drops below 0.80 or candidate regresses vs baseline
chunkdiff eval ./docs --queries ./eval.json --spec markdown:450:60 --fail-under-mrr 0.80
chunkdiff compare ./docs --queries ./eval.json --a fixed:250:0 --b markdown:450:60 --fail-on-regression
```

## Evaluation queries format (`.json` or `.jsonl`)

```json
[
  {
    "query": "how to enable SQLite WAL mode",
    "relevant_docs": ["sqlite-wal-concurrency.md"],
    "relevant_substrings": ["PRAGMA journal_mode = WAL"],
    "tags": ["code", "sqlite"]
  }
]
```

Optional `tags` (or singular `tag`) enable per slice Hit@K, Recall@K, MRR@K, and NDCG@K reporting. When any query in an eval set has tags, an explicit `untagged` row is always printed at the bottom (even when its count is `0`) so zero untagged queries cannot be confused with skipped checks.

## GitHub Action

Gate pull requests against retrieval quality drops in GitHub Actions with zero external API keys:

```yaml
- uses: Smartkamel/chunkdiff@v0.2.1
  with:
    mode: compare
    docs: ./docs
    queries: ./eval.json
    a: fixed:250:0
    b: markdown:450:60
    retriever: hybrid
    k: "5"
    fail-on-regression: "true"
    html-out: ./chunkdiff-report.html
```

You can also use `mode: eval` with `fail-under-mrr` or `fail-under-recall`, or `mode: demo` to test on the built in corpus.

## Python API

```python
from chunkdiff import ChunkSpec, compare_strategies, load_documents, load_queries

docs = load_documents("./docs")
queries = load_queries("./eval.json")
comp = compare_strategies(
    docs,
    queries,
    ChunkSpec("fixed", 250, 0),
    ChunkSpec("markdown", 450, 60),
    retriever_name="hybrid",
    k=5,
)
print(f"Recall delta: {comp.delta_recall:+.1%}, MRR delta: {comp.delta_mrr:+.4f}")
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT
