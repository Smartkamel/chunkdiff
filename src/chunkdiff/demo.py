"""Built-in realistic technical documentation corpus and query set for instant demos."""

from __future__ import annotations

from .chunkers import Document
from .evaluator import EvalQuery

DEMO_DOCUMENTS: list[Document] = [
    Document(
        doc_id="pytorch-mixed-precision.md",
        text="""# PyTorch Mixed Precision Training

Automatic Mixed Precision (AMP) speeds up matrix multiplications by running eligible ops in `float16` or `bfloat16` while keeping reductions and master weights in `float32`.

## Preventing float16 Underflow with GradScaler

Because `float16` has a narrow dynamic range (minimum positive normal ~6.1e-5, maximum 65504), small gradients underflow to zero without loss scaling. Use `torch.amp.GradScaler` whenever training in `float16`:

```python
scaler = torch.amp.GradScaler("cuda")
for x, y in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss = loss_fn(model(x), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

Note that `bfloat16` shares the 8-bit exponent of `float32`, so `GradScaler` is not required for `bfloat16`.

## Safe Reductions and Pooling

Summing long sequences or dividing by clamped masks (`1e-9`) in `float16` can overflow `1 / 1e-9` to `inf` during backward, turning masked zeros into `NaN`. Always cast masks and accumulators to `float32` before reductions.
""",
    ),
    Document(
        doc_id="lora-peft-guide.md",
        text="""# LoRA and PEFT Fine-Tuning Notes

Low-Rank Adaptation freezes the pretrained weight matrix `W` and injects trainable rank-`r` factors `A` and `B`, adding `scaling * (B @ A)` to the layer output.

## Rank Scaling and rsLoRA

Standard LoRA sets `scaling = lora_alpha / r`. At higher ranks (`r >= 64`), dividing by `r` shrinks updates too aggressively. Enabling rank-stabilized LoRA (`use_rslora=True`) changes the scaling factor to `lora_alpha / sqrt(r)`:

```python
from peft import LoraConfig

config = LoraConfig(
    r=64,
    lora_alpha=32,
    use_rslora=True,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
```

## Diagnosing Adapter Health

Inspect saved `adapter_model.safetensors` files before merging. Common issues include rank collapse (effective rank much smaller than configured `r`), untrained zero `lora_B` layers, and `float16` merge overflow when large alpha scaling pushes delta magnitudes past 65504.
""",
    ),
    Document(
        doc_id="sqlite-wal-concurrency.md",
        text="""# SQLite WAL Mode for Concurrent Web Backends

By default SQLite uses a rollback journal that blocks readers while a writer holds an exclusive lock. Switching to Write-Ahead Logging (`WAL`) allows concurrent readers alongside a single writer.

## Recommended Pragmas on Connection Startup

Configure these pragmas immediately after opening a connection to prevent `SQLITE_BUSY` errors under bursty traffic:

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;
```

## Checkpoint Growth Control

Long-running read transactions prevent WAL autocheckpointing, which can let the `-wal` file grow unbounded. Keep read transactions short and run `PRAGMA wal_checkpoint(TRUNCATE)` during low-traffic maintenance windows.
""",
    ),
    Document(
        doc_id="docker-multistage-python.md",
        text="""# Slim Multi-Stage Docker Builds for Python Services

Shipping build toolchains (`gcc`, `rustc`, `pip` cache) inside production images bloats containers past 1 GB and widens the CVE attack surface.

## Two-Stage Wheel Builder Pattern

Build wheels in a dedicated builder stage, then copy only the compiled virtual environment into a slim runtime image:

```dockerfile
FROM python:3.12-slim AS builder
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir .

FROM python:3.12-slim AS runtime
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
USER 10001
ENTRYPOINT ["my-service"]
```

Always set a non-root `USER` in the final stage and pin base image digests for reproducible deploys.
""",
    ),
    Document(
        doc_id="python-asyncio-timeouts.md",
        text="""# Structured Concurrency and Timeouts in Python asyncio

Starting with Python 3.11, `asyncio.TaskGroup` and `asyncio.timeout` replace ad-hoc `asyncio.gather` and `asyncio.wait_for` patterns with structured error propagation.

## Cancelling Stalled Requests Cleanly

Wrap outbound HTTP or RPC calls in `async with asyncio.timeout(seconds)` so inner tasks receive `CancelledError` cleanly without leaking sockets:

```python
import asyncio

async def fetch_all(urls, client):
    async with asyncio.timeout(5.0):
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(client.get(u)) for u in urls]
    return [t.result() for t in tasks]
```

Never swallow `asyncio.CancelledError` in a bare `except BaseException:` block; re-raise it so structured cancellation propagates up the task tree.
""",
    ),
    Document(
        doc_id="http-caching-headers.md",
        text="""# HTTP Caching with ETag and Cache-Control

Effective HTTP caching reduces origin load and p95 latency without serving stale data to browsers or CDN edges.

## Immutable Assets vs Revalidated JSON APIs

For content-hashed static bundles (`app.9f3a2c.js`), set `Cache-Control: public, max-age=31536000, immutable` so browsers skip conditional revalidation completely.

For mutable JSON endpoints, return `Cache-Control: private, max-age=0, must-revalidate` paired with a strong `ETag` header. Clients send `If-None-Match` on repeat requests and receive a lightweight `304 Not Modified` response when content has not changed.
""",
    ),
]

DEMO_QUERIES: list[EvalQuery] = [
    EvalQuery(
        query="how to clip gradients with GradScaler in float16 autocast",
        relevant_docs=("pytorch-mixed-precision.md",),
        relevant_substrings=("scaler.unscale_(optimizer)", "clip_grad_norm_"),
        tags=("code",),
    ),
    EvalQuery(
        query="why does dividing by 1e-9 in float16 pooling cause NaN gradients",
        relevant_docs=("pytorch-mixed-precision.md",),
        relevant_substrings=("1 / 1e-9", "NaN"),
        tags=("prose",),
    ),
    EvalQuery(
        query="what scaling formula does use_rslora use in PEFT LoraConfig",
        relevant_docs=("lora-peft-guide.md",),
        relevant_substrings=("lora_alpha / sqrt(r)", "use_rslora=True"),
        tags=("code",),
    ),
    EvalQuery(
        query="SQLite pragmas to enable WAL mode and avoid SQLITE_BUSY",
        relevant_docs=("sqlite-wal-concurrency.md",),
        relevant_substrings=("PRAGMA journal_mode = WAL", "busy_timeout = 5000"),
        tags=("code",),
    ),
    EvalQuery(
        query="multi-stage Dockerfile copy venv to slim runtime image",
        relevant_docs=("docker-multistage-python.md",),
        relevant_substrings=("COPY --from=builder /opt/venv /opt/venv", "USER 10001"),
        tags=("code",),
    ),
    EvalQuery(
        query="use asyncio.timeout with TaskGroup in Python 3.11",
        relevant_docs=("python-asyncio-timeouts.md",),
        relevant_substrings=("asyncio.timeout(5.0)", "asyncio.TaskGroup"),
        tags=("code",),
    ),
    EvalQuery(
        query="Cache-Control header for mutable JSON API with ETag and 304",
        relevant_docs=("http-caching-headers.md",),
        relevant_substrings=("If-None-Match", "304 Not Modified"),
        tags=("prose",),
    ),
    EvalQuery(
        query="how to truncate growing sqlite wal file",
        relevant_docs=("sqlite-wal-concurrency.md",),
        relevant_substrings=("wal_checkpoint(TRUNCATE)",),
        tags=("prose",),
    ),
]


def get_demo_data() -> tuple[list[Document], list[EvalQuery]]:
    """Return copies of the built-in demo corpus and evaluation queries."""
    return list(DEMO_DOCUMENTS), list(DEMO_QUERIES)
