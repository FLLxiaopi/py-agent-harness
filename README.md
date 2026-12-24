# py-agent-harness

**English | [简体中文](README.zh-CN.md)**

**Minimal, zero-dependency Python AsyncIO Agent Harness primitives for production reliability.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Core Deps: Zero](https://img.shields.io/badge/core%20deps-0%20(stdlib%20only)-brightgreen.svg)](#quickstart-zero-api-keys)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`py-agent-harness` distills production-critical AI Agent runtime primitives into clean, standard-library Python `asyncio` — runnable in 3 seconds with zero external SDKs and zero API keys, and ready to connect to DeepSeek, Ollama, vLLM, or OpenAI via its built-in OpenAI-compatible adapter:

1. **`LazyMCPBroker`** — Real JSON-RPC 2.0 over stdio MCP gateway exposing **4 meta-tools** (`broker_list_servers`, `broker_list_tools`, `broker_call_tool`, `broker_stop_server`), backed by an **atomic disk schema cache** and **in-flight-aware idle TTL reaping**.
2. **`AsyncSingleflight`** — Cancellation-safe concurrent call deduplicator with waiter reference counting: prevents cold-start thundering herds without letting a single cancelled caller cascade-kill peer waiters.
3. **`BoundedAgentLoop`** — Deterministic ReAct execution loop with hard budgets (`max_steps`, `total_timeout_s`, `step_timeout_s`, `max_same_error`), `asyncio.Semaphore` tool concurrency caps, structured `ToolObservation` isolation, composable **Policy / HITL approval hooks**, and per-step latency/token tracing.
4. **`PrefixCacheContextAssembler`** — Token-budget context packer that keeps `messages[0]` byte-for-byte immutable for LLM KV Prefix Cache hits while pruning history oldest-first without ever splitting `assistant(tool_calls) + tool*` atomic turns.
5. **`OpenAICompatClient`** — Zero-dep `/v1/chat/completions` adapter (uses `httpx.AsyncClient` when installed, transparently falls back to `asyncio.to_thread` + `urllib`) handling strict `tool_calls` wire serialization, malformed JSON argument recovery, and `429`/`5xx` exponential backoff for **DeepSeek / Ollama / vLLM / OpenAI**.

---

## Why This Exists (3 Production Failure Modes Solved)

| Production Failure Mode | Naive Agent Implementation | `py-agent-harness` Solution |
|---|---|---|
| **MCP Schema Bloat & Zombie Processes** | Eagerly mounts 50–100+ tool schemas into every prompt and keeps idle stdio child processes alive indefinitely. | **4-Meta-Tool Lazy Gateway** + atomic `.tmp`→`os.replace` `tool-cache.json` (0 child processes on cold discovery) + in-flight-aware `idle_ttl_s` auto-reaping + process-tree cleanup (`tini` in Docker). |
| **Cold-Start Thundering Herd & Cancellation Cascades** | 50 concurrent requests spawn 50 duplicate MCP subprocesses; or naive `Future` sharing lets 1 client disconnect cancel the shared task for all 49 peers. | **`AsyncSingleflight`** spawns exactly **1** task per key, shields waiters via `asyncio.shield` + synchronous refcount cleanup, and cancels the underlying task **only when all waiters cancel** (errors never cached). |
| **Runaway ReAct Loops, Context Corruption & Risky Writes** | Unbounded `while True` loops burn tokens on broken tools; raw tracebacks flood context; truncating history leaves orphaned `tool` messages causing HTTP 400s. | **`BoundedAgentLoop`** enforces hard step/time/concurrency/error-signature circuit breakers, truncates oversized outputs, gates mutating calls via **`HITLApprovalHook`**, and pairs with **`PrefixCacheContextAssembler`** for atomic turn pruning. |

---

## Architecture

```text
User / FastAPI SSE (generation_id guard + request.is_disconnected())
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  BoundedAgentLoop                                                    │
│  • Hard Budgets: max_steps / total_timeout_s / step_timeout_s        │
│  • Circuit Breaker: max_same_error -> LoopStatus.STUCK_ERROR         │
│  • Fan-out Cap: asyncio.Semaphore(max_tool_concurrency)              │
│  • Observability: StepTrace (latency_ms, tokens, ToolObservation)    │
└───────────┬──────────────────────────────────┬───────────────────────┘
            │                                  │
            ▼                                  ▼
┌────────────────────────────┐   ┌─────────────────────────────────────┐
│ PrefixCacheContextAssembler│   │ PreToolHook Pipeline                │
│ • Byte-immutable messages[0]   │ • PolicyGuardHook (deny/allow/args) │
│ • Atomic (assistant+tool*) │   │ • HITLApprovalHook (human sign-off) │
└────────────────────────────┘   └─────────────────┬───────────────────┘
                                                   │
                                                   ▼
                                 ┌─────────────────────────────────────┐
                                 │ LazyMCPBroker (4 Meta-Tools)        │
                                 │ • Cold discovery -> tool-cache.json │
                                 │ • Cold start -> AsyncSingleflight   │
                                 │ • In-flight counter + idle_ttl reap │
                                 └─────────────────┬───────────────────┘
                                                   │ JSON-RPC 2.0 / stdio
                                                   ▼
                                 ┌─────────────────────────────────────┐
                                 │ Child MCP Server Process(es)        │
                                 │ (1 process per active server key)   │
                                 └─────────────────────────────────────┘
```

---

## Reproducible Local Benchmarks

Measured locally on Python 3.13 (`Windows 11`, zero external dependencies) via `python -m examples.benchmark`:

| Benchmark Scenario | Baseline / Naive | `py-agent-harness` | Verified Result |
|---|---:|---:|---|
| **Upfront Tool Schema Overhead** (8 MCP servers × 8 tools = 64 tools) | `6,881 tokens` | `231 tokens` (4 meta-tools) | **-96.6% upfront context tokens** |
| **Cold-Start Concurrency** (50 concurrent callers, 120ms startup MCP server) | 50 subprocesses | **1 subprocess** (`49 deduped`) | **Wall 174.7ms · P95 174.2ms · 1 PID** |
| **Repeating Tool Failure** (`max_steps=10`, `max_same_error=2`) | 10 LLM turns wasted | Halts deterministically at **step 2** | **`STUCK_ERROR` · 8 LLM calls saved** |

Reproduce these exact numbers on your own machine in <1 second:

```bash
PYTHONPATH=src python -m examples.benchmark
```

---

## Quickstart (Zero API Keys)

Requires **Python 3.11+**. Core modules and tests require **zero third-party installs**.

```bash
# 1. Run full unit + real stdio MCP + local HTTP OpenAI-compat test suite (27 tests)
PYTHONPATH=src python -W always -m unittest discover -s tests -v

# 2. Run end-to-end demo (Lazy MCP cold cache, Singleflight spawn, Idle TTL reap, HITL gate, Circuit Breaker)
PYTHONPATH=src python -m examples.demo_e2e

# 3. Reproduce benchmarks locally
PYTHONPATH=src python -m examples.benchmark
```

### Connect to Real Models (DeepSeek / Local Ollama / vLLM)

```bash
# DeepSeek API
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
export OPENAI_MODEL="deepseek-chat"
export OPENAI_API_KEY="sk-..."
PYTHONPATH=src python -m examples.run_openai_compat

# Local Ollama (zero API key)
export OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
export OPENAI_MODEL="qwen2.5:7b"
PYTHONPATH=src python -m examples.run_openai_compat

# Local vLLM / SGLang
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="Qwen/Qwen2.5-14B-Instruct"
PYTHONPATH=src python -m examples.run_openai_compat
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
python -W always -m unittest discover -s tests -v
python -m examples.demo_e2e
python -m examples.benchmark
```

### Optional: FastAPI SSE Streaming Server & Rootless Docker

```bash
# Install optional FastAPI/Uvicorn extras and serve SSE endpoint with generation fencing
pip install -e ".[server]"
uvicorn examples.fastapi_sse_app:app --host 0.0.0.0 --port 8000

# Or run inside a rootless container with tini as PID 1 (prevents child MCP zombies)
docker build -t py-agent-harness .
docker run --rm py-agent-harness
```

---

## Minimal Usage Snippet

```python
import asyncio, sys
from py_agent_harness import (
    BoundedAgentLoop,
    HITLApprovalHook,
    LazyMCPBroker,
    LoopBudget,
    MCPServerSpec,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
)

async def main() -> None:
    spec = MCPServerSpec(
        name="catalog-mcp",
        command=(sys.executable, "-m", "examples.mock_mcp_server"),
        idle_ttl_s=60.0,
    )
    async with LazyMCPBroker([spec], cache_path=".cache/tool-cache.json") as broker:
        loop = BoundedAgentLoop(
            llm_fn=my_async_llm_adapter,
            tools=broker.as_meta_tools(),  # exposes 4 compact meta-tools
            budget=LoopBudget(
                max_steps=6,
                total_timeout_s=20.0,
                step_timeout_s=8.0,
                max_same_error=2,
                max_tool_concurrency=4,
            ),
            hooks=[
                PolicyGuardHook(denied_tools={"drop_database"}),
                HITLApprovalHook({"deploy_release"}, approver=my_human_approval_cb),
            ],
            context_assembler=PrefixCacheContextAssembler(),
            max_context_tokens=8192,
        )
        result = await loop.run(
            [{"role": "user", "content": "Inspect order service SLO."}],
            static_system={"role": "system", "content": "Immutable system prompt."},
        )
        print(result.status, result.steps_executed, result.total_latency_ms)
```

---

## Key Engineering Details

- **Why synchronous waiter refcounting in `AsyncSingleflight`?**
  In single-threaded `asyncio`, code without `await` executes atomically on the event loop. Registering flights and decrementing `waiters` synchronously in `finally` makes cleanup immune to nested `CancelledError` interruptions while `asyncio.shield` guarantees one cancelled caller cannot poison peers.
- **Why atomic `.tmp` + `os.replace` for `tool-cache.json`?**
  Prevents torn/corrupted JSON files when concurrent workers or sudden SIGKILL interrupts persist tool schemas.
- **Why `tini` in `Dockerfile`?**
  `LazyMCPBroker` spawns child stdio MCP servers; running Python directly as PID 1 in a container fails to reap orphaned grandchild processes on crashes. `tini` handles signal forwarding (`SIGTERM`) and zombie reaping deterministically.
- **Why `static_prefix_hash` in `PrefixCacheContextAssembler`?**
  Lets CI tests assert that `messages[0]` never mutates across turns (e.g., accidentally injecting timestamps into system prompts), preserving inference-engine KV Prefix Cache hit rates.

---

## Repository Layout

```text
py-agent-harness/
├── src/py_agent_harness/
│   ├── singleflight.py       # Cancellation-safe AsyncSingleflight with waiter refcounting
│   ├── lazy_mcp.py           # Real JSON-RPC 2.0 stdio LazyMCPBroker (4 meta-tools + TTL reap)
│   ├── bounded_loop.py       # BoundedAgentLoop + Policy/HITL hooks + ExecutionTrace
│   ├── context_budget.py     # Prefix-cache-safe atomic tool-turn context assembler
│   └── openai_compat.py      # Zero-dep / httpx OpenAI-compatible adapter (DeepSeek/Ollama/vLLM)
├── examples/
│   ├── mock_mcp_server.py    # Zero-dep JSON-RPC 2.0 stdio MCP server subprocess
│   ├── demo_e2e.py           # End-to-end runnable demo (zero API keys)
│   ├── run_openai_compat.py  # Live runner for DeepSeek / Ollama / vLLM / OpenAI endpoints
│   ├── benchmark.py          # Reproducible token / singleflight / circuit-breaker benchmarks
│   └── fastapi_sse_app.py    # Optional FastAPI SSE adapter with generation_id & disconnect cancel
├── tests/                    # 27 unittest/pytest async unit, stdio MCP & real-HTTP integration tests
├── Dockerfile                # Rootless Python 3.12 + tini PID 1
├── pyproject.toml            # PEP 621 packaging (zero core deps, optional [server] / [dev])
└── .github/workflows/ci.yml  # Cross-OS (Linux + Windows) & Python 3.11–3.13 CI matrix
```

---

## Non-Goals (Intentional Boundaries)

- **Not a heavy graph DSL**: If you need persistent multi-day human workflows with time-travel checkpointing across distributed workers, pair these primitives with a durable state engine (e.g., LangGraph + Postgres Checkpointer or Temporal).
- **Not an LLM SDK wrapper**: `BoundedAgentLoop` accepts any `async def llm_fn(messages) -> LLMResponse` callable so you stay decoupled from vendor SDK churn.
- **Not an untrusted-code kernel sandbox**: For executing untrusted model-generated code, run tool workers inside rootless containers with gVisor/Firecracker isolation rather than relying solely on process-level hooks.

---

## Reference Application

See **[`ai-mock-interviewer`](https://github.com/FLLxiaopi/ai-mock-interviewer)** for a complete end-to-end Multi-Agent application built on top of `py-agent-harness` (3-role Planner/Interviewer/Judge state machine, lazy `question-bank-mcp` + AST-guarded `code-sandbox-mcp`, prompt-injection defense, and a 6-scenario offline Evaluation Harness).

---

## License

[MIT](LICENSE)
