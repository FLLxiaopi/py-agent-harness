# py-agent-harness

**English | [简体中文](README.zh-CN.md)**

**Minimal, zero-dependency Python AsyncIO Agent Harness primitives for production reliability.**

[![Version: 0.2.0](https://img.shields.io/badge/version-0.2.0-blue.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Core Deps: Zero](https://img.shields.io/badge/core%20deps-0%20(stdlib%20only)-brightgreen.svg)](#quickstart-zero-api-keys)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`py-agent-harness` distills production-critical AI Agent runtime primitives into clean, standard-library Python `asyncio` — runnable in seconds with zero external SDKs and zero API keys, and ready to connect to DeepSeek, Ollama, vLLM, or OpenAI via its built-in OpenAI-compatible adapter:

1. **`LazyMCPBroker`** — Real JSON-RPC 2.0 over stdio MCP gateway exposing **4 meta-tools** (`broker_list_servers`, `broker_list_tools`, `broker_call_tool`, `broker_stop_server`), backed by an **atomic disk schema cache** and **in-flight-aware idle TTL reaping**.
2. **`AsyncSingleflight`** — Cancellation-safe concurrent call deduplicator with waiter reference counting: prevents cold-start thundering herds without letting a single cancelled caller cascade-kill peer waiters.
3. **`BoundedAgentLoop`** — Deterministic ReAct execution loop with hard budgets (`max_steps`, `total_timeout_s`, `step_timeout_s`, `max_same_error`), `asyncio.Semaphore` tool concurrency caps, structured `ToolObservation` isolation, and per-step latency/token tracing.
4. **`LifecycleHookBus`** — Priority-ordered 4-stage pipeline (`pre_turn` → `pre_tool` → `post_tool` → `post_turn`) with **100% backward compatibility** for v0.1 `PreToolHook` lists (`PolicyGuardHook`, `HITLApprovalHook`), plus built-in **`ToolOutputRedactorHook`** (credential scrubbing) and **`OutputGuardrailHook`**.
5. **`OutputGuardrail`** — Deterministic zero-LLM output gate that strips leaked pseudo-tool/reasoning tags (`<tool_call>`, `<function_calls>`, `<think>`) and verifies assertive action claims against recorded **`StepTrace`** tool evidence (sentence-scoped negation support + bounded self-correction retry + safe fallback/block).
6. **`TurnDebouncer`** — Dual-window per-session message coalescer (`idle_window_s` + anti-starvation `max_wait_s`) with **in-flight cancellation + ordered front-requeue recompute**, `generation_id` fencing (`SUPERSEDED` for stale callers), bounded `msg_id` webhook deduplication, and a pluggable **`DebounceStore`** protocol (default in-memory, swappable for Redis/SQLite).
7. **`PrefixCacheContextAssembler`** — Token-budget context packer that keeps `messages[0]` byte-for-byte immutable for LLM KV Prefix Cache hits while pruning history oldest-first without ever splitting `assistant(tool_calls) + tool*` atomic turns.
8. **`OpenAICompatClient`** — Zero-dep `/v1/chat/completions` adapter (uses `httpx.AsyncClient` when installed, transparently falls back to `asyncio.to_thread` + `urllib`) handling strict `tool_calls` wire serialization, malformed JSON argument recovery, and `429`/`5xx` exponential backoff for **DeepSeek / Ollama / vLLM / OpenAI**.

---

## Why This Exists (5 Production Failure Modes Solved)

| Production Failure Mode | Naive Agent Implementation | `py-agent-harness` Solution |
|---|---|---|
| **MCP Schema Bloat & Zombie Processes** | Eagerly mounts 50–100+ tool schemas into every prompt and keeps idle stdio child processes alive indefinitely. | **4-Meta-Tool Lazy Gateway** + atomic `.tmp`→`os.replace` `tool-cache.json` (0 child processes on cold discovery) + in-flight-aware `idle_ttl_s` auto-reaping + process-tree cleanup (`tini` in Docker). |
| **Cold-Start Thundering Herd & Cancellation Cascades** | 50 concurrent requests spawn 50 duplicate MCP subprocesses; or naive `Future` sharing lets 1 client disconnect cancel the shared task for all 49 peers. | **`AsyncSingleflight`** spawns exactly **1** task per key, shields waiters via `asyncio.shield` + synchronous refcount cleanup, and cancels the underlying task **only when all waiters cancel** (errors never cached). |
| **Runaway ReAct Loops, Secret Leaks & Context 400s** | Unbounded `while True` loops burn tokens on broken tools; tool outputs leak API keys into prompts/logs; truncating history leaves orphaned `tool` messages causing HTTP 400s. | **`BoundedAgentLoop`** enforces hard step/time/concurrency/error-signature circuit breakers, scrubs credentials via **`ToolOutputRedactorHook`**, gates risky writes via **`HITLApprovalHook`**, and pairs with **`PrefixCacheContextAssembler`**. |
| **Bursty Multi-Message Input & Stale In-Flight Replies** | Users send 5 fragmented messages in 2 seconds or webhooks retry duplicates, triggering 5 competing LLM runs that deliver contradictory, out-of-order replies. | **`TurnDebouncer`** coalesces bursts under dual `(idle_window_s, max_wait_s)` windows, deduplicates `msg_id`, cancels in-flight runs on late updates, requeues unfinished messages to the front in order, and fences stale handles with `SUPERSEDED`. |
| **Pseudo-Tool Tag Leakage & Hallucinated Commitments** | Models leak raw `<tool_call>` / `<think>` markup to end users, or falsely claim *"Refund issued"* without ever succeeding on the refund tool. | **`OutputGuardrail`** strips pseudo-tool markup and cross-checks claims against **`StepTrace`** (`ok=True` + optional `required_output_pattern`), triggering 1 bounded correction retry before deterministic safe fallback. |

---

## Architecture

```text
Inbound User / IM / Webhook Bursts (fragmented messages + retries)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  TurnDebouncer (idle_window_s + max_wait_s + Pluggable DebounceStore)│
│  • Coalesces rapid bursts + msg_id dedup -> 1 ordered TurnBatch      │
│  • Mid-flight update: cancel() + requeue_front + generation_id++     │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  BoundedAgentLoop + LifecycleHookBus (4-Stage Pipeline)              │
│  [1] pre_turn  -> budget / context transforms / early abort          │
│  [2] pre_tool  -> PolicyGuardHook / arg rewrite / HITLApprovalHook   │
│  [3] post_tool -> ToolOutputRedactorHook (scrub secrets) / telemetry │
│  [4] post_turn -> OutputGuardrailHook (tag scrub + StepTrace check)  │
│  • Hard Budgets: max_steps / total_timeout_s / max_same_error        │
└───────────┬──────────────────────────────────┬───────────────────────┘
            │                                  │
            ▼                                  ▼
┌────────────────────────────┐   ┌─────────────────────────────────────┐
│ PrefixCacheContextAssembler│   │ LazyMCPBroker (4 Meta-Tools)        │
│ • Byte-immutable messages[0]   │ • Cold discovery -> tool-cache.json │
│ • Atomic (assistant+tool*) │   │ • Cold start -> AsyncSingleflight   │
└────────────────────────────┘   │ • In-flight counter + idle_ttl reap │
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
| **Cold-Start Concurrency** (50 concurrent callers, 120ms startup MCP server) | 50 subprocesses | **1 subprocess** (`49 deduped`) | **Wall 164.6ms · P95 164.1ms · 1 PID** |
| **Repeating Tool Failure** (`max_steps=10`, `max_same_error=2`) | 10 LLM turns wasted | Halts deterministically at **step 2** | **`STUCK_ERROR` · 8 LLM calls saved** |
| **Bursty Input & Mid-Flight Update** (5 fragments + 1 dup webhook; late update) | 6 LLM calls · stale reply clash | **1 LLM call** · `1` final reply | **-83.3% calls · 5/5 preserved · stale `SUPERSEDED`** |
| **Hallucinated Action Claims & Tag Leakage** (7,000 deterministic evals) | Leaks tags / unverified promises | **5/5 caught (100%)** · **0** false positives | **8.85 μs/eval · 0 extra LLM calls on pass** |

Reproduce these exact numbers on your own machine in <1 second:

```bash
PYTHONPATH=src python -m examples.benchmark
```

---

## Quickstart (Zero API Keys)

Requires **Python 3.11+**. Core modules and tests require **zero third-party installs**.

```bash
# 1. Run full unit + real stdio MCP + local HTTP OpenAI-compat test suite (54 tests)
PYTHONPATH=src python -W always -m unittest discover -s tests -v

# 2. Run end-to-end demo (Lazy MCP, Singleflight, HITL, Circuit Breaker, Debouncer, Guardrail, Redactor)
PYTHONPATH=src python -m examples.demo_e2e

# 3. Reproduce all 5 benchmarks locally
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
import asyncio
from py_agent_harness import (
    BoundedAgentLoop,
    ClaimEvidenceRule,
    DebounceConfig,
    HITLApprovalHook,
    LifecycleHookBus,
    LoopBudget,
    OutputGuardrail,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
    ToolOutputRedactorHook,
    TurnBatch,
    TurnDebouncer,
)

refund_rule = ClaimEvidenceRule.create(
    "refund_claim",
    claim_pattern=r"refund\s+(?:has\s+been\s+)?(?:issued|approved)",
    negation_pattern=r"(?:cannot|unable\s+to|not\s+yet)",
    required_tools={"create_refund"},
    required_output_pattern=r'"status"\s*:\s*"approved"',
)

hook_bus = LifecycleHookBus([
    PolicyGuardHook(denied_tools={"drop_database"}),
    HITLApprovalHook({"deploy_release"}, approver=my_human_approval_cb),
    ToolOutputRedactorHook(),  # scrubs API keys / Bearer tokens in post_tool
])

guardrail = OutputGuardrail(rules=[refund_rule], max_retries=1)

async def handle_turn(batch: TurnBatch[str]) -> str:
    loop = BoundedAgentLoop(
        llm_fn=my_async_llm_adapter,
        tools=my_tools,
        budget=LoopBudget(max_steps=6, total_timeout_s=20.0, max_same_error=2),
        hooks=hook_bus,
        output_guardrail=guardrail,
        context_assembler=PrefixCacheContextAssembler(),
        max_context_tokens=8192,
    )
    res = await loop.run(
        [{"role": "user", "content": batch.joined_text("\n")}],
        static_system={"role": "system", "content": "Immutable system prompt."},
    )
    return res.answer

async def main() -> None:
    async with TurnDebouncer(handle_turn, config=DebounceConfig(idle_window_s=0.4, max_wait_s=2.0)) as debouncer:
        h1 = await debouncer.submit("sess-1", "Order #42 arrived damaged", msg_id="m1")
        h2 = await debouncer.submit("sess-1", "Please issue a refund", msg_id="m2")
        outcome = await h2.wait()
        print(outcome.status, outcome.batch_size, outcome.result)
```

---

## Key Engineering Details

- **Why `active_callers` + CAS session lookup in `TurnDebouncer`?**
  When idle sessions are pruned to keep memory bounded, a concurrent `submit()` holding an evicted `_SessionState` reference could otherwise buffer messages into an orphaned object. Tracking synchronous `active_callers` and re-verifying `self._sessions.get(session_id) is state` under `state_lock` eliminates eviction races completely while keeping per-session execution strictly serialized via `exec_lock`.
- **Why sentence-scoped negation lookbehind in `OutputGuardrail`?**
  Checking negation globally across the entire reply allows prompt-injection or mixed-clause bypasses (e.g., *"I cannot update your address. Your refund has been issued!"*). Scoping `negation_pattern` to the local clause immediately preceding each claim match prevents false positives on honest refusals without weakening enforcement.
- **Why `[GUARDRAIL_CORRECTION]` uses the `user` role instead of injecting a mid-conversation `system` message?**
  Many OpenAI-compatible inference servers reject mid-thread `system` messages with HTTP 400, and mutating `messages[0]` destroys KV Prefix Cache hits. Appending correction feedback as a trailing `user` message keeps `messages[0]` byte-identical for `PrefixCacheContextAssembler`.
- **Why synchronous waiter refcounting in `AsyncSingleflight`?**
  In single-threaded `asyncio`, code without `await` executes atomically on the event loop. Registering flights and decrementing `waiters` synchronously in `finally` makes cleanup immune to nested `CancelledError` interruptions while `asyncio.shield` guarantees one cancelled caller cannot poison peers.
- **Why atomic `.tmp` + `os.replace` for `tool-cache.json` and `tini` in `Dockerfile`?**
  Prevents torn/corrupted JSON on concurrent writes or sudden `SIGKILL`, and ensures `tini` as PID 1 deterministically forwards `SIGTERM` and reaps grandchild stdio MCP processes.

---

## Repository Layout

```text
py-agent-harness/
├── src/py_agent_harness/
│   ├── singleflight.py       # Cancellation-safe AsyncSingleflight with waiter refcounting
│   ├── lazy_mcp.py           # Real JSON-RPC 2.0 stdio LazyMCPBroker (4 meta-tools + TTL reap)
│   ├── bounded_loop.py       # BoundedAgentLoop + ExecutionTrace + budget/circuit-breaker control
│   ├── hooks.py              # 4-stage LifecycleHookBus + Policy/HITL/Redactor/Guardrail hooks
│   ├── output_guardrail.py   # Pseudo-tool tag sanitizer + StepTrace tool-evidence verification
│   ├── turn_debouncer.py     # Dual-window TurnDebouncer + in-flight preemption + DebounceStore
│   ├── context_budget.py     # Prefix-cache-safe atomic tool-turn context assembler
│   └── openai_compat.py      # Zero-dep / httpx OpenAI-compatible adapter (DeepSeek/Ollama/vLLM)
├── examples/
│   ├── mock_mcp_server.py    # Zero-dep JSON-RPC 2.0 stdio MCP server subprocess
│   ├── demo_e2e.py           # End-to-end runnable demo covering v0.1 + v0.2 (zero API keys)
│   ├── run_openai_compat.py  # Live runner for DeepSeek / Ollama / vLLM / OpenAI endpoints
│   ├── benchmark.py          # Reproducible 5-scenario benchmark suite
│   └── fastapi_sse_app.py    # Optional FastAPI SSE adapter with generation_id & disconnect cancel
├── tests/                    # 54 unittest/pytest async unit, stdio MCP & real-HTTP integration tests
├── Dockerfile                # Rootless Python 3.12 + tini PID 1
├── pyproject.toml            # PEP 621 packaging (zero core deps, optional [http] / [server] / [dev])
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
