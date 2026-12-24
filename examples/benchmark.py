"""Reproducible local benchmark for py-agent-harness.

Measures three production-critical metrics with zero external API keys:
1. Context schema token reduction: Eager multi-server MCP mounting vs 4 Lazy Meta-Tools.
2. Singleflight cold-start deduplication: 50 concurrent calls to a cold stdio MCP server.
3. BoundedAgentLoop circuit breaking: deterministic halt on repeating tool failures.

Run with:
    PYTHONPATH=src python -m examples.benchmark
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    LLMResponse,
    LazyMCPBroker,
    LoopBudget,
    MCPServerSpec,
    ToolCall,
    estimate_message_tokens,
)


def bench_context_token_reduction() -> dict[str, Any]:
    """Compare upfront prompt schema cost: 8 eager servers x 8 tools (64 tools) vs 4 meta-tools."""
    eager_tools: list[dict[str, Any]] = []
    domains = ("sql", "logs", "git", "ci", "k8s", "metrics", "docs", "tickets")
    for domain in domains:
        for i in range(1, 9):
            eager_tools.append(
                {
                    "name": f"{domain}_operation_{i}",
                    "description": (
                        f"Execute {domain} workflow action #{i} with structured filtering, "
                        "pagination, and audit metadata."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": f"Target {domain} resource ID"},
                            "filter": {"type": "string", "description": "Optional query expression"},
                            "limit": {"type": "integer", "default": 20},
                            "include_meta": {"type": "boolean", "default": False},
                        },
                        "required": ["target"],
                    },
                }
            )

    broker = LazyMCPBroker()
    lazy_tools = broker.meta_tool_schemas()

    eager_tokens = estimate_message_tokens({"role": "system", "tools": eager_tools})
    lazy_tokens = estimate_message_tokens({"role": "system", "tools": lazy_tools})
    reduction_pct = round((1.0 - lazy_tokens / eager_tokens) * 100.0, 1)

    return {
        "eager_tool_count": len(eager_tools),
        "lazy_tool_count": len(lazy_tools),
        "eager_tokens": eager_tokens,
        "lazy_tokens": lazy_tokens,
        "reduction_pct": reduction_pct,
    }


async def bench_singleflight_cold_start(concurrency: int = 50) -> dict[str, Any]:
    """Measure N concurrent cold-start calls against a real stdio MCP subprocess."""
    with tempfile.TemporaryDirectory(prefix="py-agent-harness-bench-") as tmp:
        spec = MCPServerSpec(
            name="bench-mcp",
            command=(sys.executable, "-m", "examples.mock_mcp_server"),
            cwd=str(ROOT),
            env={"MOCK_MCP_STARTUP_DELAY_MS": "120", "MOCK_MCP_SERVER_LABEL": "bench-mcp"},
            idle_ttl_s=10.0,
        )
        async with LazyMCPBroker([spec], cache_path=Path(tmp) / "cache.json") as broker:
            latencies_ms: list[float] = []

            async def _one(i: int) -> int:
                t0 = time.perf_counter()
                res = await broker.call_tool("bench-mcp", "math_add", {"a": i, "b": 1})
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                return int(json.loads(res["content"][0]["text"])["pid"])

            wall_t0 = time.perf_counter()
            pids = await asyncio.gather(*(_one(i) for i in range(concurrency)))
            wall_ms = round((time.perf_counter() - wall_t0) * 1000.0, 2)
            stats = broker.stats()

            sorted_lat = sorted(latencies_ms)
            p50 = round(statistics.median(sorted_lat), 2)
            p95 = round(sorted_lat[int(len(sorted_lat) * 0.95) - 1], 2)

            return {
                "concurrency": concurrency,
                "unique_pids": len(set(pids)),
                "total_spawns": stats.total_spawns,
                "deduped_calls": stats.singleflight.deduped_calls,
                "wall_ms": wall_ms,
                "p50_ms": p50,
                "p95_ms": p95,
            }


async def bench_bounded_circuit_breaker() -> dict[str, Any]:
    """Verify deterministic early exit on repeating tool failures."""
    calls = 0

    async def failing_llm(_: list[dict[str, Any]]) -> LLMResponse:
        nonlocal calls
        calls += 1
        return LLMResponse(
            content=f"Attempt {calls}",
            tool_calls=[ToolCall(id=f"c-{calls}", name="broken_api", arguments={"q": "x"})],
            prompt_tokens=200,
            completion_tokens=20,
        )

    async def broken_tool(_: dict[str, Any]) -> str:
        raise ConnectionError("503 upstream overloaded")

    loop = BoundedAgentLoop(
        llm_fn=failing_llm,
        tools={"broken_api": broken_tool},
        budget=LoopBudget(max_steps=10, max_same_error=2, total_timeout_s=5.0),
    )
    res = await loop.run([{"role": "user", "content": "fetch status"}])
    return {
        "max_steps_configured": 10,
        "steps_executed": res.steps_executed,
        "status": res.status.value,
        "saved_steps": 10 - res.steps_executed,
        "total_latency_ms": res.total_latency_ms,
    }


async def main() -> None:
    b1 = bench_context_token_reduction()
    b2 = await bench_singleflight_cold_start(concurrency=50)
    b3 = await bench_bounded_circuit_breaker()

    print("### Benchmark 1: Upfront Tool Schema Context Overhead")
    print(
        f"- Eager ({b1['eager_tool_count']} tools across 8 servers): **{b1['eager_tokens']} tokens**\n"
        f"- Lazy MCP ({b1['lazy_tool_count']} meta-tools): **{b1['lazy_tokens']} tokens**\n"
        f"- Reduction: **-{b1['reduction_pct']}%**"
    )
    print("\n### Benchmark 2: Singleflight Cold-Start Protection (Real Stdio MCP Subprocess)")
    print(
        f"- Concurrent callers: **{b2['concurrency']}**\n"
        f"- Subprocesses spawned: **{b2['total_spawns']}** (unique PIDs={b2['unique_pids']}, "
        f"deduped={b2['deduped_calls']})\n"
        f"- Wall time: **{b2['wall_ms']} ms** | P50: **{b2['p50_ms']} ms** | P95: **{b2['p95_ms']} ms**"
    )
    print("\n### Benchmark 3: BoundedAgentLoop Circuit Breaker")
    print(
        f"- Configured max_steps: **{b3['max_steps_configured']}** -> "
        f"Halted at step **{b3['steps_executed']}** (saved {b3['saved_steps']} wasted LLM calls)\n"
        f"- Terminal status: **{b3['status']}** | Total latency: **{b3['total_latency_ms']} ms**"
    )


if __name__ == "__main__":
    asyncio.run(main())
