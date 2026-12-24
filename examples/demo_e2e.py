"""End-to-end zero-API-key demonstration of py-agent-harness.

Run with:
    PYTHONPATH=src python -m examples.demo_e2e
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running directly without editable install
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    HITLApprovalHook,
    LLMResponse,
    LazyMCPBroker,
    LoopBudget,
    MCPServerSpec,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
    ToolCall,
)


async def run_demo() -> None:
    print("=" * 72)
    print("py-agent-harness :: End-to-End Local Demo (Zero API Keys Required)")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="py-agent-harness-") as tmp:
        cache_file = Path(tmp) / "tool-cache.json"
        server_spec = MCPServerSpec(
            name="catalog-mcp",
            description="Sample stdio MCP server providing catalog lookup and math tools.",
            command=(sys.executable, "-m", "examples.mock_mcp_server"),
            cwd=str(ROOT),
            env={"MOCK_MCP_STARTUP_DELAY_MS": "60", "MOCK_MCP_SERVER_LABEL": "catalog-mcp"},
            idle_ttl_s=0.4,
            tags=("catalog", "read-only"),
        )

        async with LazyMCPBroker([server_spec], cache_path=cache_file) as broker:
            # 1) Singleflight cold-start protection: 10 concurrent calls -> 1 subprocess
            print("\n[1] Lazy MCP + AsyncSingleflight Cold-Start Protection")
            print(f"    Before calls -> running servers: {broker.stats().running_servers}")
            results = await asyncio.gather(
                *(
                    broker.call_tool("catalog-mcp", "math_add", {"a": i, "b": 10})
                    for i in range(10)
                )
            )
            pids = {json.loads(r["content"][0]["text"])["pid"] for r in results}
            stats = broker.stats()
            print(f"    10 concurrent calls finished -> unique child PIDs: {pids}")
            print(
                f"    spawns={stats.total_spawns}, "
                f"sf_executions={stats.singleflight.executions}, "
                f"sf_deduped={stats.singleflight.deduped_calls}"
            )

            # Warm schema cache, then wait for idle TTL reaping
            schemas = await broker.list_tools("catalog-mcp", refresh=True)
            print(f"    Cached {len(schemas)} tool schemas atomically -> {cache_file.name}")
            await asyncio.sleep(0.55)
            print(
                f"    After idle_ttl (0.4s) -> running={broker.stats().running_servers}, "
                f"reaps={broker.stats().total_reaps}"
            )

            # Cold cache hit spawns 0 subprocesses
            cold_schemas = await broker.list_tools("catalog-mcp")
            print(
                f"    Cold list_tools() -> {len(cold_schemas)} tools returned, "
                f"running={broker.stats().running_servers} (cache_hits={broker.stats().cache_hits})"
            )

            # 2) BoundedAgentLoop with Lazy MCP meta-tools + Prefix-Cache context + HITL gate
            print("\n[2] BoundedAgentLoop + Lazy Meta-Tools + HITL Approval Gate")
            turn = 0

            async def scripted_llm(messages: list[dict[str, Any]]) -> LLMResponse:
                nonlocal turn
                turn += 1
                if turn == 1:
                    return LLMResponse(
                        content="Looking up service SLO and computing latency budget via lazy MCP.",
                        tool_calls=[
                            ToolCall(
                                id="tc-1",
                                name="broker_call_tool",
                                arguments={
                                    "server": "catalog-mcp",
                                    "tool": "kv_get",
                                    "arguments": {"key": "service:orders"},
                                },
                            ),
                            ToolCall(
                                id="tc-2",
                                name="broker_call_tool",
                                arguments={
                                    "server": "catalog-mcp",
                                    "tool": "math_add",
                                    "arguments": {"a": 180, "b": 40},
                                },
                            ),
                        ],
                        prompt_tokens=320,
                        completion_tokens=48,
                    )
                return LLMResponse(
                    content=(
                        "service:orders (tier=critical, owner=platform-team) has a 180ms P99 SLO; "
                        "with 40ms safety buffer the alert threshold is 220ms."
                    ),
                    prompt_tokens=490,
                    completion_tokens=36,
                )

            async def auto_reject_deploy(call: ToolCall, step: int) -> tuple[bool, str]:
                return False, f"step {step}: production deployment '{call.name}' requires on-call sign-off"

            tools = {
                **broker.as_meta_tools(),
                "deploy_release": lambda args: asyncio.sleep(0, result="deployed"),  # type: ignore[arg-type]
            }
            loop_runner = BoundedAgentLoop(
                llm_fn=scripted_llm,
                tools=tools,
                budget=LoopBudget(max_steps=5, total_timeout_s=10.0, max_same_error=2),
                hooks=[
                    PolicyGuardHook(denied_tools={"drop_database"}),
                    HITLApprovalHook({"deploy_release"}, auto_reject_deploy),
                ],
                context_assembler=PrefixCacheContextAssembler(),
                max_context_tokens=2048,
            )
            static_sys = {
                "role": "system",
                "content": "You are a reliability copilot. Use broker_* meta-tools on demand.",
            }
            res = await loop_runner.run(
                [{"role": "user", "content": "Check orders SLO and compute threshold."}],
                static_system=static_sys,
            )
            print(
                f"    status={res.status.value} | steps={res.steps_executed} | "
                f"latency={res.total_latency_ms}ms | tokens={res.total_prompt_tokens}+{res.total_completion_tokens}"
            )
            print(f"    answer: {res.answer}")

            # 3) Demonstrate deterministic HITL rejection + stuck-error circuit breaker
            print("\n[3] Deterministic Guardrails: HITL Rejection & Stuck-Error Circuit Breaker")

            async def risky_llm(_: list[dict[str, Any]]) -> LLMResponse:
                return LLMResponse(
                    content="Attempting production deploy.",
                    tool_calls=[ToolCall(id="hitl-1", name="deploy_release", arguments={"env": "prod"})],
                )

            hitl_loop = BoundedAgentLoop(
                llm_fn=risky_llm,
                tools=tools,
                hooks=[HITLApprovalHook({"deploy_release"}, auto_reject_deploy, abort_on_reject=True)],
            )
            hitl_res = await hitl_loop.run([{"role": "user", "content": "Deploy now"}])
            print(f"    HITL Gate -> status={hitl_res.status.value} | reason={hitl_res.reason}")

            async def stuck_llm(_: list[dict[str, Any]]) -> LLMResponse:
                return LLMResponse(
                    content="Retrying broken tool.",
                    tool_calls=[
                        ToolCall(
                            id="err-1",
                            name="broker_call_tool",
                            arguments={
                                "server": "catalog-mcp",
                                "tool": "flaky_query",
                                "arguments": {"query": "health"},
                            },
                        )
                    ],
                )

            cb_loop = BoundedAgentLoop(
                llm_fn=stuck_llm,
                tools=broker.as_meta_tools(),
                budget=LoopBudget(max_steps=8, max_same_error=2),
            )
            cb_res = await cb_loop.run([{"role": "user", "content": "Run health query"}])
            print(
                f"    Circuit Breaker -> status={cb_res.status.value} | "
                f"stopped_at_step={cb_res.steps_executed}/8 | reason={cb_res.reason}"
            )

    print("\nAll demo scenarios completed cleanly with zero leaked child processes.")


if __name__ == "__main__":
    asyncio.run(run_demo())
