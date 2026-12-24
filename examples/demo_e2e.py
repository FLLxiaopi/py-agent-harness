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
    ClaimEvidenceRule,
    DebounceConfig,
    HITLApprovalHook,
    LazyMCPBroker,
    LifecycleHookBus,
    LLMResponse,
    LoopBudget,
    MCPServerSpec,
    OutputGuardrail,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
    ToolCall,
    ToolOutputRedactorHook,
    TurnBatch,
    TurnDebouncer,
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

            # 4) v0.2 Primitives: TurnDebouncer + LifecycleHookBus Redactor + OutputGuardrail
            print("\n[4] v0.2 Primitives: TurnDebouncer + LifecycleHookBus + OutputGuardrail")
            refund_rule = ClaimEvidenceRule.create(
                "refund_claim",
                claim_pattern=r"refund\s+(?:has\s+been\s+)?(?:issued|approved)",
                negation_pattern=r"(?:cannot|unable\s+to|not\s+yet)",
                required_tools={"create_refund"},
                required_output_pattern=r'"status"\s*:\s*"approved"',
            )
            redactor = ToolOutputRedactorHook()
            bus = LifecycleHookBus([PolicyGuardHook(denied_tools={"drop_database"}), redactor])
            guardrail = OutputGuardrail(rules=[refund_rule], max_retries=1)

            async def handle_debounced_batch(batch: TurnBatch[str]) -> str:
                turns = 0

                async def support_llm(msgs: list[dict[str, Any]]) -> LLMResponse:
                    nonlocal turns
                    turns += 1
                    if turns == 1:
                        # Hallucinated claim + leaked pseudo-tool tag on first try
                        return LLMResponse(
                            content="<think>skip tool</think>Your refund has been issued."
                        )
                    if turns == 2:
                        return LLMResponse(
                            content="Invoking verified billing tool after guardrail feedback.",
                            tool_calls=[
                                ToolCall(
                                    id="rf-1",
                                    name="create_refund",
                                    arguments={"note": batch.joined_text(" ")},
                                )
                            ],
                        )
                    return LLMResponse(
                        content="Verified: your refund has been approved (ID: rf_7742)."
                    )

                async def create_refund(_: dict[str, Any]) -> str:
                    return (
                        '{"status": "approved", "refund_id": "rf_7742", '
                        '"api_key": "sk-secret1234567890abcd"}'
                    )

                support_loop = BoundedAgentLoop(
                    llm_fn=support_llm,
                    tools={"create_refund": create_refund},
                    budget=LoopBudget(max_steps=5),
                    hooks=bus,
                    output_guardrail=guardrail,
                )
                result = await support_loop.run(
                    [{"role": "user", "content": batch.joined_text("\n")}]
                )
                return (
                    f"{result.answer} "
                    f"(steps={result.steps_executed}, redacted={redactor.redaction_count})"
                )

            async with TurnDebouncer(
                handle_debounced_batch,
                config=DebounceConfig(idle_window_s=0.04, max_wait_s=0.2),
            ) as debouncer:
                h1 = await debouncer.submit(
                    "cust-42", "Hi, order #7742 arrived damaged", msg_id="m1"
                )
                h2 = await debouncer.submit(
                    "cust-42", "Hi, order #7742 arrived damaged", msg_id="m1"
                )
                h3 = await debouncer.submit("cust-42", "Please issue a refund", msg_id="m2")
                o1, o2, o3 = await asyncio.gather(h1.wait(), h2.wait(), h3.wait())
                d_stats = debouncer.stats()

            print(
                f"    TurnDebouncer -> enqueued={d_stats.enqueued_messages}, "
                f"deduped={d_stats.deduped_messages}, batches={d_stats.batches_completed} "
                f"(dup_status={o2.status.value})"
            )
            print(
                f"    Guardrail + Redactor -> {o3.result} "
                f"(same_outcome={o1.result == o3.result})"
            )

    print("\nAll demo scenarios completed cleanly with zero leaked child processes.")


if __name__ == "__main__":
    asyncio.run(run_demo())
