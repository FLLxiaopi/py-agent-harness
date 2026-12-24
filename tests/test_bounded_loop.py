"""Tests for BoundedAgentLoop budgets, concurrency cap, circuit breaker, hooks, and cancellation."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    HITLApprovalHook,
    LLMResponse,
    LoopBudget,
    LoopStatus,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
    ToolCall,
)


class TestBoundedAgentLoop(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_tools_respect_semaphore_concurrency_cap(self) -> None:
        active = 0
        peak = 0

        async def slow_tool(args: dict[str, Any]) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.04)
                return f"ok:{args['i']}"
            finally:
                active -= 1

        turn = 0

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="fan-out",
                    tool_calls=[
                        ToolCall(id=f"c{i}", name="work", arguments={"i": i}) for i in range(6)
                    ],
                )
            return LLMResponse(content="all-done")

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"work": slow_tool},
            budget=LoopBudget(max_steps=4, max_tool_concurrency=2, total_timeout_s=5.0),
        )
        res = await runner.run([{"role": "user", "content": "run 6 tools"}])
        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(res.answer, "all-done")
        self.assertEqual(peak, 2)
        self.assertEqual(len(res.trace[0].observations), 6)

    async def test_stuck_error_circuit_breaker_trips_deterministically(self) -> None:
        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(
                content="keep retrying",
                tool_calls=[ToolCall(id="e1", name="broken", arguments={"x": 1})],
            )

        async def broken(_: dict[str, Any]) -> str:
            raise ConnectionError("db unreachable")

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"broken": broken},
            budget=LoopBudget(max_steps=8, max_same_error=2),
        )
        res = await runner.run([{"role": "user", "content": "query"}])
        self.assertEqual(res.status, LoopStatus.STUCK_ERROR)
        self.assertEqual(res.steps_executed, 2)

    async def test_max_steps_budget_exceeded(self) -> None:
        step_n = 0

        async def endless_llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal step_n
            step_n += 1
            return LLMResponse(
                content="still thinking",
                tool_calls=[ToolCall(id=f"t{step_n}", name="echo", arguments={"n": step_n})],
            )

        async def echo(args: dict[str, Any]) -> str:
            return str(args["n"])

        runner = BoundedAgentLoop(
            llm_fn=endless_llm,
            tools={"echo": echo},
            budget=LoopBudget(max_steps=3),
        )
        res = await runner.run([{"role": "user", "content": "loop forever"}])
        self.assertEqual(res.status, LoopStatus.BUDGET_EXCEEDED)
        self.assertEqual(res.steps_executed, 3)

    async def test_total_timeout_halts_run(self) -> None:
        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(
                content="calling slow tool",
                tool_calls=[ToolCall(id="slow-1", name="hang", arguments={})],
            )

        async def hang(_: dict[str, Any]) -> str:
            await asyncio.sleep(2.0)
            return "late"

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"hang": hang},
            budget=LoopBudget(max_steps=5, total_timeout_s=0.15, step_timeout_s=1.0),
        )
        res = await runner.run([{"role": "user", "content": "slow"}])
        self.assertEqual(res.status, LoopStatus.TIMEOUT)

    async def test_policy_guard_and_hitl_hooks(self) -> None:
        # 1) PolicyGuardHook denies tool cleanly and returns observation so model recovers
        turns = 0

        async def policy_llm(msgs: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turns
            turns += 1
            if turns == 1:
                return LLMResponse(
                    content="trying restricted tool",
                    tool_calls=[ToolCall(id="p1", name="drop_table", arguments={"table": "users"})],
                )
            self.assertIn("POLICY_DENIED", msgs[-1]["content"])
            return LLMResponse(content="acknowledged policy block")

        runner = BoundedAgentLoop(
            llm_fn=policy_llm,
            tools={"drop_table": lambda _: asyncio.sleep(0, result="dropped")},  # type: ignore[arg-type]
            hooks=[PolicyGuardHook(denied_tools={"drop_table"})],
        )
        res = await runner.run([{"role": "user", "content": "clean up"}])
        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(res.answer, "acknowledged policy block")

        # 2) HITLApprovalHook aborts loop when human rejects high-risk tool
        async def deploy_llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(
                content="deploying",
                tool_calls=[ToolCall(id="h1", name="deploy_prod", arguments={"ver": "2.0"})],
            )

        async def reject_approver(call: ToolCall, step: int) -> tuple[bool, str]:
            return False, f"step {step} rejected {call.name}"

        hitl_runner = BoundedAgentLoop(
            llm_fn=deploy_llm,
            tools={"deploy_prod": lambda _: asyncio.sleep(0, result="ok")},  # type: ignore[arg-type]
            hooks=[HITLApprovalHook({"deploy_prod"}, reject_approver, abort_on_reject=True)],
        )
        hitl_res = await hitl_runner.run([{"role": "user", "content": "ship"}])
        self.assertEqual(hitl_res.status, LoopStatus.HITL_REJECTED)
        self.assertIn("rejected deploy_prod", hitl_res.reason)

    async def test_output_truncation_and_unknown_tool_isolation(self) -> None:
        turn = 0

        async def llm(msgs: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="call huge and missing",
                    tool_calls=[
                        ToolCall(id="u1", name="huge", arguments={}),
                        ToolCall(id="u2", name="missing_tool", arguments={}),
                    ],
                )
            return LLMResponse(content=f"saw {len(msgs)} msgs")

        async def huge(_: dict[str, Any]) -> str:
            return "A" * 500

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"huge": huge},
            budget=LoopBudget(max_tool_output_chars=100),
        )
        res = await runner.run([{"role": "user", "content": "go"}])
        self.assertEqual(res.status, LoopStatus.OK)
        obs0, obs1 = res.trace[0].observations
        self.assertTrue(obs0.ok and obs0.truncated)
        self.assertIn("[truncated 400 chars]", obs0.output)
        self.assertFalse(obs1.ok)
        self.assertEqual(obs1.error_type, "UnknownTool")

    async def test_external_cancellation_cancels_child_tool_tasks(self) -> None:
        started = asyncio.Event()
        child_cancelled = asyncio.Event()

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(
                content="run slow tool",
                tool_calls=[ToolCall(id="c1", name="block", arguments={})],
            )

        async def block(_: dict[str, Any]) -> str:
            started.set()
            try:
                await asyncio.sleep(30)
                return "done"
            except asyncio.CancelledError:
                child_cancelled.set()
                raise

        runner = BoundedAgentLoop(llm_fn=llm, tools={"block": block})
        task = asyncio.create_task(runner.run([{"role": "user", "content": "start"}]))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(child_cancelled.wait(), timeout=1.0)

    async def test_integrated_context_assembler_preserves_trailing_tool_turn(self) -> None:
        observed_roles: list[list[str]] = []
        turn = 0

        async def llm(msgs: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            observed_roles.append([m["role"] for m in msgs])
            if turn <= 2:
                return LLMResponse(
                    content=f"step {turn}",
                    tool_calls=[
                        ToolCall(id=f"a{turn}", name="ping", arguments={"i": 1}),
                        ToolCall(id=f"b{turn}", name="ping", arguments={"i": 2}),
                    ],
                )
            return LLMResponse(content="done")

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"ping": lambda args: asyncio.sleep(0, result=f"pong-{args['i']}")},  # type: ignore[arg-type]
            context_assembler=PrefixCacheContextAssembler(token_counter=lambda _: 10),
            max_context_tokens=45,  # fits static_system(10) + trailing assistant+2 tools(30) = 40
        )
        res = await runner.run(
            [{"role": "user", "content": "start"}],
            static_system={"role": "system", "content": "FIXED_PREFIX"},
        )
        self.assertEqual(res.status, LoopStatus.OK)
        # On turn 2 & 3, tool messages must NEVER appear without their preceding assistant(tool_calls)
        for roles in observed_roles:
            self.assertEqual(roles[0], "system")
            for idx, r in enumerate(roles):
                if r == "tool":
                    self.assertIn(roles[idx - 1], ("assistant", "tool"))


if __name__ == "__main__":
    unittest.main()
