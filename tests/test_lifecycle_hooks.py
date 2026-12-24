"""Unit tests for LifecycleHookBus 4-stage pipeline, redaction, and v0.1 backward compatibility."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    HookAction,
    HookDecision,
    LifecycleHookBus,
    LLMResponse,
    LoopBudget,
    LoopStatus,
    OutputGuardrail,
    PolicyGuardHook,
    PostTurnAction,
    PostTurnContext,
    PostTurnDecision,
    PreTurnAction,
    PreTurnDecision,
    ToolCall,
    ToolObservation,
    ToolOutputRedactorHook,
    TurnContext,
)
from py_agent_harness.bounded_loop import (  # noqa: E402
    HITLApprovalHook as LegacyHITLImport,
)
from py_agent_harness.bounded_loop import (  # noqa: E402
    PolicyGuardHook as LegacyPolicyImport,
)
from py_agent_harness.bounded_loop import (  # noqa: E402
    PreToolHook as LegacyPreToolImport,
)


class _MultiStageAuditHook:
    """Single hook object implementing all 4 lifecycle stages."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    async def before_turn(self, ctx: TurnContext) -> PreTurnDecision:
        ctx.metadata.setdefault("turns_seen", []).append(ctx.step)
        self._events.append(f"pre_turn:s{ctx.step}")
        return PreTurnDecision(PreTurnAction.ALLOW)

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision:
        self._events.append(f"pre_tool:s{step}:{call.name}")
        return HookDecision(HookAction.ALLOW)

    async def after_tool_call(
        self,
        call: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> ToolObservation:
        self._events.append(f"post_tool:s{step}:{call.name}:{observation.ok}")
        return observation

    async def after_turn(self, ctx: PostTurnContext) -> PostTurnDecision:
        self._events.append(f"post_turn:s{ctx.step}:seen={ctx.metadata.get('turns_seen')}")
        return PostTurnDecision(PostTurnAction.ALLOW)


class _LegacyV01PreToolHook:
    """Plain v0.1 PreToolHook implementing only before_tool_call."""

    def __init__(self) -> None:
        self.seen_calls: list[str] = []

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision:
        self.seen_calls.append(f"{step}:{call.name}")
        return HookDecision(HookAction.ALLOW)


class TestLifecycleHookBus(unittest.IsolatedAsyncioTestCase):
    async def test_full_four_stage_order_and_priority(self) -> None:
        events: list[str] = []
        bus = LifecycleHookBus()
        bus.register(_MultiStageAuditHook(events), priority=50)
        bus.add_pre_turn(
            lambda ctx: self._record_pre_turn(events, f"pre_turn_early:s{ctx.step}"),
            priority=10,
        )
        bus.add_post_turn(
            lambda ctx: self._record_post_turn(events, f"post_turn_late:s{ctx.step}"),
            priority=90,
        )

        self.assertEqual(
            bus.counts(),
            {"pre_turn": 2, "pre_tool": 1, "post_tool": 1, "post_turn": 2},
        )

        turn = 0

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="calling ping",
                    tool_calls=[ToolCall(id="t1", name="ping", arguments={})],
                )
            return LLMResponse(content="final ok")

        async def ping(_: dict[str, Any]) -> str:
            return "pong"

        runner = BoundedAgentLoop(llm_fn=llm, tools={"ping": ping}, hooks=bus)
        res = await runner.run([{"role": "user", "content": "hi"}])

        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(
            events,
            [
                "pre_turn_early:s1",
                "pre_turn:s1",
                "pre_tool:s1:ping",
                "post_tool:s1:ping:True",
                "pre_turn_early:s2",
                "pre_turn:s2",
                "post_turn:s2:seen=[1, 2]",
                "post_turn_late:s2",
            ],
        )

    async def test_pre_turn_can_transform_messages_and_abort_before_llm(self) -> None:
        llm_called = 0

        async def llm(msgs: list[dict[str, Any]]) -> LLMResponse:
            nonlocal llm_called
            llm_called += 1
            return LLMResponse(content=f"saw:{msgs[-1]['content']}")

        # 1) Message transform in pre_turn
        transform_bus = LifecycleHookBus()

        async def inject_note(ctx: TurnContext) -> PreTurnDecision:
            updated = [*ctx.messages, {"role": "user", "content": "enriched-context"}]
            return PreTurnDecision(PreTurnAction.ALLOW, messages=updated)

        transform_bus.add_pre_turn(inject_note)
        res = await BoundedAgentLoop(llm_fn=llm, tools={}, hooks=transform_bus).run(
            [{"role": "user", "content": "orig"}]
        )
        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(res.answer, "saw:enriched-context")
        self.assertEqual(llm_called, 1)

        # 2) Early abort in pre_turn prevents LLM invocation
        abort_bus = LifecycleHookBus()

        async def abort_turn(_: TurnContext) -> PreTurnDecision:
            return PreTurnDecision(PreTurnAction.ABORT, reason="token budget exhausted")

        abort_bus.add_pre_turn(abort_turn)
        abort_res = await BoundedAgentLoop(llm_fn=llm, tools={}, hooks=abort_bus).run(
            [{"role": "user", "content": "stop"}]
        )
        self.assertEqual(abort_res.status, LoopStatus.GUARDRAIL_BLOCKED)
        self.assertEqual(abort_res.steps_executed, 0)
        self.assertEqual(llm_called, 1)  # unchanged

    async def test_pre_tool_argument_rewrite_propagates_to_downstream_hooks_and_tool(self) -> None:
        received_args: list[dict[str, Any]] = []

        async def clamp_limit(call: ToolCall, _: int) -> HookDecision:
            if call.name == "query_rows" and call.arguments.get("limit", 0) > 100:
                return HookDecision(
                    HookAction.ALLOW,
                    modified_arguments={**call.arguments, "limit": 100},
                )
            return HookDecision(HookAction.ALLOW)

        bus = LifecycleHookBus()
        bus.add_pre_tool(clamp_limit, priority=10)
        # Downstream PolicyGuardHook checks the rewritten limit (<= 100) and allows it
        bus.register(
            PolicyGuardHook(
                validators={
                    "query_rows": lambda a: "limit too high" if a.get("limit", 0) > 100 else None
                }
            ),
            priority=20,
        )

        turn = 0

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="querying",
                    tool_calls=[
                        ToolCall(
                            id="q1",
                            name="query_rows",
                            arguments={"sql": "SELECT 1", "limit": 9999},
                        )
                    ],
                )
            return LLMResponse(content="done")

        async def query_rows(args: dict[str, Any]) -> str:
            received_args.append(dict(args))
            return f"rows={args['limit']}"

        res = await BoundedAgentLoop(llm_fn=llm, tools={"query_rows": query_rows}, hooks=bus).run(
            [{"role": "user", "content": "fetch"}]
        )
        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(received_args, [{"sql": "SELECT 1", "limit": 100}])

    async def test_post_tool_redactor_scrubs_secrets_from_messages_and_trace(self) -> None:
        redactor = ToolOutputRedactorHook()
        seen_by_llm: list[str] = []
        turn = 0

        async def llm(msgs: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="reading config",
                    tool_calls=[ToolCall(id="r1", name="read_env", arguments={})],
                )
            seen_by_llm.append(msgs[-1]["content"])
            return LLMResponse(content="config checked")

        async def read_env(_: dict[str, Any]) -> str:
            return (
                "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456\n"
                "OPENAI_KEY=sk-proj-1234567890abcdef1234\n"
                "GH_TOKEN=ghp_1234567890abcdefghij123456\n"
                "db_password=superSecretValue99"
            )

        res = await BoundedAgentLoop(
            llm_fn=llm,
            tools={"read_env": read_env},
            hooks=[redactor],
        ).run([{"role": "user", "content": "inspect"}])

        self.assertEqual(res.status, LoopStatus.OK)
        self.assertGreaterEqual(redactor.redaction_count, 4)
        trace_out = res.trace[0].observations[0].output
        for secret in (
            "eyJhbGciOiJIUzI1NiJ9",
            "sk-proj-1234567890",
            "ghp_1234567890",
            "superSecretValue99",
        ):
            self.assertNotIn(secret, trace_out)
            self.assertNotIn(secret, seen_by_llm[0])
        self.assertIn("[REDACTED", trace_out)

    async def test_post_turn_chaining_replaces_answer_sequentially(self) -> None:
        bus = LifecycleHookBus()
        bus.add_post_turn(
            lambda ctx: self._replace_turn(ctx.answer.replace("FOO", "BAR"), "step1"),
            priority=10,
        )
        bus.add_post_turn(
            lambda ctx: self._replace_turn(f"{ctx.answer} [verified]", "step2"),
            priority=20,
        )

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(content="hello FOO")

        res = await BoundedAgentLoop(llm_fn=llm, tools={}, hooks=bus).run(
            [{"role": "user", "content": "greet"}]
        )
        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(res.answer, "hello BAR [verified]")
        self.assertEqual(res.reason, "step2")

    async def test_backward_compatibility_with_v01_pre_tool_hooks_and_shared_bus_isolation(
        self,
    ) -> None:
        # Legacy re-exports from py_agent_harness.bounded_loop remain intact
        self.assertIs(LegacyPolicyImport, PolicyGuardHook)
        self.assertIsNotNone(LegacyHITLImport)
        self.assertIsNotNone(LegacyPreToolImport)

        legacy_hook = _LegacyV01PreToolHook()
        turn = 0

        async def llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return LLMResponse(
                    content="run echo",
                    tool_calls=[ToolCall(id="e1", name="echo", arguments={"v": "ok"})],
                )
            return LLMResponse(content="done")

        async def echo(args: dict[str, Any]) -> str:
            return str(args["v"])

        res = await BoundedAgentLoop(
            llm_fn=llm,
            tools={"echo": echo},
            hooks=[legacy_hook, PolicyGuardHook(allowed_tools={"echo"})],
            budget=LoopBudget(max_steps=3),
        ).run([{"role": "user", "content": "go"}])

        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(legacy_hook.seen_calls, ["1:echo"])

        # Passing a shared LifecycleHookBus plus output_guardrail must NOT mutate caller's bus
        shared_bus = LifecycleHookBus([legacy_hook])
        loop_with_guard = BoundedAgentLoop(
            llm_fn=llm,
            tools={"echo": echo},
            hooks=shared_bus,
            output_guardrail=OutputGuardrail(),
        )
        self.assertEqual(shared_bus.counts()["post_turn"], 0)
        self.assertEqual(loop_with_guard.hook_bus.counts()["post_turn"], 1)

    def test_register_invalid_hook_raises_type_error(self) -> None:
        bus = LifecycleHookBus()
        with self.assertRaises(TypeError):
            bus.register(object())

    @staticmethod
    async def _record_pre_turn(events: list[str], label: str) -> PreTurnDecision:
        events.append(label)
        return PreTurnDecision(PreTurnAction.ALLOW)

    @staticmethod
    async def _record_post_turn(events: list[str], label: str) -> PostTurnDecision:
        events.append(label)
        return PostTurnDecision(PostTurnAction.ALLOW)

    @staticmethod
    async def _replace_turn(answer: str, reason: str) -> PostTurnDecision:
        return PostTurnDecision(PostTurnAction.REPLACE, answer=answer, reason=reason)


if __name__ == "__main__":
    unittest.main()
