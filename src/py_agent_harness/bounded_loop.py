"""Bounded ReAct Agent Execution Loop with Lifecycle Hooks, HITL, and Circuit Breaking.

Eliminates runaway token bills, infinite error retries, and unbounded tool fan-out:
- Hard budgets: ``max_steps``, ``total_timeout_s``, ``step_timeout_s``, ``max_same_error``.
- Bounded tool concurrency via ``asyncio.Semaphore(max_tool_concurrency)``.
- Structured ``ToolObservation`` envelope with output truncation (isolates failures).
- Composable 4-stage ``LifecycleHookBus`` (``pre_turn`` / ``pre_tool`` / ``post_tool`` /
  ``post_turn``) with 100% backward compatibility for v0.1 ``PreToolHook`` lists.
- Optional native ``OutputGuardrail`` integration for pseudo-tool markup stripping and
  tool-evidence consistency verification.
- First-class ``StepTrace`` observability for latency, token cost, and status codes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .context_budget import PrefixCacheContextAssembler
from .hooks import (
    HITLApprovalHook,
    HookAction,
    HookDecision,
    LifecycleHookBus,
    OutputGuardrailHook,
    PolicyGuardHook,
    PostTurnAction,
    PostTurnContext,
    PreToolHook,
    PreTurnAction,
    TurnContext,
)
from .output_guardrail import OutputGuardrail

__all__ = [
    "AsyncLLMCallable",
    "AsyncToolCallable",
    "BoundedAgentLoop",
    "HITLApprovalHook",
    "HookAction",
    "HookDecision",
    "LLMResponse",
    "LoopBudget",
    "LoopResult",
    "LoopStatus",
    "PolicyGuardHook",
    "PreToolHook",
    "StepTrace",
    "ToolCall",
    "ToolObservation",
]


class LoopStatus(str, Enum):
    """Terminal state of a BoundedAgentLoop execution."""

    OK = "OK"
    STUCK_ERROR = "STUCK_ERROR"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    TIMEOUT = "TIMEOUT"
    HITL_REJECTED = "HITL_REJECTED"
    GUARDRAIL_BLOCKED = "GUARDRAIL_BLOCKED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True, slots=True)
class LoopBudget:
    """Hard execution boundaries enforced by BoundedAgentLoop."""

    max_steps: int = 6
    total_timeout_s: float = 30.0
    step_timeout_s: float = 10.0
    max_same_error: int = 2
    max_tool_concurrency: int = 4
    max_tool_output_chars: int = 4000


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized LLM tool invocation request."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized LLM turn response."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ToolObservation:
    """Structured tool execution envelope returned to the model and trace log."""

    tool_call_id: str
    name: str
    ok: bool
    output: str
    latency_ms: float
    truncated: bool = False
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class StepTrace:
    """Structured trace record for a single ReAct iteration."""

    step: int
    llm_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    observations: list[ToolObservation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LoopResult:
    """Final deterministic result returned by BoundedAgentLoop.run()."""

    status: LoopStatus
    answer: str
    steps_executed: int
    total_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    trace: list[StepTrace]
    messages: list[dict[str, Any]]
    reason: str = ""


AsyncLLMCallable = Callable[[list[dict[str, Any]]], Awaitable[LLMResponse]]
AsyncToolCallable = Callable[[dict[str, Any]], Awaitable[str]]


class BoundedAgentLoop:
    """Production-minded bounded ReAct loop with concurrency control, hooks, and observability."""

    def __init__(
        self,
        llm_fn: AsyncLLMCallable,
        tools: dict[str, AsyncToolCallable],
        *,
        budget: LoopBudget | None = None,
        hooks: LifecycleHookBus | Sequence[Any] | None = None,
        output_guardrail: OutputGuardrail | None = None,
        context_assembler: PrefixCacheContextAssembler | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        self._llm = llm_fn
        self._tools = tools
        self._budget = budget or LoopBudget()
        bus = LifecycleHookBus.from_hooks(hooks)
        if output_guardrail is not None:
            bus = bus.copy() if isinstance(hooks, LifecycleHookBus) else bus
            bus.register(OutputGuardrailHook(output_guardrail))
        self._hook_bus = bus
        self._assembler = context_assembler
        self._max_context_tokens = max_context_tokens

    @property
    def hook_bus(self) -> LifecycleHookBus:
        """Expose the normalized lifecycle hook bus used by this loop."""
        return self._hook_bus

    async def run(
        self,
        initial_messages: list[dict[str, Any]],
        *,
        static_system: dict[str, Any] | None = None,
    ) -> LoopResult:
        """Run the bounded loop until completion or deterministic circuit-break."""
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + self._budget.total_timeout_s

        messages: list[dict[str, Any]] = [dict(m) for m in initial_messages]
        trace: list[StepTrace] = []
        error_counts: dict[str, int] = {}
        run_metadata: dict[str, Any] = {}
        guardrail_retries_used = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        sem = asyncio.Semaphore(max(1, self._budget.max_tool_concurrency))

        def _finish(status: LoopStatus, answer: str, reason: str = "") -> LoopResult:
            return LoopResult(
                status=status,
                answer=answer,
                steps_executed=len(trace),
                total_latency_ms=round((loop.time() - started_at) * 1000.0, 2),
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                trace=trace,
                messages=messages,
                reason=reason,
            )

        for step in range(1, self._budget.max_steps + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                return _finish(
                    LoopStatus.TIMEOUT,
                    "Execution timed out before next reasoning step.",
                    reason="total_timeout_s exceeded",
                )

            # Stage 1: pre_turn hooks
            pre_turn_ctx = TurnContext(
                step=step,
                messages=tuple(messages),
                trace=tuple(trace),
                remaining_timeout_s=remaining,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                metadata=run_metadata,
            )
            pre_turn_decision = await self._hook_bus.run_pre_turn(pre_turn_ctx)
            if pre_turn_decision.action == PreTurnAction.ABORT:
                return _finish(
                    LoopStatus.GUARDRAIL_BLOCKED,
                    f"Execution halted by pre-turn hook: {pre_turn_decision.reason}",
                    reason=pre_turn_decision.reason,
                )
            if pre_turn_decision.messages is not None:
                messages = [dict(m) for m in pre_turn_decision.messages]

            outbound = self._prepare_outbound(messages, static_system=static_system)
            llm_t0 = loop.time()
            try:
                resp = await asyncio.wait_for(
                    self._llm(outbound),
                    timeout=min(remaining, self._budget.step_timeout_s),
                )
            except TimeoutError:
                return _finish(
                    LoopStatus.TIMEOUT,
                    "Model reasoning step timed out.",
                    reason=f"step {step} LLM timeout",
                )

            llm_ms = round((loop.time() - llm_t0) * 1000.0, 2)
            total_prompt_tokens += resp.prompt_tokens
            total_completion_tokens += resp.completion_tokens

            if not resp.tool_calls:
                trace.append(
                    StepTrace(
                        step=step,
                        llm_latency_ms=llm_ms,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                    )
                )

                # Stage 4: post_turn hooks (e.g., OutputGuardrail)
                post_turn_ctx = PostTurnContext(
                    step=step,
                    answer=resp.content,
                    trace=tuple(trace),
                    messages=tuple(messages),
                    guardrail_retries_used=guardrail_retries_used,
                    remaining_steps=self._budget.max_steps - step,
                    metadata=run_metadata,
                )
                post_decision = await self._hook_bus.run_post_turn(post_turn_ctx)
                if post_decision.action == PostTurnAction.ABORT:
                    blocked_answer = (
                        post_decision.answer
                        if post_decision.answer is not None
                        else f"Output blocked by guardrail: {post_decision.reason}"
                    )
                    messages.append({"role": "assistant", "content": blocked_answer})
                    return _finish(
                        LoopStatus.GUARDRAIL_BLOCKED,
                        blocked_answer,
                        reason=post_decision.reason,
                    )
                if post_decision.action == PostTurnAction.RETRY:
                    guardrail_retries_used += 1
                    recorded_answer = (
                        post_decision.answer if post_decision.answer is not None else resp.content
                    )
                    messages.append({"role": "assistant", "content": recorded_answer})
                    feedback = (
                        post_decision.feedback
                        or "Revise your response to comply with output verification rules."
                    )
                    messages.append(
                        {"role": "user", "content": f"[GUARDRAIL_CORRECTION] {feedback}"}
                    )
                    continue

                final_answer = (
                    post_decision.answer
                    if post_decision.action == PostTurnAction.REPLACE
                    and post_decision.answer is not None
                    else resp.content
                )
                messages.append({"role": "assistant", "content": final_answer})
                return _finish(LoopStatus.OK, final_answer, reason=post_decision.reason)

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in resp.tool_calls
                    ],
                }
            )

            # Stage 2: pre_tool hooks deterministically in priority order before fan-out
            allowed_calls: list[ToolCall] = []
            effective_calls_by_id: dict[str, ToolCall] = {}
            pre_observations: dict[str, ToolObservation] = {}
            for tc in resp.tool_calls:
                decision, effective_tc = await self._hook_bus.run_pre_tool(tc, step)
                effective_calls_by_id[tc.id] = effective_tc
                if decision.action == HookAction.ABORT_LOOP:
                    obs = ToolObservation(
                        tool_call_id=tc.id,
                        name=tc.name,
                        ok=False,
                        output=f"ABORTED_BY_HOOK: {decision.reason}",
                        latency_ms=0.0,
                        error_type="HITLRejected",
                    )
                    trace.append(
                        StepTrace(
                            step=step,
                            llm_latency_ms=llm_ms,
                            prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens,
                            observations=[obs],
                        )
                    )
                    return _finish(
                        LoopStatus.HITL_REJECTED,
                        f"Execution halted by policy/approval gate: {decision.reason}",
                        reason=decision.reason,
                    )
                if decision.action == HookAction.DENY_RETURN_OBSERVATION:
                    pre_observations[tc.id] = ToolObservation(
                        tool_call_id=tc.id,
                        name=tc.name,
                        ok=False,
                        output=f"POLICY_DENIED: {decision.reason}",
                        latency_ms=0.0,
                        error_type="PolicyDenied",
                    )
                else:
                    allowed_calls.append(effective_tc)

            # Bounded parallel fan-out for approved tools
            exec_tasks = [
                asyncio.create_task(self._exec_one(tc, sem=sem, deadline=deadline))
                for tc in allowed_calls
            ]
            try:
                exec_results = await asyncio.gather(*exec_tasks) if exec_tasks else []
            except asyncio.CancelledError:
                for t in exec_tasks:
                    if not t.done():
                        t.cancel()
                if exec_tasks:
                    await asyncio.gather(*exec_tasks, return_exceptions=True)
                raise

            # Stage 3: post_tool hooks (e.g., redaction, folding, telemetry)
            processed_exec: dict[str, ToolObservation] = {}
            for obs in exec_results:
                call_obj = effective_calls_by_id[obs.tool_call_id]
                processed_exec[obs.tool_call_id] = await self._hook_bus.run_post_tool(
                    call_obj, obs, step
                )

            by_id = {**pre_observations, **processed_exec}
            ordered_obs = [by_id[tc.id] for tc in resp.tool_calls]
            trace.append(
                StepTrace(
                    step=step,
                    llm_latency_ms=llm_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    observations=ordered_obs,
                )
            )

            for obs in ordered_obs:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": obs.tool_call_id,
                        "name": obs.name,
                        "content": obs.output,
                    }
                )
                if not obs.ok:
                    if obs.error_type == "TotalTimeout":
                        return _finish(
                            LoopStatus.TIMEOUT,
                            "Total execution deadline exceeded during tool execution.",
                            reason=obs.output,
                        )
                    sig = f"{obs.name}:{obs.error_type}:{obs.output[:80]}"
                    error_counts[sig] = error_counts.get(sig, 0) + 1
                    if error_counts[sig] >= self._budget.max_same_error:
                        return _finish(
                            LoopStatus.STUCK_ERROR,
                            f"Circuit breaker tripped: repeated failure on tool '{obs.name}'.",
                            reason=f"same error signature hit {error_counts[sig]}x ({sig})",
                        )

        return _finish(
            LoopStatus.BUDGET_EXCEEDED,
            f"Stopped after reaching max_steps={self._budget.max_steps}.",
            reason="max_steps reached",
        )

    def _prepare_outbound(
        self,
        messages: list[dict[str, Any]],
        *,
        static_system: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if self._assembler is None or self._max_context_tokens is None or static_system is None:
            return messages
        body = (
            messages[1:]
            if messages and messages[0].get("role") == "system"
            else messages
        )
        if not body:
            return [static_system]
        # Keep the newest atomic turn (assistant tool_calls + following tool outputs,
        # or latest single message) pinned as the dynamic tail so tool turns never split.
        tail_start = len(body) - 1
        if body[tail_start].get("role") == "tool":
            while tail_start > 0 and body[tail_start].get("role") == "tool":
                tail_start -= 1
        assembled = self._assembler.assemble(
            static_system=static_system,
            history=body[:tail_start],
            dynamic_tail=body[tail_start:],
            max_tokens=self._max_context_tokens,
        )
        return assembled.messages

    async def _exec_one(
        self,
        call: ToolCall,
        *,
        sem: asyncio.Semaphore,
        deadline: float,
    ) -> ToolObservation:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        fn = self._tools.get(call.name)
        if fn is None:
            return ToolObservation(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                output=f"ERROR(UnknownTool): tool '{call.name}' is not registered",
                latency_ms=0.0,
                error_type="UnknownTool",
            )

        async with sem:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return ToolObservation(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    output="ERROR(TotalTimeout): execution deadline exhausted before tool start",
                    latency_ms=round((loop.time() - t0) * 1000.0, 2),
                    error_type="TotalTimeout",
                )
            tool_timeout = min(remaining, self._budget.step_timeout_s)
            try:
                args = (
                    call.arguments
                    if isinstance(call.arguments, dict)
                    else json.loads(str(call.arguments))
                )
                raw = await asyncio.wait_for(fn(args), timeout=tool_timeout)
                text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
                out, truncated = self._truncate(text)
                return ToolObservation(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=out,
                    latency_ms=round((loop.time() - t0) * 1000.0, 2),
                    truncated=truncated,
                )
            except TimeoutError:
                err_kind = "TotalTimeout" if (deadline - loop.time()) <= 0.01 else "TimeoutError"
                return ToolObservation(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    output=f"ERROR({err_kind}): tool '{call.name}' timed out after {tool_timeout:.2f}s",
                    latency_ms=round((loop.time() - t0) * 1000.0, 2),
                    error_type=err_kind,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                out, truncated = self._truncate(f"ERROR({type(exc).__name__}): {exc}")
                return ToolObservation(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    output=out,
                    latency_ms=round((loop.time() - t0) * 1000.0, 2),
                    truncated=truncated,
                    error_type=type(exc).__name__,
                )

    def _truncate(self, text: str) -> tuple[str, bool]:
        limit = self._budget.max_tool_output_chars
        if len(text) <= limit:
            return text, False
        omitted = len(text) - limit
        return f"{text[:limit]}...[truncated {omitted} chars]", True
