"""Bounded ReAct Agent Execution Loop with Security Hooks, HITL, and Circuit Breaking.

Eliminates runaway token bills, infinite error retries, and unbounded tool fan-out:
- Hard budgets: ``max_steps``, ``total_timeout_s``, ``step_timeout_s``, ``max_same_error``.
- Bounded tool concurrency via ``asyncio.Semaphore(max_tool_concurrency)``.
- Structured ``ToolObservation`` envelope with output truncation (isolates failures).
- Composable ``PreToolHook`` pipeline for Policy Guards and Human-in-the-Loop (HITL).
- First-class ``ExecutionTrace`` observability for latency, token cost, and status codes.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .context_budget import PrefixCacheContextAssembler


class LoopStatus(str, Enum):
    """Terminal state of a BoundedAgentLoop execution."""

    OK = "OK"
    STUCK_ERROR = "STUCK_ERROR"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    TIMEOUT = "TIMEOUT"
    HITL_REJECTED = "HITL_REJECTED"
    CANCELLED = "CANCELLED"


class HookAction(str, Enum):
    """Decision returned by a PreToolHook."""

    ALLOW = "ALLOW"
    DENY_RETURN_OBSERVATION = "DENY_RETURN_OBSERVATION"
    ABORT_LOOP = "ABORT_LOOP"


@dataclass(frozen=True, slots=True)
class HookDecision:
    """Outcome of a PreToolHook evaluation."""

    action: HookAction
    reason: str = ""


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


class PreToolHook(Protocol):
    """Hook evaluated before executing each requested tool call."""

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision: ...


class PolicyGuardHook:
    """Deterministic allowlist / denylist and argument validator hook."""

    def __init__(
        self,
        *,
        allowed_tools: Iterable[str] | None = None,
        denied_tools: Iterable[str] | None = None,
        validators: dict[str, Callable[[dict[str, Any]], str | None]] | None = None,
    ) -> None:
        self._allowed = set(allowed_tools) if allowed_tools is not None else None
        self._denied = set(denied_tools) if denied_tools is not None else set()
        self._validators = validators or {}

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision:
        if call.name in self._denied:
            return HookDecision(
                HookAction.DENY_RETURN_OBSERVATION,
                f"Policy denied tool '{call.name}'",
            )
        if self._allowed is not None and call.name not in self._allowed:
            return HookDecision(
                HookAction.DENY_RETURN_OBSERVATION,
                f"Tool '{call.name}' is outside the allowed policy scope",
            )
        validator = self._validators.get(call.name)
        if validator is not None:
            err = validator(call.arguments)
            if err:
                return HookDecision(
                    HookAction.DENY_RETURN_OBSERVATION,
                    f"Argument validation failed for '{call.name}': {err}",
                )
        return HookDecision(HookAction.ALLOW)


class HITLApprovalHook:
    """Human-in-the-Loop gate for high-risk or mutating tool invocations."""

    def __init__(
        self,
        high_risk_tools: Iterable[str],
        approver: Callable[[ToolCall, int], Awaitable[tuple[bool, str]]],
        *,
        abort_on_reject: bool = True,
    ) -> None:
        self._high_risk = set(high_risk_tools)
        self._approver = approver
        self._abort_on_reject = abort_on_reject

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision:
        if call.name not in self._high_risk:
            return HookDecision(HookAction.ALLOW)
        approved, note = await self._approver(call, step)
        if approved:
            return HookDecision(HookAction.ALLOW)
        action = HookAction.ABORT_LOOP if self._abort_on_reject else HookAction.DENY_RETURN_OBSERVATION
        return HookDecision(action, note or f"Human reviewer rejected '{call.name}'")


class BoundedAgentLoop:
    """Production-minded bounded ReAct loop with concurrency control, hooks, and observability."""

    def __init__(
        self,
        llm_fn: AsyncLLMCallable,
        tools: dict[str, AsyncToolCallable],
        *,
        budget: LoopBudget | None = None,
        hooks: list[PreToolHook] | None = None,
        context_assembler: PrefixCacheContextAssembler | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        self._llm = llm_fn
        self._tools = tools
        self._budget = budget or LoopBudget()
        self._hooks = hooks or []
        self._assembler = context_assembler
        self._max_context_tokens = max_context_tokens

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
                messages.append({"role": "assistant", "content": resp.content})
                trace.append(
                    StepTrace(
                        step=step,
                        llm_latency_ms=llm_ms,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                    )
                )
                return _finish(LoopStatus.OK, resp.content)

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

            # Evaluate pre-tool hooks deterministically in declared order before fan-out
            allowed_calls: list[ToolCall] = []
            pre_observations: dict[str, ToolObservation] = {}
            for tc in resp.tool_calls:
                decision = await self._evaluate_hooks(tc, step)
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
                    allowed_calls.append(tc)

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

            by_id = {**pre_observations, **{obs.tool_call_id: obs for obs in exec_results}}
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

    async def _evaluate_hooks(self, call: ToolCall, step: int) -> HookDecision:
        for hook in self._hooks:
            decision = await hook.before_tool_call(call, step)
            if decision.action != HookAction.ALLOW:
                return decision
        return HookDecision(HookAction.ALLOW)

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
