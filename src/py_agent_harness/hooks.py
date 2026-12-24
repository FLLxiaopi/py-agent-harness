"""Composable 4-stage lifecycle hook bus with full backward compatibility for ``PreToolHook``.

Stages executed by ``BoundedAgentLoop``:
1. ``pre_turn``  — before each LLM step (token budget alerts, message transforms, early abort).
2. ``pre_tool``  — before each tool call (policy allow/deny, argument rewrite, HITL sign-off).
3. ``post_tool`` — after each tool execution (secret/PII redaction, output folding, telemetry).
4. ``post_turn`` — before accepting a final answer (``OutputGuardrail`` sanitization,
   tool-evidence verification, bounded self-correction retry, or deterministic fallback/block).

Existing v0.1 ``PreToolHook`` implementations (including ``PolicyGuardHook`` and
``HITLApprovalHook``) plug directly into both ``BoundedAgentLoop(hooks=[...])`` and
``LifecycleHookBus`` without any code changes.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from .output_guardrail import GuardrailAction, OutputGuardrail

if TYPE_CHECKING:
    from .bounded_loop import StepTrace, ToolCall, ToolObservation


class HookAction(str, Enum):
    """Decision returned by a ``pre_tool`` hook."""

    ALLOW = "ALLOW"
    DENY_RETURN_OBSERVATION = "DENY_RETURN_OBSERVATION"
    ABORT_LOOP = "ABORT_LOOP"


@dataclass(frozen=True, slots=True)
class HookDecision:
    """Outcome of a ``pre_tool`` evaluation."""

    action: HookAction
    reason: str = ""
    modified_arguments: dict[str, Any] | None = None


class PreTurnAction(str, Enum):
    """Decision returned by a ``pre_turn`` hook."""

    ALLOW = "ALLOW"
    ABORT = "ABORT"


@dataclass(frozen=True, slots=True)
class TurnContext:
    """Read-only snapshot passed to ``pre_turn`` hooks before each LLM call."""

    step: int
    messages: tuple[dict[str, Any], ...]
    trace: tuple[StepTrace, ...]
    remaining_timeout_s: float
    total_prompt_tokens: int
    total_completion_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreTurnDecision:
    """Outcome returned by a ``pre_turn`` hook."""

    action: PreTurnAction = PreTurnAction.ALLOW
    messages: list[dict[str, Any]] | None = None
    reason: str = ""


class PostTurnAction(str, Enum):
    """Decision returned by a ``post_turn`` hook."""

    ALLOW = "ALLOW"
    REPLACE = "REPLACE"
    RETRY = "RETRY"
    ABORT = "ABORT"


@dataclass(frozen=True, slots=True)
class PostTurnContext:
    """Snapshot passed to ``post_turn`` hooks before returning the final answer."""

    step: int
    answer: str
    trace: tuple[StepTrace, ...]
    messages: tuple[dict[str, Any], ...]
    guardrail_retries_used: int
    remaining_steps: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PostTurnDecision:
    """Outcome returned by a ``post_turn`` hook."""

    action: PostTurnAction = PostTurnAction.ALLOW
    answer: str | None = None
    feedback: str = ""
    reason: str = ""


class PreTurnHook(Protocol):
    """Hook evaluated before each LLM reasoning step."""

    async def before_turn(self, ctx: TurnContext) -> PreTurnDecision: ...


class PreToolHook(Protocol):
    """Hook evaluated before executing each requested tool call."""

    async def before_tool_call(self, call: ToolCall, step: int) -> HookDecision: ...


class PostToolHook(Protocol):
    """Hook evaluated after each tool execution before recording its observation."""

    async def after_tool_call(
        self,
        call: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> ToolObservation: ...


class PostTurnHook(Protocol):
    """Hook evaluated after the LLM produces a candidate final answer."""

    async def after_turn(self, ctx: PostTurnContext) -> PostTurnDecision: ...


PreTurnCallback = Callable[[TurnContext], Awaitable[PreTurnDecision]]
PreToolCallback = Callable[["ToolCall", int], Awaitable[HookDecision]]
PostToolCallback = Callable[["ToolCall", "ToolObservation", int], Awaitable["ToolObservation"]]
PostTurnCallback = Callable[[PostTurnContext], Awaitable[PostTurnDecision]]


class PolicyGuardHook:
    """Deterministic allowlist / denylist and argument validator ``pre_tool`` hook."""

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
    """Human-in-the-Loop ``pre_tool`` gate for high-risk or mutating tool invocations."""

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
        action = (
            HookAction.ABORT_LOOP
            if self._abort_on_reject
            else HookAction.DENY_RETURN_OBSERVATION
        )
        return HookDecision(action, note or f"Human reviewer rejected '{call.name}'")


DEFAULT_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}\b"),
        "Bearer [REDACTED]",
    ),
    (
        "openai_like_key",
        re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_pat",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        "kv_secret",
        re.compile(
            r"(?i)\b([A-Za-z0-9_]*?(?:api[_-]?key|secret|password|passwd|token))"
            r"\s*([:=])\s*['\"]?([^\s,'\"}{;]{6,})['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
)


class ToolOutputRedactorHook:
    """Built-in ``post_tool`` hook that scrubs credentials and sensitive strings before LLM ingest."""

    def __init__(
        self,
        patterns: Sequence[tuple[str, str | re.Pattern[str], str]] | None = None,
        *,
        include_defaults: bool = True,
        target_tools: Iterable[str] | None = None,
    ) -> None:
        compiled: list[tuple[str, re.Pattern[str], str]] = []
        if include_defaults:
            compiled.extend(DEFAULT_REDACTION_PATTERNS)
        if patterns:
            for name, pat, repl in patterns:
                reg = re.compile(pat) if isinstance(pat, str) else pat
                compiled.append((name, reg, repl))
        self._patterns = tuple(compiled)
        self._target_tools = set(target_tools) if target_tools is not None else None
        self._redaction_count = 0

    @property
    def redaction_count(self) -> int:
        """Total number of redactions performed across tool observations."""
        return self._redaction_count

    async def after_tool_call(
        self,
        call: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> ToolObservation:
        if self._target_tools is not None and call.name not in self._target_tools:
            return observation
        text = observation.output
        changed = False
        for _, pattern, replacement in self._patterns:
            text, count = pattern.subn(replacement, text)
            if count > 0:
                self._redaction_count += count
                changed = True
        if not changed:
            return observation
        return dataclasses.replace(observation, output=text)


class OutputGuardrailHook:
    """Built-in ``post_turn`` adapter connecting ``OutputGuardrail`` into ``BoundedAgentLoop``."""

    def __init__(self, guardrail: OutputGuardrail) -> None:
        self._guardrail = guardrail

    async def after_turn(self, ctx: PostTurnContext) -> PostTurnDecision:
        report = self._guardrail.evaluate(
            ctx.answer,
            ctx.trace,
            retries_used=ctx.guardrail_retries_used,
            allow_retry=ctx.remaining_steps > 0,
        )
        if report.action == GuardrailAction.PASS:
            if report.final_text != ctx.answer:
                return PostTurnDecision(
                    action=PostTurnAction.REPLACE,
                    answer=report.final_text,
                    reason=report.reason,
                )
            return PostTurnDecision(action=PostTurnAction.ALLOW)
        if report.action == GuardrailAction.RETRY:
            return PostTurnDecision(
                action=PostTurnAction.RETRY,
                answer=report.sanitized_text,
                feedback=report.correction_feedback,
                reason=report.reason,
            )
        if report.action == GuardrailAction.FALLBACK:
            return PostTurnDecision(
                action=PostTurnAction.REPLACE,
                answer=report.final_text,
                reason=report.reason,
            )
        return PostTurnDecision(
            action=PostTurnAction.ABORT,
            answer=report.final_text,
            reason=report.reason,
        )


@dataclass(frozen=True, slots=True)
class _Entry:
    priority: int
    seq: int
    fn: Any


class LifecycleHookBus:
    """Priority-ordered 4-stage lifecycle hook pipeline for ``BoundedAgentLoop``.

    Accepts both legacy v0.1 ``PreToolHook`` objects and multi-stage hooks implementing
    any subset of ``before_turn``, ``before_tool_call``, ``after_tool_call``, and ``after_turn``.
    """

    def __init__(self, hooks: Sequence[Any] | None = None) -> None:
        self._seq = 0
        self._pre_turn: list[_Entry] = []
        self._pre_tool: list[_Entry] = []
        self._post_tool: list[_Entry] = []
        self._post_turn: list[_Entry] = []
        if hooks:
            for hook in hooks:
                self.register(hook)

    @classmethod
    def from_hooks(cls, hooks: LifecycleHookBus | Sequence[Any] | None) -> LifecycleHookBus:
        """Normalize ``None``, a ``LifecycleHookBus``, or a hook sequence into a bus."""
        if hooks is None:
            return cls()
        if isinstance(hooks, cls):
            return hooks
        return cls(hooks)

    def register(self, hook: Any, *, priority: int = 100) -> LifecycleHookBus:
        """Register an object implementing one or more lifecycle hook methods."""
        matched = False
        before_turn = getattr(hook, "before_turn", None)
        if callable(before_turn):
            self.add_pre_turn(before_turn, priority=priority)
            matched = True
        before_tool = getattr(hook, "before_tool_call", None)
        if callable(before_tool):
            self.add_pre_tool(before_tool, priority=priority)
            matched = True
        after_tool = getattr(hook, "after_tool_call", None)
        if callable(after_tool):
            self.add_post_tool(after_tool, priority=priority)
            matched = True
        after_turn = getattr(hook, "after_turn", None)
        if callable(after_turn):
            self.add_post_turn(after_turn, priority=priority)
            matched = True
        if not matched:
            raise TypeError(
                f"Hook {hook!r} must implement at least one of: "
                "before_turn, before_tool_call, after_tool_call, after_turn"
            )
        return self

    def add_pre_turn(self, fn: PreTurnCallback, *, priority: int = 100) -> LifecycleHookBus:
        self._insert(self._pre_turn, fn, priority)
        return self

    def add_pre_tool(self, fn: PreToolCallback, *, priority: int = 100) -> LifecycleHookBus:
        self._insert(self._pre_tool, fn, priority)
        return self

    def add_post_tool(self, fn: PostToolCallback, *, priority: int = 100) -> LifecycleHookBus:
        self._insert(self._post_tool, fn, priority)
        return self

    def add_post_turn(self, fn: PostTurnCallback, *, priority: int = 100) -> LifecycleHookBus:
        self._insert(self._post_turn, fn, priority)
        return self

    def counts(self) -> dict[str, int]:
        """Return count of registered hooks per lifecycle stage."""
        return {
            "pre_turn": len(self._pre_turn),
            "pre_tool": len(self._pre_tool),
            "post_tool": len(self._post_tool),
            "post_turn": len(self._post_turn),
        }

    def copy(self) -> LifecycleHookBus:
        """Return a shallow copy of this bus with independent stage lists."""
        cloned = LifecycleHookBus()
        cloned._seq = self._seq
        cloned._pre_turn = list(self._pre_turn)
        cloned._pre_tool = list(self._pre_tool)
        cloned._post_tool = list(self._post_tool)
        cloned._post_turn = list(self._post_turn)
        return cloned

    async def run_pre_turn(self, ctx: TurnContext) -> PreTurnDecision:
        """Run all ``pre_turn`` hooks in priority order; short-circuit on ``ABORT``."""
        current_messages: list[dict[str, Any]] | None = None
        current_ctx = ctx
        for entry in self._pre_turn:
            decision: PreTurnDecision = await entry.fn(current_ctx)
            if decision.action == PreTurnAction.ABORT:
                return decision
            if decision.messages is not None:
                current_messages = decision.messages
                current_ctx = dataclasses.replace(
                    current_ctx,
                    messages=tuple(current_messages),
                )
        return PreTurnDecision(action=PreTurnAction.ALLOW, messages=current_messages)

    async def run_pre_tool(self, call: ToolCall, step: int) -> tuple[HookDecision, ToolCall]:
        """Run all ``pre_tool`` hooks in priority order; propagate argument rewrites."""
        current_call = call
        for entry in self._pre_tool:
            decision: HookDecision = await entry.fn(current_call, step)
            if decision.action != HookAction.ALLOW:
                return decision, current_call
            if decision.modified_arguments is not None:
                current_call = dataclasses.replace(
                    current_call,
                    arguments=decision.modified_arguments,
                )
        return HookDecision(HookAction.ALLOW), current_call

    async def run_post_tool(
        self,
        call: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> ToolObservation:
        """Pipe ``observation`` sequentially through all ``post_tool`` hooks."""
        current_obs = observation
        for entry in self._post_tool:
            current_obs = await entry.fn(call, current_obs, step)
        return current_obs

    async def run_post_turn(self, ctx: PostTurnContext) -> PostTurnDecision:
        """Run all ``post_turn`` hooks in priority order; short-circuit on ``RETRY`` or ``ABORT``."""
        current_answer = ctx.answer
        replaced = False
        last_reason = ""
        current_ctx = ctx
        for entry in self._post_turn:
            decision: PostTurnDecision = await entry.fn(current_ctx)
            if decision.action in (PostTurnAction.RETRY, PostTurnAction.ABORT):
                return decision
            if decision.action == PostTurnAction.REPLACE and decision.answer is not None:
                current_answer = decision.answer
                replaced = True
                if decision.reason:
                    last_reason = decision.reason
                current_ctx = dataclasses.replace(current_ctx, answer=current_answer)
        if replaced:
            return PostTurnDecision(
                action=PostTurnAction.REPLACE,
                answer=current_answer,
                reason=last_reason,
            )
        return PostTurnDecision(action=PostTurnAction.ALLOW)

    def _insert(self, bucket: list[_Entry], fn: Any, priority: int) -> None:
        self._seq += 1
        bucket.append(_Entry(priority=priority, seq=self._seq, fn=fn))
        bucket.sort(key=lambda e: (e.priority, e.seq))
