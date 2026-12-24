"""Deterministic output sanitization and tool-evidence consistency guardrail.

Prevents two high-severity production LLM output failures without calling another LLM:
1. **Pseudo-tool / reasoning tag leakage**: strips raw control blocks such as
   ``<tool_call>...</tool_call>``, ``<function_calls>...</function_calls>``,
   ``<think>...</think>``, and model-specific tool delimiters before reaching end users.
2. **Hallucinated action claims (Tool-Evidence Mismatch)**: detects assertive claims
   (e.g., "refund issued", "ticket created", "transferred to human agent") and verifies
   against the execution ``StepTrace`` that a required tool actually succeeded (and
   optionally returned matching evidence). Missing evidence triggers either a bounded
   self-correction retry inside ``BoundedAgentLoop`` or deterministic safe fallback.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .bounded_loop import StepTrace, ToolObservation


class GuardrailAction(str, Enum):
    """Decision emitted by ``OutputGuardrail.evaluate()``."""

    PASS = "PASS"
    RETRY = "RETRY"
    FALLBACK = "FALLBACK"
    BLOCK = "BLOCK"


@dataclass(frozen=True, slots=True)
class SanitizeRule:
    """Regex-based output sanitization rule."""

    name: str
    pattern: re.Pattern[str]
    replacement: str = ""

    @classmethod
    def from_regex(
        cls,
        name: str,
        pattern: str | re.Pattern[str],
        *,
        replacement: str = "",
        flags: int = 0,
    ) -> SanitizeRule:
        compiled = re.compile(pattern, flags) if isinstance(pattern, str) else pattern
        return cls(name=name, pattern=compiled, replacement=replacement)


DEFAULT_SANITIZE_RULES: tuple[SanitizeRule, ...] = (
    SanitizeRule.from_regex(
        "xml_tool_call_block",
        r"<tool_call\b[^>]*>.*?</tool_call>",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    SanitizeRule.from_regex(
        "xml_function_call_block",
        r"<function_calls?\b[^>]*>.*?</function_calls?>",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    SanitizeRule.from_regex(
        "xml_think_block",
        r"<think\b[^>]*>.*?</think>",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    SanitizeRule.from_regex(
        "special_tool_token_block",
        r"<\|tool_calls?_section_begin\|>.*?<\|tool_calls?_section_end\|>",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    SanitizeRule.from_regex(
        "special_tool_call_inline",
        r"<\|tool_call\|>.*?(?:<\|/tool_call\|>|$)",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    SanitizeRule.from_regex(
        "orphan_control_tag",
        r"</?(?:tool_call|function_calls?|think)\b[^>]*>",
        flags=re.IGNORECASE,
    ),
)

_SENTENCE_BREAK_RE = re.compile(r"[.!?。！？;\n]")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class SanitizeResult:
    """Outcome of running output sanitization rules."""

    text: str
    original_text: str
    matched_rules: tuple[str, ...]
    removals: int


@dataclass(frozen=True, slots=True)
class ClaimEvidenceRule:
    """Declarative rule binding an assertive output claim to required tool evidence.

    Attributes:
        name: Short machine-readable rule identifier.
        claim_pattern: Regex matching an assertive action claim in assistant output.
        required_tools: Tool names where at least one matching execution satisfies evidence.
        negation_pattern: Optional regex inspected within the local clause preceding each
            claim match (prevents false positives on negations like "unable to refund").
        require_ok: Require ``ToolObservation.ok is True`` for evidence to be valid.
        required_output_pattern: Optional regex that the satisfying tool output must match
            (catches tools returning ``ok=True`` with a logical failure payload).
        correction_hint: Feedback injected into the retry turn when evidence is missing.
        fallback_message: Safe user-facing fallback message when retries are exhausted or
            fallback mode is configured.
        negation_lookbehind_chars: Max preceding characters inside the same sentence/clause
            inspected for ``negation_pattern``.
    """

    name: str
    claim_pattern: re.Pattern[str]
    required_tools: frozenset[str]
    negation_pattern: re.Pattern[str] | None = None
    require_ok: bool = True
    required_output_pattern: re.Pattern[str] | None = None
    correction_hint: str = ""
    fallback_message: str = ""
    negation_lookbehind_chars: int = 28

    @classmethod
    def create(
        cls,
        name: str,
        *,
        claim_pattern: str | re.Pattern[str],
        required_tools: Iterable[str],
        negation_pattern: str | re.Pattern[str] | None = None,
        require_ok: bool = True,
        required_output_pattern: str | re.Pattern[str] | None = None,
        correction_hint: str = "",
        fallback_message: str = "",
        flags: int = re.IGNORECASE,
        negation_lookbehind_chars: int = 28,
    ) -> ClaimEvidenceRule:
        """Convenience constructor accepting plain regex strings and any iterable of tool names."""
        req = frozenset(required_tools)
        if not req:
            raise ValueError(f"ClaimEvidenceRule '{name}' requires at least one tool name")
        compiled_claim = (
            re.compile(claim_pattern, flags) if isinstance(claim_pattern, str) else claim_pattern
        )
        compiled_neg = (
            re.compile(negation_pattern, flags)
            if isinstance(negation_pattern, str)
            else negation_pattern
        )
        compiled_out = (
            re.compile(required_output_pattern, flags)
            if isinstance(required_output_pattern, str)
            else required_output_pattern
        )
        return cls(
            name=name,
            claim_pattern=compiled_claim,
            required_tools=req,
            negation_pattern=compiled_neg,
            require_ok=require_ok,
            required_output_pattern=compiled_out,
            correction_hint=correction_hint,
            fallback_message=fallback_message,
            negation_lookbehind_chars=negation_lookbehind_chars,
        )


@dataclass(frozen=True, slots=True)
class GuardrailViolation:
    """Single deterministic evidence mismatch or sanitization integrity failure."""

    rule_name: str
    matched_claim: str
    required_tools: tuple[str, ...]
    observed_tools: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class GuardrailReport:
    """Structured output returned by ``OutputGuardrail.evaluate()``."""

    action: GuardrailAction
    sanitized_text: str
    final_text: str
    sanitize_result: SanitizeResult
    violations: tuple[GuardrailViolation, ...] = ()
    correction_feedback: str = ""
    reason: str = ""


class OutputGuardrail:
    """Sanitize raw LLM output and enforce deterministic StepTrace tool-evidence checks."""

    def __init__(
        self,
        *,
        rules: Sequence[ClaimEvidenceRule] = (),
        sanitize_rules: Sequence[SanitizeRule] | None = None,
        enable_default_sanitizers: bool = True,
        violation_action: GuardrailAction = GuardrailAction.RETRY,
        max_retries: int = 1,
        default_fallback: str = (
            "I could not verify that the requested action was completed by a tool. "
            "Please try again or contact support for confirmation."
        ),
        empty_after_sanitize_fallback: str = (
            "I could not produce a valid response after removing internal tool markup. "
            "Please retry your request."
        ),
    ) -> None:
        if violation_action == GuardrailAction.PASS:
            raise ValueError("violation_action must be RETRY, FALLBACK, or BLOCK")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self._rules = tuple(rules)
        base_sanitizers = DEFAULT_SANITIZE_RULES if enable_default_sanitizers else ()
        extra_sanitizers = tuple(sanitize_rules) if sanitize_rules is not None else ()
        self._sanitize_rules = (*base_sanitizers, *extra_sanitizers)
        self._violation_action = violation_action
        self._max_retries = max_retries
        self._default_fallback = default_fallback
        self._empty_fallback = empty_after_sanitize_fallback

    @property
    def max_retries(self) -> int:
        return self._max_retries

    def sanitize(self, text: str) -> SanitizeResult:
        """Strip pseudo-tool markup and internal control blocks deterministically."""
        current = text
        matched: list[str] = []
        total_removals = 0

        for rule in self._sanitize_rules:
            current, count = rule.pattern.subn(rule.replacement, current)
            if count > 0:
                matched.append(rule.name)
                total_removals += count

        if total_removals > 0:
            current = _EXCESS_BLANK_LINES_RE.sub("\n\n", current).strip()

        return SanitizeResult(
            text=current,
            original_text=text,
            matched_rules=tuple(matched),
            removals=total_removals,
        )

    def evaluate(
        self,
        text: str,
        trace: Sequence[StepTrace],
        *,
        retries_used: int = 0,
        allow_retry: bool = True,
    ) -> GuardrailReport:
        """Sanitize ``text`` and validate all ``ClaimEvidenceRule`` constraints against ``trace``."""
        sanitized = self.sanitize(text)
        observations = self._collect_observations(trace)
        observed_names = tuple(sorted({obs.name for obs in observations}))

        # Case 1: Model emitted only pseudo-tool markup and nothing user-facing survived.
        if text.strip() and not sanitized.text:
            violation = GuardrailViolation(
                rule_name="empty_after_sanitize",
                matched_claim=text[:80],
                required_tools=(),
                observed_tools=observed_names,
                reason="Response contained only stripped pseudo-tool or control markup",
            )
            return self._decide_on_violations(
                sanitized=sanitized,
                violations=(violation,),
                retries_used=retries_used,
                allow_retry=allow_retry,
                hints=(
                    "Your previous message contained only raw tool/control tags. "
                    "Use real tool calls or reply in plain user-facing text.",
                ),
                fallback=self._empty_fallback,
            )

        # Case 2: Verify every claim-evidence rule against recorded ToolObservations.
        violations: list[GuardrailViolation] = []
        hints: list[str] = []
        chosen_fallback: str | None = None

        for rule in self._rules:
            matched_claim = self._find_unnegated_claim(sanitized.text, rule)
            if matched_claim is None:
                continue
            if self._has_satisfying_evidence(rule, observations):
                continue

            req_sorted = tuple(sorted(rule.required_tools))
            reason = (
                f"Claim '{matched_claim}' violates rule '{rule.name}': "
                f"missing qualifying tool evidence from {list(req_sorted)}"
            )
            violations.append(
                GuardrailViolation(
                    rule_name=rule.name,
                    matched_claim=matched_claim,
                    required_tools=req_sorted,
                    observed_tools=observed_names,
                    reason=reason,
                )
            )
            hint = rule.correction_hint or (
                f"Do not claim '{matched_claim}' unless one of {list(req_sorted)} "
                "has executed successfully in this turn. Either invoke the required tool now "
                "or honestly state that the action has not been executed."
            )
            hints.append(hint)
            if chosen_fallback is None and rule.fallback_message:
                chosen_fallback = rule.fallback_message

        if not violations:
            return GuardrailReport(
                action=GuardrailAction.PASS,
                sanitized_text=sanitized.text,
                final_text=sanitized.text,
                sanitize_result=sanitized,
                reason=(
                    f"sanitized ({', '.join(sanitized.matched_rules)})"
                    if sanitized.removals > 0
                    else ""
                ),
            )

        return self._decide_on_violations(
            sanitized=sanitized,
            violations=tuple(violations),
            retries_used=retries_used,
            allow_retry=allow_retry,
            hints=tuple(hints),
            fallback=chosen_fallback or self._default_fallback,
        )

    def _decide_on_violations(
        self,
        *,
        sanitized: SanitizeResult,
        violations: tuple[GuardrailViolation, ...],
        retries_used: int,
        allow_retry: bool,
        hints: tuple[str, ...],
        fallback: str,
    ) -> GuardrailReport:
        summary = "; ".join(v.reason for v in violations)

        if self._violation_action == GuardrailAction.BLOCK:
            return GuardrailReport(
                action=GuardrailAction.BLOCK,
                sanitized_text=sanitized.text,
                final_text=fallback,
                sanitize_result=sanitized,
                violations=violations,
                reason=summary,
            )

        if (
            self._violation_action == GuardrailAction.RETRY
            and allow_retry
            and retries_used < self._max_retries
        ):
            return GuardrailReport(
                action=GuardrailAction.RETRY,
                sanitized_text=sanitized.text,
                final_text=sanitized.text,
                sanitize_result=sanitized,
                violations=violations,
                correction_feedback=" ".join(hints),
                reason=summary,
            )

        return GuardrailReport(
            action=GuardrailAction.FALLBACK,
            sanitized_text=sanitized.text,
            final_text=fallback,
            sanitize_result=sanitized,
            violations=violations,
            reason=summary,
        )

    @staticmethod
    def _collect_observations(trace: Sequence[StepTrace]) -> list[ToolObservation]:
        obs: list[ToolObservation] = []
        for step in trace:
            obs.extend(step.observations)
        return obs

    @staticmethod
    def _find_unnegated_claim(text: str, rule: ClaimEvidenceRule) -> str | None:
        for match in rule.claim_pattern.finditer(text):
            if rule.negation_pattern is None:
                return match.group(0)
            start = max(0, match.start() - rule.negation_lookbehind_chars)
            prefix = text[start : match.start()]
            # Restrict negation lookbehind to the current sentence/clause.
            breaks = list(_SENTENCE_BREAK_RE.finditer(prefix))
            if breaks:
                prefix = prefix[breaks[-1].end() :]
            if not rule.negation_pattern.search(prefix):
                return match.group(0)
        return None

    @staticmethod
    def _has_satisfying_evidence(
        rule: ClaimEvidenceRule,
        observations: Sequence[ToolObservation],
    ) -> bool:
        for obs in observations:
            if obs.name not in rule.required_tools:
                continue
            if rule.require_ok and not obs.ok:
                continue
            if (
                rule.required_output_pattern is not None
                and rule.required_output_pattern.search(obs.output) is None
            ):
                continue
            return True
        return False
