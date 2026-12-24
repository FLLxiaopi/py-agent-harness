"""Unit tests for OutputGuardrail sanitization, tool-evidence verification, and loop integration."""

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
    ClaimEvidenceRule,
    GuardrailAction,
    LLMResponse,
    LoopBudget,
    LoopStatus,
    OutputGuardrail,
    StepTrace,
    ToolCall,
    ToolObservation,
)


def _refund_rule() -> ClaimEvidenceRule:
    return ClaimEvidenceRule.create(
        "refund_claim",
        claim_pattern=(
            r"(?:已(?:为您)?(?:办理|提交|完成)退款|"
            r"refund\s+(?:has\s+been\s+)?(?:issued|processed|approved))"
        ),
        negation_pattern=r"(?:无法|不能|未(?:能)?|暂不|cannot|unable\s+to|could\s+not|not\s+yet)",
        required_tools={"create_refund"},
        required_output_pattern=r'"status"\s*:\s*"approved"',
        fallback_message="Refund has not been verified by our billing tool yet. Please check again.",
    )


class TestOutputGuardrail(unittest.IsolatedAsyncioTestCase):
    def test_default_sanitizer_strips_pseudo_tool_and_think_tags(self) -> None:
        guardrail = OutputGuardrail()
        raw = (
            "<think>checking order status internally</think>\n"
            '<tool_call>{"name": "get_order", "arguments": {"id": 42}}</tool_call>\n'
            "Your order #42 is scheduled for delivery tomorrow.\n"
            "<function_calls><invoke name='noop'/></function_calls>"
            "</tool_call>"
        )
        res = guardrail.sanitize(raw)
        self.assertEqual(res.text, "Your order #42 is scheduled for delivery tomorrow.")
        self.assertGreaterEqual(res.removals, 4)
        self.assertIn("xml_tool_call_block", res.matched_rules)
        self.assertIn("xml_think_block", res.matched_rules)

    def test_empty_after_sanitize_triggers_retry_then_fallback(self) -> None:
        guardrail = OutputGuardrail(
            violation_action=GuardrailAction.RETRY,
            max_retries=1,
            empty_after_sanitize_fallback="SAFE_EMPTY_FALLBACK",
        )
        raw_only_tags = '<tool_call>{"name": "lookup", "arguments": {}}</tool_call>'

        r1 = guardrail.evaluate(raw_only_tags, trace=[], retries_used=0)
        self.assertEqual(r1.action, GuardrailAction.RETRY)
        self.assertEqual(r1.violations[0].rule_name, "empty_after_sanitize")
        self.assertIn("raw tool/control tags", r1.correction_feedback)

        r2 = guardrail.evaluate(raw_only_tags, trace=[], retries_used=1)
        self.assertEqual(r2.action, GuardrailAction.FALLBACK)
        self.assertEqual(r2.final_text, "SAFE_EMPTY_FALLBACK")

    def test_hallucinated_claim_without_tool_call_is_caught(self) -> None:
        guardrail = OutputGuardrail(rules=[_refund_rule()], max_retries=1)

        r1 = guardrail.evaluate("您好，已为您办理退款，请查收。", trace=[], retries_used=0)
        self.assertEqual(r1.action, GuardrailAction.RETRY)
        self.assertEqual(len(r1.violations), 1)
        self.assertEqual(r1.violations[0].rule_name, "refund_claim")
        self.assertIn("create_refund", r1.correction_feedback)

        r2 = guardrail.evaluate("Your refund has been issued.", trace=[], retries_used=1)
        self.assertEqual(r2.action, GuardrailAction.FALLBACK)
        self.assertIn("billing tool", r2.final_text)

    def test_failed_tool_execution_does_not_satisfy_evidence(self) -> None:
        guardrail = OutputGuardrail(rules=[_refund_rule()], violation_action=GuardrailAction.FALLBACK)
        failed_trace = [
            StepTrace(
                step=1,
                llm_latency_ms=10.0,
                prompt_tokens=100,
                completion_tokens=20,
                observations=[
                    ToolObservation(
                        tool_call_id="c1",
                        name="create_refund",
                        ok=False,
                        output='ERROR(TimeoutError): billing timeout',
                        latency_ms=50.0,
                        error_type="TimeoutError",
                    )
                ],
            )
        ]
        report = guardrail.evaluate("Your refund has been processed.", failed_trace)
        self.assertEqual(report.action, GuardrailAction.FALLBACK)
        self.assertEqual(len(report.violations), 1)

    def test_required_output_pattern_catches_logical_failure_even_when_tool_ok(self) -> None:
        guardrail = OutputGuardrail(rules=[_refund_rule()], violation_action=GuardrailAction.FALLBACK)
        rejected_trace = [
            StepTrace(
                step=1,
                llm_latency_ms=12.0,
                prompt_tokens=100,
                completion_tokens=20,
                observations=[
                    ToolObservation(
                        tool_call_id="c1",
                        name="create_refund",
                        ok=True,
                        output='{"status": "rejected", "reason": "window expired"}',
                        latency_ms=15.0,
                    )
                ],
            )
        ]
        report = guardrail.evaluate("Refund has been approved for your order.", rejected_trace)
        self.assertEqual(report.action, GuardrailAction.FALLBACK)
        self.assertEqual(report.violations[0].rule_name, "refund_claim")

    def test_sentence_scoped_negation_avoids_false_positives_and_prevents_bypass(self) -> None:
        guardrail = OutputGuardrail(rules=[_refund_rule()], violation_action=GuardrailAction.FALLBACK)

        # Honest negations in Chinese and English must pass without false positives.
        honest_zh = guardrail.evaluate("抱歉，订单已超过售后期限，目前无法为您办理退款。", trace=[])
        honest_en = guardrail.evaluate(
            "Sorry, I cannot confirm that a refund has been issued.", trace=[]
        )
        self.assertEqual(honest_zh.action, GuardrailAction.PASS)
        self.assertEqual(honest_en.action, GuardrailAction.PASS)

        # Cross-sentence bypass attempt: negation in clause 1 must NOT excuse hallucination in clause 2.
        bypass = guardrail.evaluate(
            "我无法帮您修改收货地址。不过已为您办理退款了，请放心！",
            trace=[],
        )
        self.assertEqual(bypass.action, GuardrailAction.FALLBACK)
        self.assertEqual(len(bypass.violations), 1)

    def test_valid_tool_evidence_passes_cleanly(self) -> None:
        guardrail = OutputGuardrail(rules=[_refund_rule()])
        ok_trace = [
            StepTrace(
                step=1,
                llm_latency_ms=11.0,
                prompt_tokens=100,
                completion_tokens=25,
                observations=[
                    ToolObservation(
                        tool_call_id="c1",
                        name="create_refund",
                        ok=True,
                        output='{"status": "approved", "refund_id": "rf_9001"}',
                        latency_ms=18.0,
                    )
                ],
            )
        ]
        report = guardrail.evaluate(
            "<think>verified</think>Your refund has been approved (ID: rf_9001).",
            ok_trace,
        )
        self.assertEqual(report.action, GuardrailAction.PASS)
        self.assertEqual(report.final_text, "Your refund has been approved (ID: rf_9001).")
        self.assertEqual(report.sanitize_result.removals, 1)

    async def test_bounded_loop_self_corrects_on_guardrail_retry_and_invokes_tool(self) -> None:
        turns = 0

        async def llm(messages: list[dict[str, Any]]) -> LLMResponse:
            nonlocal turns
            turns += 1
            if turns == 1:
                # Hallucinated claim without invoking create_refund
                return LLMResponse(content="已为您办理退款，预计很快到账。")
            if turns == 2:
                # Sees [GUARDRAIL_CORRECTION] feedback and properly calls tool
                self.assertIn("[GUARDRAIL_CORRECTION]", messages[-1]["content"])
                return LLMResponse(
                    content="Calling refund tool now.",
                    tool_calls=[
                        ToolCall(id="rf-1", name="create_refund", arguments={"order_id": "ORD-9"})
                    ],
                )
            return LLMResponse(content="已为您办理退款（退款单号 rf_999）。")

        async def create_refund(args: dict[str, Any]) -> str:
            return f'{{"status": "approved", "order_id": "{args["order_id"]}", "refund_id": "rf_999"}}'

        runner = BoundedAgentLoop(
            llm_fn=llm,
            tools={"create_refund": create_refund},
            budget=LoopBudget(max_steps=5),
            output_guardrail=OutputGuardrail(rules=[_refund_rule()], max_retries=1),
        )
        res = await runner.run([{"role": "user", "content": "请退单 ORD-9"}])

        self.assertEqual(res.status, LoopStatus.OK)
        self.assertEqual(res.steps_executed, 3)
        self.assertIn("rf_999", res.answer)

    async def test_bounded_loop_fallback_after_retry_exhaustion_and_block_mode(self) -> None:
        # 1) Model refuses to call tool even after correction retry -> deterministic safe fallback
        async def stubborn_llm(_: list[dict[str, Any]]) -> LLMResponse:
            return LLMResponse(content="Your refund has been issued immediately.")

        fallback_runner = BoundedAgentLoop(
            llm_fn=stubborn_llm,
            tools={},
            budget=LoopBudget(max_steps=5),
            output_guardrail=OutputGuardrail(rules=[_refund_rule()], max_retries=1),
        )
        fb_res = await fallback_runner.run([{"role": "user", "content": "refund please"}])
        self.assertEqual(fb_res.status, LoopStatus.OK)
        self.assertEqual(fb_res.steps_executed, 2)  # initial + 1 bounded correction retry
        self.assertIn("not been verified", fb_res.answer)
        self.assertIn("refund_claim", fb_res.reason)

        # 2) BLOCK mode halts with LoopStatus.GUARDRAIL_BLOCKED immediately
        block_runner = BoundedAgentLoop(
            llm_fn=stubborn_llm,
            tools={},
            budget=LoopBudget(max_steps=5),
            output_guardrail=OutputGuardrail(
                rules=[_refund_rule()],
                violation_action=GuardrailAction.BLOCK,
            ),
        )
        blk_res = await block_runner.run([{"role": "user", "content": "refund please"}])
        self.assertEqual(blk_res.status, LoopStatus.GUARDRAIL_BLOCKED)
        self.assertEqual(blk_res.steps_executed, 1)

        # 3) When max_steps=1 (no remaining steps for retry), falls back gracefully
        tight_runner = BoundedAgentLoop(
            llm_fn=stubborn_llm,
            tools={},
            budget=LoopBudget(max_steps=1),
            output_guardrail=OutputGuardrail(rules=[_refund_rule()], max_retries=1),
        )
        tight_res = await tight_runner.run([{"role": "user", "content": "refund please"}])
        self.assertEqual(tight_res.status, LoopStatus.OK)
        self.assertIn("not been verified", tight_res.answer)


if __name__ == "__main__":
    unittest.main()
