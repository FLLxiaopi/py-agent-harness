"""Tests for PrefixCacheContextAssembler prefix stability and tool-turn atomicity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import PrefixCacheContextAssembler  # noqa: E402


class TestPrefixCacheContextAssembler(unittest.TestCase):
    def test_static_prefix_hash_remains_identical_across_budgets(self) -> None:
        assembler = PrefixCacheContextAssembler(token_counter=lambda _: 10)
        static_sys = {"role": "system", "content": "Immutable system instructions + 4 meta-tools"}
        history = [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "reply 1"},
            {"role": "user", "content": "turn 2"},
            {"role": "assistant", "content": "reply 2"},
        ]
        tail = [{"role": "user", "content": "current question"}]

        r_wide = assembler.assemble(static_sys, history, tail, max_tokens=200)
        r_tight = assembler.assemble(static_sys, history, tail, max_tokens=40)

        self.assertEqual(r_wide.static_prefix_hash, r_tight.static_prefix_hash)
        self.assertEqual(r_wide.messages[0], static_sys)
        self.assertEqual(r_tight.messages[0], static_sys)
        self.assertEqual(len(r_wide.messages), 6)
        self.assertEqual(len(r_tight.messages), 4)  # system + turn2 + reply2 + tail
        self.assertEqual(r_tight.dropped_messages, 2)

    def test_atomic_tool_turn_is_never_split(self) -> None:
        assembler = PrefixCacheContextAssembler(token_counter=lambda _: 10)
        static_sys = {"role": "system", "content": "S"}
        history = [
            {"role": "user", "content": "q1"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "t1"}, {"id": "c2", "name": "t2"}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
            {"role": "assistant", "content": "final1"},
        ]
        tail = [{"role": "user", "content": "q2"}]

        # Budget = 40: system(10) + tail(10) leaves 20 for history.
        # "final1" takes 10 (remaining 10). Atomic tool group takes 30 -> cannot fit -> drop whole group + q1!
        res = assembler.assemble(static_sys, history, tail, max_tokens=40)
        roles = [m["role"] for m in res.messages]
        self.assertEqual(roles, ["system", "assistant", "user"])
        self.assertEqual(res.dropped_messages, 4)  # q1 + assistant(tool_calls) + 2 tool msgs
        self.assertEqual(res.dropped_groups, 2)

        # Budget = 60: leaves 40 for history -> fits final1(10) + full atomic tool group(30)!
        res_fit = assembler.assemble(static_sys, history, tail, max_tokens=60)
        roles_fit = [m["role"] for m in res_fit.messages]
        self.assertEqual(roles_fit, ["system", "assistant", "tool", "tool", "assistant", "user"])
        self.assertEqual(res_fit.dropped_messages, 1)  # only q1 dropped

    def test_invalid_budget_raises_value_error(self) -> None:
        assembler = PrefixCacheContextAssembler()
        with self.assertRaises(ValueError):
            assembler.assemble({"role": "system", "content": "S"}, [], [], max_tokens=0)


if __name__ == "__main__":
    unittest.main()
