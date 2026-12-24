"""Prefix-cache-friendly token budget assembler for multi-turn Agent contexts.

Design invariants:
1. ``messages[0]`` (static system prompt + fixed meta-tool definitions) is kept
   byte-for-byte immutable so LLM inference engines maintain KV Prefix Cache hits.
2. Dynamic evidence / RAG snippets / current turn always reside at the tail.
3. Historical turns are pruned oldest-first while preserving tool-call atomicity:
   an ``assistant`` message containing ``tool_calls`` and all immediately following
   ``tool`` result messages form an indivisible group (never leaving orphaned
   ``tool`` messages that cause provider HTTP 400 errors).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Deterministic, zero-dependency token estimator (ASCII + CJK aware).

    Callers in production can inject ``tiktoken`` or a provider tokenizer via
    ``PrefixCacheContextAssembler(token_counter=...)``.
    """
    serialized = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    ascii_chars = sum(1 for ch in serialized if ord(ch) < 128)
    non_ascii_chars = len(serialized) - ascii_chars
    # Rough rule of thumb: ~4 ASCII chars/token, ~1.5 CJK chars/token, +4 framing overhead
    return 4 + (ascii_chars + 3) // 4 + int(non_ascii_chars * 0.7 + 0.99)


def _hash_message(message: dict[str, Any]) -> str:
    canonical = json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class AssembledContext:
    """Result returned by PrefixCacheContextAssembler."""

    messages: list[dict[str, Any]]
    total_tokens: int
    dropped_messages: int
    dropped_groups: int
    static_prefix_hash: str


class PrefixCacheContextAssembler:
    """Assemble LLM message lists without breaking KV Prefix Cache or tool-call atomicity."""

    def __init__(
        self,
        token_counter: Callable[[dict[str, Any]], int] | None = None,
    ) -> None:
        self._count = token_counter or estimate_message_tokens

    def assemble(
        self,
        static_system: dict[str, Any],
        history: list[dict[str, Any]],
        dynamic_tail: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> AssembledContext:
        """Pack static prefix + newest atomic history groups + dynamic tail under ``max_tokens``."""
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        static_cost = self._count(static_system)
        tail_cost = sum(self._count(m) for m in dynamic_tail)
        remaining = max(0, max_tokens - static_cost - tail_cost)

        groups = self._group_atomic_turns(history)
        kept_groups_rev: list[list[dict[str, Any]]] = []
        used_history = 0
        dropped_groups = 0
        dropped_messages = 0

        # Greedy retention from newest to oldest to keep contiguous suffix intact
        stopped = False
        for group in reversed(groups):
            if stopped:
                dropped_groups += 1
                dropped_messages += len(group)
                continue
            group_cost = sum(self._count(m) for m in group)
            if used_history + group_cost <= remaining:
                kept_groups_rev.append(group)
                used_history += group_cost
            else:
                stopped = True
                dropped_groups += 1
                dropped_messages += len(group)

        kept_history: list[dict[str, Any]] = []
        for group in reversed(kept_groups_rev):
            kept_history.extend(group)

        messages = [static_system, *kept_history, *dynamic_tail]
        return AssembledContext(
            messages=messages,
            total_tokens=static_cost + used_history + tail_cost,
            dropped_messages=dropped_messages,
            dropped_groups=dropped_groups,
            static_prefix_hash=_hash_message(static_system),
        )

    @staticmethod
    def _group_atomic_turns(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Partition history into indivisible groups (assistant+tool_calls + following tool outputs)."""
        groups: list[list[dict[str, Any]]] = []
        i = 0
        n = len(history)
        while i < n:
            msg = history[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                group = [msg]
                i += 1
                while i < n and history[i].get("role") == "tool":
                    group.append(history[i])
                    i += 1
                groups.append(group)
            else:
                groups.append([msg])
                i += 1
        return groups
