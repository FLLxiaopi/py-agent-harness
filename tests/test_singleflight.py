"""Tests for AsyncSingleflight deduplication, cancellation safety, and error propagation."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import AsyncSingleflight  # noqa: E402


class TestAsyncSingleflight(unittest.IsolatedAsyncioTestCase):
    async def test_deduplicates_50_concurrent_callers(self) -> None:
        sf = AsyncSingleflight()
        calls = 0

        async def expensive() -> str:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return "shared-value"

        results = await asyncio.gather(*(sf.do("k1", expensive) for _ in range(50)))
        self.assertEqual(results, ["shared-value"] * 50)
        self.assertEqual(calls, 1)

        stats = sf.stats()
        self.assertEqual(stats.total_calls, 50)
        self.assertEqual(stats.executions, 1)
        self.assertEqual(stats.deduped_calls, 49)
        self.assertEqual(stats.in_flight_keys, 0)

    async def test_single_waiter_cancel_does_not_cancel_peers(self) -> None:
        sf = AsyncSingleflight()
        started = asyncio.Event()
        release = asyncio.Event()
        underlying_cancelled = False

        async def slow_op() -> str:
            nonlocal underlying_cancelled
            started.set()
            try:
                await release.wait()
                return "survived"
            except asyncio.CancelledError:
                underlying_cancelled = True
                raise

        t1 = asyncio.create_task(sf.do("shared", slow_op))
        t2 = asyncio.create_task(sf.do("shared", slow_op))
        await started.wait()
        await asyncio.sleep(0)

        t1.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t1

        release.set()
        self.assertEqual(await t2, "survived")
        self.assertFalse(underlying_cancelled)
        self.assertEqual(sf.stats().cancellations, 0)

    async def test_all_waiters_cancelled_cancels_underlying_task(self) -> None:
        sf = AsyncSingleflight()
        started = asyncio.Event()
        underlying_cancelled = asyncio.Event()

        async def never_finishes() -> str:
            started.set()
            try:
                await asyncio.sleep(30)
                return "never"
            except asyncio.CancelledError:
                underlying_cancelled.set()
                raise

        t1 = asyncio.create_task(sf.do("abandon", never_finishes))
        t2 = asyncio.create_task(sf.do("abandon", never_finishes))
        await started.wait()
        await asyncio.sleep(0)

        t1.cancel()
        t2.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t1
        with self.assertRaises(asyncio.CancelledError):
            await t2

        await asyncio.wait_for(underlying_cancelled.wait(), timeout=1.0)
        stats = sf.stats()
        self.assertEqual(stats.cancellations, 1)
        self.assertEqual(stats.in_flight_keys, 0)

    async def test_exception_propagates_and_is_not_cached(self) -> None:
        sf = AsyncSingleflight()
        attempt = 0

        async def flaky() -> str:
            nonlocal attempt
            attempt += 1
            await asyncio.sleep(0.02)
            if attempt == 1:
                raise RuntimeError("transient-boom")
            return "recovered"

        outcomes = await asyncio.gather(
            *(sf.do("retry-key", flaky) for _ in range(5)),
            return_exceptions=True,
        )
        self.assertEqual(len(outcomes), 5)
        for item in outcomes:
            self.assertIsInstance(item, RuntimeError)
            self.assertIn("transient-boom", str(item))

        # Next call must retry freshly rather than returning cached failure
        self.assertEqual(await sf.do("retry-key", flaky), "recovered")
        self.assertEqual(attempt, 2)
        self.assertEqual(sf.stats().executions, 2)

    async def test_distinct_keys_execute_in_parallel(self) -> None:
        sf = AsyncSingleflight()
        gate = asyncio.Event()
        entered = 0

        async def barrier(val: str) -> str:
            nonlocal entered
            entered += 1
            if entered == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=1.0)
            return val

        res = await asyncio.gather(
            sf.do("a", lambda: barrier("A")),
            sf.do("b", lambda: barrier("B")),
        )
        self.assertEqual(res, ["A", "B"])


if __name__ == "__main__":
    unittest.main()
