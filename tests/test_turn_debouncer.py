"""Unit tests for TurnDebouncer dual-window coalescing, cancellation, and pluggable stores."""

from __future__ import annotations

import asyncio
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    DebounceConfig,
    InMemoryDebounceStore,
    TurnBatch,
    TurnDebouncer,
    TurnMessage,
    TurnOutcome,
    TurnOutcomeStatus,
)


class _SpyDebounceStore:
    """Custom DebounceStore protocol implementation recording method invocations."""

    def __init__(self) -> None:
        self._inner: InMemoryDebounceStore[str] = InMemoryDebounceStore()
        self.events: list[str] = []

    async def append(self, session_id: str, message: TurnMessage[str]) -> bool:
        self.events.append(f"append:{session_id}:{message.payload}")
        return await self._inner.append(session_id, message)

    async def drain(self, session_id: str) -> list[TurnMessage[str]]:
        items = await self._inner.drain(session_id)
        self.events.append(f"drain:{session_id}:{len(items)}")
        return items

    async def requeue_front(
        self,
        session_id: str,
        messages: Sequence[TurnMessage[str]],
    ) -> None:
        self.events.append(f"requeue_front:{session_id}:{len(messages)}")
        await self._inner.requeue_front(session_id, messages)

    async def peek_count(self, session_id: str) -> int:
        return await self._inner.peek_count(session_id)


class TestTurnDebouncer(unittest.IsolatedAsyncioTestCase):
    async def test_idle_window_coalesces_burst_messages_into_single_call(self) -> None:
        received_batches: list[TurnBatch[str]] = []

        async def handler(batch: TurnBatch[str]) -> str:
            received_batches.append(batch)
            return f"reply({len(batch.messages)}): {batch.joined_text(' | ')}"

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.06, max_wait_s=0.4),
        ) as debouncer:
            handles = []
            for part in ("hi", "my parcel arrived", "box is damaged", "order #42", "refund?"):
                handles.append(await debouncer.submit("sess-1", part))
                await asyncio.sleep(0.01)

            outcomes = await asyncio.gather(*(h.wait() for h in handles))

        self.assertEqual(len(received_batches), 1)
        self.assertEqual(
            [m.payload for m in received_batches[0].messages],
            ["hi", "my parcel arrived", "box is damaged", "order #42", "refund?"],
        )
        self.assertFalse(received_batches[0].recomputed)
        for out in outcomes:
            self.assertEqual(out.status, TurnOutcomeStatus.COMPLETED)
            self.assertEqual(out.generation_id, 1)
            self.assertEqual(out.batch_size, 5)
            self.assertIn("order #42", out.result or "")

        stats = debouncer.stats()
        self.assertEqual(stats.enqueued_messages, 5)
        self.assertEqual(stats.batches_dispatched, 1)
        self.assertEqual(stats.batches_completed, 1)
        self.assertEqual(stats.active_sessions, 0)

    async def test_max_wait_s_prevents_starvation_under_continuous_typing(self) -> None:
        batches: list[TurnBatch[str]] = []

        async def handler(batch: TurnBatch[str]) -> int:
            batches.append(batch)
            return len(batch.messages)

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(
                idle_window_s=0.08,
                max_wait_s=0.14,
                cancel_in_flight=False,
            ),
        ) as debouncer:
            handles = []
            # Send 6 messages every 40ms (total 240ms > max_wait_s 140ms) so idle timer
            # keeps getting pushed back, forcing max_wait_s to flush an early batch.
            for i in range(6):
                handles.append(await debouncer.submit("sess-typing", f"m{i}"))
                await asyncio.sleep(0.04)

            outcomes = await asyncio.gather(*(h.wait() for h in handles))

        self.assertGreaterEqual(len(batches), 2)
        flattened = [m.payload for b in batches for m in b.messages]
        self.assertEqual(flattened, [f"m{i}" for i in range(6)])
        self.assertTrue(all(o.status == TurnOutcomeStatus.COMPLETED for o in outcomes))

    async def test_in_flight_cancellation_requeues_in_order_and_marks_old_handles_superseded(
        self,
    ) -> None:
        g1_started = asyncio.Event()
        g1_cancelled = asyncio.Event()
        seen_batches: list[TurnBatch[str]] = []

        async def handler(batch: TurnBatch[str]) -> str:
            seen_batches.append(batch)
            if batch.generation_id == 1:
                g1_started.set()
                try:
                    await asyncio.sleep(5.0)
                    return "stale-g1"
                except asyncio.CancelledError:
                    g1_cancelled.set()
                    raise
            return f"final-g{batch.generation_id}:{batch.joined_text(' + ')}"

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.03, max_wait_s=0.3, cancel_in_flight=True),
        ) as debouncer:
            h1 = await debouncer.submit("sess-preempt", "first")
            h2 = await debouncer.submit("sess-preempt", "second")

            await asyncio.wait_for(g1_started.wait(), timeout=1.0)

            # New message arrives mid-flight -> preempts G1 and requeues G1 messages ahead of "third"
            h3 = await debouncer.submit("sess-preempt", "third")

            o1 = await asyncio.wait_for(h1.wait(), timeout=1.0)
            o2 = await asyncio.wait_for(h2.wait(), timeout=1.0)
            await asyncio.wait_for(g1_cancelled.wait(), timeout=1.0)
            o3 = await asyncio.wait_for(h3.wait(), timeout=1.0)

        self.assertEqual(o1.status, TurnOutcomeStatus.SUPERSEDED)
        self.assertEqual(o1.generation_id, 1)
        self.assertEqual(o1.superseded_by_generation, 2)
        self.assertEqual(o2.status, TurnOutcomeStatus.SUPERSEDED)
        self.assertEqual(o2.superseded_by_generation, 2)

        self.assertEqual(o3.status, TurnOutcomeStatus.COMPLETED)
        self.assertEqual(o3.generation_id, 2)
        self.assertTrue(o3.recomputed)
        self.assertEqual(o3.batch_size, 3)
        self.assertEqual(o3.result, "final-g2:first + second + third")

        self.assertEqual(len(seen_batches), 2)
        self.assertEqual(
            [m.payload for m in seen_batches[1].messages],
            ["first", "second", "third"],
        )
        self.assertTrue(seen_batches[1].recomputed)

        stats = debouncer.stats()
        self.assertEqual(stats.in_flight_cancelled, 1)
        self.assertEqual(stats.merged_recomputes, 1)
        self.assertEqual(stats.superseded_handles, 2)

    async def test_per_session_strict_serialization_waits_for_cancelled_cleanup(self) -> None:
        g1_entered = asyncio.Event()
        active = 0
        peak_active = 0
        events: list[str] = []

        async def handler(batch: TurnBatch[str]) -> str:
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            events.append(f"start:g{batch.generation_id}")
            try:
                if batch.generation_id == 1:
                    g1_entered.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        # Simulate async rollback/cleanup before yielding control to G2
                        await asyncio.sleep(0.06)
                        events.append("cleaned:g1")
                        raise
                await asyncio.sleep(0.01)
                events.append(f"done:g{batch.generation_id}")
                return batch.joined_text(",")
            finally:
                active -= 1

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.2, cancel_in_flight=True),
        ) as debouncer:
            h1 = await debouncer.submit("sess-serial", "a")
            await asyncio.wait_for(g1_entered.wait(), timeout=1.0)
            h2 = await debouncer.submit("sess-serial", "b")

            o1 = await h1.wait()
            o2 = await h2.wait()

        self.assertEqual(o1.status, TurnOutcomeStatus.SUPERSEDED)
        self.assertEqual(o2.status, TurnOutcomeStatus.COMPLETED)
        self.assertEqual(o2.result, "a,b")
        self.assertEqual(peak_active, 1)
        self.assertEqual(events, ["start:g1", "cleaned:g1", "start:g2", "done:g2"])

    async def test_non_preemptive_mode_queues_next_batch_until_active_completes(self) -> None:
        g1_started = asyncio.Event()
        release_g1 = asyncio.Event()
        batches: list[TurnBatch[str]] = []

        async def handler(batch: TurnBatch[str]) -> str:
            batches.append(batch)
            if batch.generation_id == 1:
                g1_started.set()
                await release_g1.wait()
            return f"g{batch.generation_id}:{batch.joined_text(',')}"

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.2, cancel_in_flight=False),
        ) as debouncer:
            h1 = await debouncer.submit("sess-queue", "one")
            await asyncio.wait_for(g1_started.wait(), timeout=1.0)
            h2 = await debouncer.submit("sess-queue", "two")
            await asyncio.sleep(0.05)  # Timer for G2 fires while G1 is still running
            release_g1.set()

            o1 = await h1.wait()
            o2 = await h2.wait()

        self.assertEqual(o1.status, TurnOutcomeStatus.COMPLETED)
        self.assertEqual(o1.result, "g1:one")
        self.assertEqual(o2.status, TurnOutcomeStatus.COMPLETED)
        self.assertEqual(o2.result, "g2:two")
        self.assertFalse(o2.recomputed)
        self.assertEqual(len(batches), 2)

    async def test_msg_id_idempotent_deduplication_and_bounded_window(self) -> None:
        seen_payloads: list[list[str]] = []

        async def handler(batch: TurnBatch[str]) -> int:
            seen_payloads.append([m.payload for m in batch.messages])
            return len(batch.messages)

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(
                idle_window_s=0.03,
                max_wait_s=0.2,
                max_dedup_ids_per_session=2,
            ),
        ) as debouncer:
            h1 = await debouncer.submit("s-dup", "hello", msg_id="m-1")
            h1_dup = await debouncer.submit("s-dup", "hello-retry", msg_id="m-1")
            h2 = await debouncer.submit("s-dup", "world", msg_id="m-2")

            self.assertFalse(h1.deduped)
            self.assertTrue(h1_dup.deduped)
            dup_out = await h1_dup.wait()
            self.assertEqual(dup_out.status, TurnOutcomeStatus.DEDUPED)

            o1, o2 = await asyncio.gather(h1.wait(), h2.wait())
            self.assertEqual(o1.batch_size, 2)
            self.assertEqual(o2.batch_size, 2)

            # Evict m-1 from bounded dedup cache (size=2) by adding m-3, then re-submitting m-1 succeeds
            h3 = await debouncer.submit("s-dup", "third", msg_id="m-3")
            await h3.wait()
            h1_reaccepted = await debouncer.submit("s-dup", "hello-new", msg_id="m-1")
            self.assertFalse(h1_reaccepted.deduped)
            o_new = await h1_reaccepted.wait()
            self.assertEqual(o_new.status, TurnOutcomeStatus.COMPLETED)

        self.assertEqual(seen_payloads[0], ["hello", "world"])
        self.assertEqual(debouncer.stats().deduped_messages, 1)

    async def test_different_sessions_execute_concurrently(self) -> None:
        both_running = asyncio.Event()
        active = 0
        peak = 0

        async def handler(batch: TurnBatch[str]) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_running.set()
            try:
                await asyncio.wait_for(both_running.wait(), timeout=1.0)
                return batch.session_id
            finally:
                active -= 1

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.2),
        ) as debouncer:
            ha = await debouncer.submit("sess-A", "x")
            hb = await debouncer.submit("sess-B", "y")
            oa, ob = await asyncio.gather(ha.wait(), hb.wait())

        self.assertEqual(peak, 2)
        self.assertEqual((oa.result, ob.result), ("sess-A", "sess-B"))

    async def test_handler_exception_returns_failed_outcome_without_poisoning_session(self) -> None:
        calls = 0

        async def flaky_handler(batch: TurnBatch[str]) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient upstream failure")
            return f"recovered:{batch.joined_text()}"

        async with TurnDebouncer(
            flaky_handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.2),
        ) as debouncer:
            h1 = await debouncer.submit("sess-err", "bad")
            o1 = await h1.wait()
            self.assertEqual(o1.status, TurnOutcomeStatus.FAILED)
            self.assertIsInstance(o1.error, RuntimeError)

            h2 = await debouncer.submit("sess-err", "good")
            o2 = await h2.wait()
            self.assertEqual(o2.status, TurnOutcomeStatus.COMPLETED)
            self.assertEqual(o2.result, "recovered:good")

    async def test_custom_pluggable_store_and_on_result_callback(self) -> None:
        spy_store = _SpyDebounceStore()
        callback_records: list[tuple[int, TurnOutcomeStatus]] = []
        g1_started = asyncio.Event()

        async def handler(batch: TurnBatch[str]) -> str:
            if batch.generation_id == 1:
                g1_started.set()
                await asyncio.sleep(5.0)
            return batch.joined_text("/")

        async def on_result(batch: TurnBatch[str], outcome: TurnOutcome[str]) -> None:
            callback_records.append((batch.generation_id, outcome.status))

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.2),
            store=spy_store,
            on_result=on_result,
        ) as debouncer:
            h1 = await debouncer.submit("s-custom", "p1")
            await asyncio.wait_for(g1_started.wait(), timeout=1.0)
            h2 = await debouncer.submit("s-custom", "p2")
            await h1.wait()
            o2 = await h2.wait()

        self.assertEqual(o2.result, "p1/p2")
        self.assertIn("requeue_front:s-custom:1", spy_store.events)
        self.assertEqual(callback_records, [(2, TurnOutcomeStatus.COMPLETED)])

    async def test_aclose_cancels_pending_and_in_flight_cleanly(self) -> None:
        started = asyncio.Event()

        async def slow_handler(_: TurnBatch[str]) -> str:
            started.set()
            await asyncio.sleep(10.0)
            return "never"

        debouncer = TurnDebouncer(
            slow_handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.5),
        )
        h_in_flight = await debouncer.submit("s-run", "running")
        await asyncio.wait_for(started.wait(), timeout=1.0)
        h_pending = await debouncer.submit("s-wait", "buffered")

        await debouncer.aclose()

        o_run = await h_in_flight.wait()
        o_wait = await h_pending.wait()
        self.assertEqual(o_run.status, TurnOutcomeStatus.CANCELLED)
        self.assertEqual(o_wait.status, TurnOutcomeStatus.CANCELLED)

        with self.assertRaises(RuntimeError):
            await debouncer.submit("s-after", "nope")

    async def test_chained_in_flight_preemptions_preserve_all_messages_in_order(self) -> None:
        g1_started = asyncio.Event()
        g2_started = asyncio.Event()

        async def handler(batch: TurnBatch[str]) -> str:
            if batch.generation_id == 1:
                g1_started.set()
                await asyncio.sleep(5.0)
            elif batch.generation_id == 2:
                g2_started.set()
                await asyncio.sleep(5.0)
            return batch.joined_text(" -> ")

        async with TurnDebouncer(
            handler,
            config=DebounceConfig(idle_window_s=0.02, max_wait_s=0.3, cancel_in_flight=True),
        ) as debouncer:
            h1 = await debouncer.submit("s-chain", "m1")
            await asyncio.wait_for(g1_started.wait(), timeout=1.0)
            h2 = await debouncer.submit("s-chain", "m2")
            await asyncio.wait_for(g2_started.wait(), timeout=1.0)
            h3 = await debouncer.submit("s-chain", "m3")

            o1, o2, o3 = await asyncio.gather(h1.wait(), h2.wait(), h3.wait())

        self.assertEqual(o1.status, TurnOutcomeStatus.SUPERSEDED)
        self.assertEqual(o1.superseded_by_generation, 2)
        self.assertEqual(o2.status, TurnOutcomeStatus.SUPERSEDED)
        self.assertEqual(o2.superseded_by_generation, 3)
        self.assertEqual(o3.status, TurnOutcomeStatus.COMPLETED)
        self.assertEqual(o3.generation_id, 3)
        self.assertEqual(o3.result, "m1 -> m2 -> m3")
        self.assertTrue(o3.recomputed)
        self.assertEqual(debouncer.stats().in_flight_cancelled, 2)


if __name__ == "__main__":
    unittest.main()
