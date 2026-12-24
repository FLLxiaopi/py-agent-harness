"""Cancellation-safe asynchronous Singleflight primitive.

Deduplicates concurrent in-flight async calls sharing the same key:
- Only one underlying coroutine executes for N concurrent callers.
- Cancelling one waiter never cascades to other active waiters.
- Cancelling *all* waiters cleanly cancels the underlying task (no leaked tasks).
- Exceptions are propagated to current waiters and never cached for future callers.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class SingleflightStats:
    """Observable counters for AsyncSingleflight."""

    total_calls: int
    executions: int
    deduped_calls: int
    cancellations: int
    in_flight_keys: int


@dataclass(slots=True)
class _Flight:
    task: asyncio.Task[Any]
    waiters: int = 0


class AsyncSingleflight:
    """Deduplicate concurrent async operations by key with reference-counted cancellation.

    Because single-threaded asyncio only yields at ``await`` points, flight registration
    and waiter reference-count cleanup are kept completely synchronous so cancellation
    during ``finally`` can never corrupt the in-flight table.
    """

    def __init__(self) -> None:
        self._in_flight: dict[str, _Flight] = {}
        self._total_calls = 0
        self._executions = 0
        self._deduped_calls = 0
        self._cancellations = 0

    def stats(self) -> SingleflightStats:
        """Return a snapshot of deduplication counters."""
        return SingleflightStats(
            total_calls=self._total_calls,
            executions=self._executions,
            deduped_calls=self._deduped_calls,
            cancellations=self._cancellations,
            in_flight_keys=len(self._in_flight),
        )

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> T:
        """Execute ``fn()`` at most once concurrently for ``key`` and share its result."""
        self._total_calls += 1
        flight = self._in_flight.get(key)
        if flight is None or flight.task.done():
            task: asyncio.Task[Any] = asyncio.create_task(fn(), name=f"sf:{key}")
            flight = _Flight(task=task, waiters=1)
            self._in_flight[key] = flight
            self._executions += 1

            def _cleanup(
                done_task: asyncio.Task[Any],
                k: str = key,
                f: _Flight = flight,
            ) -> None:
                if self._in_flight.get(k) is f:
                    del self._in_flight[k]
                # Retrieve exception flag so abandoned/cancelled flights never emit
                # "Task exception was never retrieved" warnings on GC.
                if not done_task.cancelled():
                    done_task.exception()

            task.add_done_callback(_cleanup)
        else:
            flight.waiters += 1
            self._deduped_calls += 1

        cancelled = False
        try:
            return await asyncio.shield(flight.task)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            self._release_waiter(key, flight, cancelled=cancelled)

    def _release_waiter(self, key: str, flight: _Flight, *, cancelled: bool) -> None:
        flight.waiters = max(0, flight.waiters - 1)
        if cancelled and flight.waiters == 0 and not flight.task.done():
            if self._in_flight.get(key) is flight:
                del self._in_flight[key]
            self._cancellations += 1
            flight.task.cancel()
