"""Dual-window asynchronous turn debouncer with in-flight cancellation and recompute.

Solves bursty multi-message user input and duplicate webhook deliveries in conversational
and event-driven AI Agents using pure Python ``asyncio`` standard library primitives:

- **Dual time-window control**: flushes when ``idle_window_s`` elapses after the latest
  message OR when ``max_wait_s`` elapses from the first message in the batch (anti-starvation).
- **In-flight cancellation & merged recompute**: when a new message arrives while a
  previous batch for the same ``session_id`` is still executing, the in-flight task is
  cancelled, its unfinished messages are atomically requeued to the front in original
  order, ``generation_id`` advances, and old callers immediately observe ``SUPERSEDED``.
- **Strict per-session serialization**: a new generation waits for the cancelled
  generation to finish cleanup (bounded by ``cancel_drain_timeout_s``) before running.
- **Pluggable ``DebounceStore`` protocol**: ships with an in-memory store with bounded
  per-session ``msg_id`` deduplication; swap in Redis/SQLite for multi-worker deployments.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class TurnOutcomeStatus(str, Enum):
    """Terminal delivery status for a submitted turn handle."""

    COMPLETED = "COMPLETED"
    SUPERSEDED = "SUPERSEDED"
    DEDUPED = "DEDUPED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True, slots=True)
class DebounceConfig:
    """Timing and cancellation policies for ``TurnDebouncer``."""

    idle_window_s: float = 0.5
    max_wait_s: float = 2.5
    cancel_in_flight: bool = True
    cancel_drain_timeout_s: float = 2.0
    max_dedup_ids_per_session: int = 256

    def __post_init__(self) -> None:
        if self.idle_window_s < 0:
            raise ValueError("idle_window_s must be >= 0")
        if self.max_wait_s < 0:
            raise ValueError("max_wait_s must be >= 0")
        if self.max_wait_s < self.idle_window_s:
            raise ValueError("max_wait_s must be >= idle_window_s")
        if self.cancel_drain_timeout_s <= 0:
            raise ValueError("cancel_drain_timeout_s must be > 0")
        if self.max_dedup_ids_per_session < 0:
            raise ValueError("max_dedup_ids_per_session must be >= 0")


@dataclass(frozen=True, slots=True)
class TurnMessage(Generic[T]):
    """Single inbound message buffered for debounced batch execution."""

    payload: T
    msg_id: str | None = None
    received_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TurnBatch(Generic[T]):
    """Aggregated ordered batch passed to the session turn handler."""

    session_id: str
    generation_id: int
    messages: tuple[TurnMessage[T], ...]
    first_received_at: float
    flushed_at: float
    recomputed: bool = False

    def joined_text(self, sep: str = "\n") -> str:
        """Join message payloads as text in arrival order."""
        return sep.join(str(m.payload) for m in self.messages)


@dataclass(frozen=True, slots=True)
class TurnOutcome(Generic[R]):
    """Deterministic outcome delivered to each ``TurnHandle``."""

    status: TurnOutcomeStatus
    session_id: str
    generation_id: int
    batch_size: int = 0
    result: R | None = None
    error: BaseException | None = None
    superseded_by_generation: int | None = None
    recomputed: bool = False


@dataclass(frozen=True, slots=True)
class TurnHandle(Generic[R]):
    """Caller handle returned by ``TurnDebouncer.submit()``."""

    session_id: str
    generation_id: int
    deduped: bool
    _future: asyncio.Future[TurnOutcome[R]]

    def done(self) -> bool:
        """Return whether the handle already resolved to a terminal outcome."""
        return self._future.done()

    async def wait(self) -> TurnOutcome[R]:
        """Await the deterministic outcome without cancelling sibling handles."""
        return await asyncio.shield(self._future)


@dataclass(frozen=True, slots=True)
class DebouncerStats:
    """Observable counters for ``TurnDebouncer``."""

    enqueued_messages: int
    deduped_messages: int
    batches_dispatched: int
    batches_completed: int
    in_flight_cancelled: int
    merged_recomputes: int
    superseded_handles: int
    active_sessions: int


class DebounceStore(Protocol[T]):
    """Pluggable storage contract backing ``TurnDebouncer``.

    Production multi-worker deployments can implement this protocol over Redis
    (e.g., Lua list + bounded dedup set) without changing orchestration code.
    """

    async def append(self, session_id: str, message: TurnMessage[T]) -> bool:
        """Append ``message`` if ``msg_id`` has not been seen; return ``False`` on duplicate."""
        ...

    async def drain(self, session_id: str) -> list[TurnMessage[T]]:
        """Atomically pop and return all buffered messages for ``session_id`` in order."""
        ...

    async def requeue_front(self, session_id: str, messages: Sequence[TurnMessage[T]]) -> None:
        """Prepend unfinished messages back to the front of ``session_id`` buffer."""
        ...

    async def peek_count(self, session_id: str) -> int:
        """Return the number of currently buffered messages for ``session_id``."""
        ...


class InMemoryDebounceStore(Generic[T]):
    """Default zero-dependency in-memory ``DebounceStore`` with bounded ``msg_id`` dedup."""

    def __init__(self, *, max_dedup_ids_per_session: int = 256) -> None:
        self._max_dedup = max(0, max_dedup_ids_per_session)
        self._buffers: dict[str, list[TurnMessage[T]]] = {}
        self._seen_ids: dict[str, dict[str, None]] = {}

    async def append(self, session_id: str, message: TurnMessage[T]) -> bool:
        if message.msg_id is not None and self._max_dedup > 0:
            seen = self._seen_ids.setdefault(session_id, {})
            if message.msg_id in seen:
                return False
            seen[message.msg_id] = None
            while len(seen) > self._max_dedup:
                seen.pop(next(iter(seen)))
        self._buffers.setdefault(session_id, []).append(message)
        return True

    async def drain(self, session_id: str) -> list[TurnMessage[T]]:
        items = self._buffers.pop(session_id, [])
        return items

    async def requeue_front(self, session_id: str, messages: Sequence[TurnMessage[T]]) -> None:
        if not messages:
            return
        existing = self._buffers.get(session_id, [])
        self._buffers[session_id] = [*messages, *existing]

    async def peek_count(self, session_id: str) -> int:
        return len(self._buffers.get(session_id, ()))


@dataclass(slots=True)
class _SessionState(Generic[T, R]):
    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    exec_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_callers: int = 0
    generation: int = 0
    pending_gen: int = 0
    first_msg_at: float | None = None
    pending_futures: list[asyncio.Future[TurnOutcome[R]]] = field(default_factory=list)
    timer_handle: asyncio.TimerHandle | None = None
    flush_ready: bool = False
    recompute_pending: bool = False
    in_flight_task: asyncio.Task[None] | None = None
    in_flight_gen: int = 0
    in_flight_messages: list[TurnMessage[T]] = field(default_factory=list)
    in_flight_futures: list[asyncio.Future[TurnOutcome[R]]] = field(default_factory=list)
    cancelling_task: asyncio.Task[None] | None = None


TurnHandler = Callable[[TurnBatch[T]], Awaitable[R]]
ResultCallback = Callable[[TurnBatch[T], TurnOutcome[R]], Awaitable[None] | None]


class TurnDebouncer(Generic[T, R]):
    """Coalesce rapid per-session messages with dual-window control and in-flight preemption."""

    def __init__(
        self,
        handler: TurnHandler[T, R],
        *,
        config: DebounceConfig | None = None,
        store: DebounceStore[T] | None = None,
        on_result: ResultCallback[T, R] | None = None,
    ) -> None:
        self._handler = handler
        self._config = config or DebounceConfig()
        self._store: DebounceStore[T] = (
            store
            if store is not None
            else InMemoryDebounceStore(
                max_dedup_ids_per_session=self._config.max_dedup_ids_per_session
            )
        )
        self._on_result = on_result
        self._sessions: dict[str, _SessionState[T, R]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

        self._enqueued_messages = 0
        self._deduped_messages = 0
        self._batches_dispatched = 0
        self._batches_completed = 0
        self._in_flight_cancelled = 0
        self._merged_recomputes = 0
        self._superseded_handles = 0

    async def __aenter__(self) -> TurnDebouncer[T, R]:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    def stats(self) -> DebouncerStats:
        """Return a snapshot of debouncer counters."""
        return DebouncerStats(
            enqueued_messages=self._enqueued_messages,
            deduped_messages=self._deduped_messages,
            batches_dispatched=self._batches_dispatched,
            batches_completed=self._batches_completed,
            in_flight_cancelled=self._in_flight_cancelled,
            merged_recomputes=self._merged_recomputes,
            superseded_handles=self._superseded_handles,
            active_sessions=len(self._sessions),
        )

    async def submit(
        self,
        session_id: str,
        payload: T,
        *,
        msg_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TurnHandle[R]:
        """Buffer an inbound message for ``session_id`` and return its resolution handle."""
        if self._closed:
            raise RuntimeError("TurnDebouncer is closed")

        loop = asyncio.get_running_loop()
        now = loop.time()

        # Acquire a live session state atomically so concurrent eviction can never orphan a caller.
        while True:
            state = self._sessions.get(session_id)
            if state is None:
                state = _SessionState()
                self._sessions[session_id] = state
            state.active_callers += 1
            try:
                async with state.state_lock:
                    if self._closed:
                        raise RuntimeError("TurnDebouncer is closed")
                    if self._sessions.get(session_id) is not state:
                        continue
                    return await self._submit_locked(
                        loop=loop,
                        now=now,
                        session_id=session_id,
                        state=state,
                        payload=payload,
                        msg_id=msg_id,
                        metadata=metadata,
                    )
            finally:
                state.active_callers -= 1

    async def _submit_locked(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        now: float,
        session_id: str,
        state: _SessionState[T, R],
        payload: T,
        msg_id: str | None,
        metadata: dict[str, Any] | None,
    ) -> TurnHandle[R]:
        msg = TurnMessage(
            payload=payload,
            msg_id=msg_id,
            received_at=now,
            metadata=dict(metadata) if metadata else {},
        )
        accepted = await self._store.append(session_id, msg)
        if not accepted:
            self._deduped_messages += 1
            dedup_fut: asyncio.Future[TurnOutcome[R]] = loop.create_future()
            dedup_fut.set_result(
                TurnOutcome(
                    status=TurnOutcomeStatus.DEDUPED,
                    session_id=session_id,
                    generation_id=state.generation,
                )
            )
            return TurnHandle(
                session_id=session_id,
                generation_id=state.generation,
                deduped=True,
                _future=dedup_fut,
            )

        self._enqueued_messages += 1

        # Preempt any in-flight batch for this session when cancel_in_flight is enabled.
        if (
            self._config.cancel_in_flight
            and state.in_flight_task is not None
            and not state.in_flight_task.done()
        ):
            next_gen = state.generation + 1
            state.generation = next_gen
            old_gen = state.in_flight_gen
            old_msgs = state.in_flight_messages
            old_futs = state.in_flight_futures
            old_task = state.in_flight_task

            state.in_flight_messages = []
            state.in_flight_futures = []
            state.in_flight_task = None
            state.in_flight_gen = 0
            state.cancelling_task = old_task

            if old_msgs:
                await self._store.requeue_front(session_id, old_msgs)
                state.recompute_pending = True

            self._in_flight_cancelled += 1
            self._resolve_futures(
                old_futs,
                TurnOutcome(
                    status=TurnOutcomeStatus.SUPERSEDED,
                    session_id=session_id,
                    generation_id=old_gen,
                    batch_size=len(old_msgs),
                    superseded_by_generation=next_gen,
                ),
            )
            self._superseded_handles += len(old_futs)
            old_task.cancel()

            state.pending_gen = next_gen
            if state.first_msg_at is None:
                state.first_msg_at = now
        elif state.pending_gen == 0:
            state.generation += 1
            state.pending_gen = state.generation
            state.first_msg_at = now

        fut: asyncio.Future[TurnOutcome[R]] = loop.create_future()
        state.pending_futures.append(fut)
        state.flush_ready = False

        # Dual-window deadline: min(idle_deadline, max_wait_deadline)
        first_at = state.first_msg_at if state.first_msg_at is not None else now
        idle_deadline = now + self._config.idle_window_s
        max_deadline = first_at + self._config.max_wait_s
        fire_at = min(idle_deadline, max_deadline)

        if state.timer_handle is not None:
            state.timer_handle.cancel()
        expected_gen = state.pending_gen
        state.timer_handle = loop.call_at(
            fire_at,
            self._on_timer_fired,
            session_id,
            expected_gen,
        )

        return TurnHandle(
            session_id=session_id,
            generation_id=expected_gen,
            deduped=False,
            _future=fut,
        )

    def _on_timer_fired(self, session_id: str, expected_gen: int) -> None:
        if self._closed:
            return
        task = asyncio.create_task(
            self._flush_session(session_id, expected_gen),
            name=f"debounce-flush:{session_id}:g{expected_gen}",
        )
        self._track_task(task)

    async def _flush_session(self, session_id: str, expected_gen: int) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return

        loop = asyncio.get_running_loop()
        async with state.state_lock:
            if self._closed or state.pending_gen != expected_gen:
                return

            state.timer_handle = None

            # In non-preemptive mode, defer dispatch until the active batch completes.
            if (
                not self._config.cancel_in_flight
                and state.in_flight_task is not None
                and not state.in_flight_task.done()
            ):
                state.flush_ready = True
                return

            messages = await self._store.drain(session_id)
            futures = state.pending_futures
            first_at = state.first_msg_at
            recomputed = state.recompute_pending

            state.pending_futures = []
            state.pending_gen = 0
            state.first_msg_at = None
            state.flush_ready = False
            state.recompute_pending = False

            if not messages:
                await self._maybe_prune_session(session_id, state)
                return

            flushed_at = loop.time()
            batch = TurnBatch(
                session_id=session_id,
                generation_id=expected_gen,
                messages=tuple(messages),
                first_received_at=first_at if first_at is not None else messages[0].received_at,
                flushed_at=flushed_at,
                recomputed=recomputed,
            )
            self._batches_dispatched += 1
            if recomputed:
                self._merged_recomputes += 1

            prev_cancelling = state.cancelling_task
            state.cancelling_task = None
            state.in_flight_gen = expected_gen
            state.in_flight_messages = list(messages)
            state.in_flight_futures = futures

            exec_task = asyncio.create_task(
                self._run_batch(session_id, state, batch, prev_cancelling),
                name=f"debounce-run:{session_id}:g{expected_gen}",
            )
            state.in_flight_task = exec_task
            self._track_task(exec_task)

    async def _run_batch(
        self,
        session_id: str,
        state: _SessionState[T, R],
        batch: TurnBatch[T],
        prev_cancelling: asyncio.Task[None] | None,
    ) -> None:
        outcome_for_callback: TurnOutcome[R] | None = None
        should_trigger_deferred_flush = False
        deferred_gen = 0

        try:
            # Ensure prior cancelled generation exits cleanly before starting the new generation.
            if prev_cancelling is not None and not prev_cancelling.done():
                with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                    await asyncio.wait_for(
                        asyncio.shield(prev_cancelling),
                        timeout=self._config.cancel_drain_timeout_s,
                    )

            async with state.exec_lock:
                # Re-verify generation before invoking handler in case we were already superseded.
                if self._closed or batch.generation_id != state.generation:
                    return
                result = await self._handler(batch)
        except asyncio.CancelledError:
            # Either superseded by submit() (futures already resolved) or debouncer closing.
            return
        except Exception as exc:
            async with state.state_lock:
                if state.in_flight_gen == batch.generation_id:
                    outcome = TurnOutcome(
                        status=TurnOutcomeStatus.FAILED,
                        session_id=session_id,
                        generation_id=batch.generation_id,
                        batch_size=len(batch.messages),
                        error=exc,
                        recomputed=batch.recomputed,
                    )
                    self._resolve_futures(state.in_flight_futures, outcome)
                    self._clear_in_flight(state)
                    outcome_for_callback = outcome
                    if state.flush_ready and state.pending_gen != 0 and not self._closed:
                        should_trigger_deferred_flush = True
                        deferred_gen = state.pending_gen
                        state.flush_ready = False
                    else:
                        await self._maybe_prune_session(session_id, state)
        else:
            async with state.state_lock:
                if state.in_flight_gen == batch.generation_id:
                    outcome = TurnOutcome(
                        status=TurnOutcomeStatus.COMPLETED,
                        session_id=session_id,
                        generation_id=batch.generation_id,
                        batch_size=len(batch.messages),
                        result=result,
                        recomputed=batch.recomputed,
                    )
                    self._batches_completed += 1
                    self._resolve_futures(state.in_flight_futures, outcome)
                    self._clear_in_flight(state)
                    outcome_for_callback = outcome
                    if state.flush_ready and state.pending_gen != 0 and not self._closed:
                        should_trigger_deferred_flush = True
                        deferred_gen = state.pending_gen
                        state.flush_ready = False
                    else:
                        await self._maybe_prune_session(session_id, state)

        if outcome_for_callback is not None and self._on_result is not None:
            maybe_coro = self._on_result(batch, outcome_for_callback)
            if maybe_coro is not None:
                await maybe_coro

        if should_trigger_deferred_flush:
            self._on_timer_fired(session_id, deferred_gen)

    async def aclose(self) -> None:
        """Cancel all pending timers and in-flight tasks cleanly without leaked tasks."""
        if self._closed:
            return
        self._closed = True

        tasks_to_await: list[asyncio.Task[Any]] = []
        for session_id, state in list(self._sessions.items()):
            if state.timer_handle is not None:
                state.timer_handle.cancel()
                state.timer_handle = None

            if state.pending_futures:
                self._resolve_futures(
                    state.pending_futures,
                    TurnOutcome(
                        status=TurnOutcomeStatus.CANCELLED,
                        session_id=session_id,
                        generation_id=state.pending_gen or state.generation,
                    ),
                )
                state.pending_futures = []

            if state.in_flight_futures:
                self._resolve_futures(
                    state.in_flight_futures,
                    TurnOutcome(
                        status=TurnOutcomeStatus.CANCELLED,
                        session_id=session_id,
                        generation_id=state.in_flight_gen,
                        batch_size=len(state.in_flight_messages),
                    ),
                )
                state.in_flight_futures = []

            if state.in_flight_task is not None and not state.in_flight_task.done():
                state.in_flight_task.cancel()
                tasks_to_await.append(state.in_flight_task)

            if state.cancelling_task is not None and not state.cancelling_task.done():
                state.cancelling_task.cancel()
                tasks_to_await.append(state.cancelling_task)

        for task in list(self._background_tasks):
            if not task.done():
                task.cancel()
                tasks_to_await.append(task)

        if tasks_to_await:
            await asyncio.gather(*tasks_to_await, return_exceptions=True)

        self._sessions.clear()
        self._background_tasks.clear()

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    @staticmethod
    def _clear_in_flight(state: _SessionState[T, R]) -> None:
        state.in_flight_task = None
        state.in_flight_gen = 0
        state.in_flight_messages = []
        state.in_flight_futures = []

    async def _maybe_prune_session(
        self,
        session_id: str,
        state: _SessionState[T, R],
    ) -> None:
        if (
            state.active_callers == 0
            and state.in_flight_task is None
            and state.timer_handle is None
            and not state.pending_futures
            and not state.flush_ready
            and await self._store.peek_count(session_id) == 0
            and self._sessions.get(session_id) is state
        ):
            self._sessions.pop(session_id, None)

    @staticmethod
    def _resolve_futures(
        futures: Sequence[asyncio.Future[TurnOutcome[R]]],
        outcome: TurnOutcome[R],
    ) -> None:
        for fut in futures:
            if not fut.done():
                fut.set_result(outcome)
