# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Sliding idle deadlines, independent of capacity eviction scores."""

import heapq
import math
import threading
from collections import OrderedDict
from collections.abc import Callable

import msgspec

from ..types import BlockKey


class _IdleStamp(msgspec.Struct, frozen=True, array_like=True):
    """Same-boot monotonic access time and effective idle period across owners."""

    at: float
    ttl_ms: int
    generation: int

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.at)
            or self.at < 0
            or self.ttl_ms <= 0
            or self.generation <= 0
        ):
            raise ValueError("invalid idle recovery stamp")

    @property
    def deadline(self) -> float:
        return self.at + self.ttl_ms / 1000


class _IdleQueue:
    """Equal idle periods put deadlines in access order."""

    def __init__(self, duration: int, *, default: bool = False) -> None:
        self.times: OrderedDict[BlockKey, float] = OrderedDict()
        self.latest = 0.0
        self.override_ms = None if default else duration
        self.seconds = duration / 1000


class _IdleAccess(msgspec.Struct, gc=False):
    """A late, exceptional or detached deadline. Only its heap index changes."""

    key: BlockKey
    at: float
    override_ms: int | None
    deadline: float
    position: int = -1


class _IdleTTL:
    """One deadline per managed key, shared across DRAM and disk copies.

    The core state lock serializes mutations. A due key is unqueued until
    removal, another successful access or release of a protection.
    """

    _BATCH_SIZE = 64
    # Bound both the cost of merging queue heads and the number of sparse
    # queues when callers supply many distinct durations.
    _MAX_OVERRIDES = 64

    def __init__(self, default_ms: int | None, interval_ms: int = 5000) -> None:
        self._interval = interval_ms / 1000
        self._next_sweep: float | None = None
        self._continuation: float | None = None
        self._sweeping = False
        self.wake: Callable[[], None] | None = None
        self.on_access: Callable[[BlockKey, float, int], None] | None = None
        self._default_ms = default_ms
        self._ordered = _IdleQueue(default_ms or 0, default=True)
        self._overrides: dict[int, _IdleQueue] = {}
        # Only non-default keys need a reverse lookup. An access detached by
        # take_due stays here so a callback can release or replace it.
        self._deferred: dict[BlockKey, _IdleQueue | _IdleAccess] = {}
        self._heap: list[_IdleAccess] = []
        self._joined: dict[BlockKey, int] = {}

    def __len__(self) -> int:
        return len(self._ordered.times) + len(self._deferred)

    @property
    def next_sweep(self) -> float | None:
        return (
            self._continuation if self._continuation is not None else self._next_sweep
        )

    def deadline(self, key: BlockKey) -> float | None:
        entry = self._deferred.get(key, self._ordered)
        if isinstance(entry, _IdleAccess):
            return entry.deadline
        at = entry.times.get(key)
        return None if at is None else at + entry.seconds

    def finish_deposit(
        self,
        key: BlockKey,
        at: float | None,
        ttl_ms: int | None,
        *,
        writers_left: int,
        shared: dict[BlockKey, int] | None = None,
    ) -> None:
        """Merge explicit TTLs from successful writes to this fill only.

        The last writer passes the minimum to duplicates in its completion
        batch. An inherited override remains effective until the first
        explicit TTL, but never constrains that minimum.
        """
        override = self._joined.pop(key, None)
        if override is None and shared is not None:
            override = shared.get(key)
        if at is not None:
            if ttl_ms:
                override = ttl_ms if override is None else min(override, ttl_ms)
            self.touch(key, at, override)
        if override is not None:
            if writers_left:
                self._joined[key] = override
            elif shared is not None:
                shared[key] = override

    def touch(self, key: BlockKey, at: float, ttl_ms: int | None = None) -> None:
        previous = self._deferred.get(key)
        if previous is None:
            previous = self._ordered
            latest = previous.times.get(key)
        else:
            latest = (
                previous.at
                if isinstance(previous, _IdleAccess)
                else previous.times[key]
            )
            if ttl_ms is None:
                ttl_ms = previous.override_ms
        if latest is not None and latest > at:
            at = latest
        duration = self._default_ms if ttl_ms is None else ttl_ms
        if duration is None:
            return
        self._install(key, at, duration, previous)
        if self.on_access is not None:
            self.on_access(key, at, duration)

    def restore(self, key: BlockKey, stamp: _IdleStamp) -> None:
        """Restore a deadline without reporting a new access."""
        self._install(
            key, stamp.at, stamp.ttl_ms, self._deferred.get(key, self._ordered)
        )

    def _install(
        self,
        key: BlockKey,
        at: float,
        duration: int,
        previous: _IdleAccess | _IdleQueue,
    ) -> None:
        override = None if duration == self._default_ms else duration
        queue: _IdleQueue | None = self._ordered
        if override is not None:
            queue = self._overrides.get(override)
            if queue is None and len(self._overrides) < self._MAX_OVERRIDES:
                queue = self._overrides[override] = _IdleQueue(override)
        # A late completion must not hide behind a newer queue head. Removing
        # the tail can leave latest too high, which just routes us to the heap.
        if queue is not None and (queue.latest <= at or not queue.times):
            if previous is not queue:
                self._unlink(key)
                if override is not None:
                    self._deferred[key] = queue
            queue.times[key] = queue.latest = at
            queue.times.move_to_end(key)
        else:
            entry = _IdleAccess(key, at, override, at + duration / 1000)
            if isinstance(previous, _IdleAccess) and previous.position >= 0:
                self._place(entry, previous.position)
            else:
                self._unlink(key)
                self._push(entry)
            self._deferred[key] = entry
        if self._next_sweep is None:
            self._next_sweep = at + self._interval
            if self.wake is not None:
                self.wake()

    def _place(self, entry: _IdleAccess, i: int) -> None:
        """Repair a single changed deadline without stale rows or heap rebuilds."""
        heap = self._heap
        score = entry.deadline
        length = len(heap)
        # Keep the old position of each moved child for the next step.
        # A shorter deadline can move up instead of down.
        while (child := 4 * i + 1) < length:
            best = heap[child]
            for other in heap[child + 1 : child + 4]:
                if other.deadline < best.deadline:
                    best = other
            if best.deadline >= score:
                break
            heap[i] = best
            best.position, i = i, best.position
        while i and (parent := heap[(i - 1) // 4]).deadline > score:
            heap[i] = parent
            parent.position, i = i, parent.position
        heap[i] = entry
        entry.position = i

    def _push(self, entry: _IdleAccess) -> None:
        self._heap.append(entry)
        self._place(entry, len(self._heap) - 1)

    def _remove(self, entry: _IdleAccess) -> None:
        tail = self._heap.pop()
        if entry is not tail:
            self._place(tail, entry.position)
        entry.position = -1

    def _unlink(self, key: BlockKey) -> None:
        previous = self._deferred.pop(key, None)
        if previous is None:
            self._ordered.times.pop(key, None)
        elif isinstance(previous, _IdleQueue):
            del previous.times[key]
            if not previous.times:
                del self._overrides[previous.override_ms]
        elif previous.position >= 0:
            self._remove(previous)

    def discard(self, key: BlockKey) -> None:
        self._joined.pop(key, None)
        self._unlink(key)
        if not self:
            self._next_sweep = self._continuation = None

    def resume(self, key: BlockKey) -> None:
        """Recheck a protected candidate without renewing its idle window."""
        entry = self._deferred.get(key)
        if isinstance(entry, _IdleAccess) and entry.position < 0:
            # Keep identity if an earlier callback releases this candidate.
            self._push(entry)

    def sweep(self, now: float, reclaim: Callable[[BlockKey], bool]) -> bool:
        """Process one bounded batch. Callbacks may re-enter or replace keys."""
        if self._next_sweep is None or self._sweeping:
            return False
        if now >= self._next_sweep:
            cutoff = now
            self._next_sweep = now + self._interval
        elif self._continuation is not None:
            # A continuation drains only keys due when this sweep started.
            cutoff = self._continuation
        else:
            return False
        batch = self._take_due(cutoff, self._BATCH_SIZE)
        if self._continuation is not None and self.wake is not None:
            self.wake()
        if not batch:
            return False
        self._sweeping = True
        changed = False
        try:
            for entry in batch:
                if self._deferred.get(entry.key) is entry:
                    changed |= reclaim(entry.key)
        finally:
            self._sweeping = False
        return changed

    def take_due(self, now: float, limit: int) -> list[BlockKey]:
        return [entry.key for entry in self._take_due(now, limit)]

    def _take_due(self, now: float, limit: int) -> list[_IdleAccess]:
        """Merge bounded queue heads with exceptional deadlines, earliest first."""
        result = []
        self._continuation = None
        heads: list[tuple[float, int, BlockKey, _IdleQueue]] = []
        for queue in (self._ordered, *self._overrides.values()):
            if queue.times:
                first = next(iter(queue.times))
                deadline = queue.times[first] + queue.seconds
                if deadline <= now:
                    heads.append((deadline, queue.override_ms or 0, first, queue))
        heapq.heapify(heads)
        for _ in range(limit):
            cutoff = heads[0][0] if heads else now
            if self._heap and self._heap[0].deadline <= cutoff:
                entry = self._heap[0]
                self._remove(entry)
                result.append(entry)
            elif heads:
                deadline, period, key, queue = heads[0]
                at = queue.times.pop(key)
                self._deferred[key] = entry = _IdleAccess(
                    key, at, queue.override_ms, deadline
                )
                result.append(entry)
                if queue.times:
                    first = next(iter(queue.times))
                    deadline = queue.times[first] + queue.seconds
                    if deadline <= now:
                        heapq.heapreplace(heads, (deadline, period, first, queue))
                        continue
                elif period:
                    del self._overrides[period]
                heapq.heappop(heads)
            else:
                break
        else:
            self._continuation = now
        return result


class _IdleSweepWorker:
    """Progress signals one outstanding batch. User callbacks never run on progress."""

    def __init__(
        self,
        index: _IdleTTL,
        clock: Callable[[], float],
        sweep: Callable[[], None],
        wake_progress: Callable[[], None],
    ) -> None:
        self._index = index
        self._clock = clock
        self._sweep = sweep
        self._wake_progress = wake_progress
        self._pending = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="kvcr-idle")
        self.stopping = False
        self._failure: BaseException | None = None
        index.wake = self.arm

    def arm(self) -> None:
        """Called under the state lock when the first deadline becomes visible."""
        if self.stopping:
            return
        if self._thread.ident is None:
            self._thread.start()
        self._wake_progress()

    def tick(self) -> float | None:
        """Read only a scheduling hint. The worker rechecks under the state lock."""
        if self._failure is not None:
            raise self._failure
        if self.stopping or self._pending.is_set():
            return None
        deadline = self._index.next_sweep
        if deadline is None:
            return None
        remaining = deadline - self._clock()
        if remaining > 0:
            return remaining
        self._pending.set()
        return None

    def _run(self) -> None:
        try:
            while True:
                self._pending.wait()
                if self.stopping:
                    return
                self._sweep()
                self._pending.clear()
                if self.stopping:
                    return
                # Recompute the wait, including a possible batch continuation.
                self._wake_progress()
        except BaseException as error:
            self._failure = error
            self._wake_progress()

    def is_stopped(self) -> bool:
        return not self._thread.is_alive()

    def close(self) -> None:
        if threading.current_thread() is self._thread:
            raise RuntimeError("close KVCR on the owner thread")
        self.stopping = True
        self._pending.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("KVCR idle sweep did not stop")
