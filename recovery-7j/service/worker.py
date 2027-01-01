"""Bounded, single-owner local scorer. No shared reply slot or action queue."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from threading import Condition, Thread, current_thread
from time import monotonic_ns


class Busy(RuntimeError):
    """Queue full. The caller should use its fallback immediately."""


class Closed(RuntimeError):
    """Shutdown or scorer failure. Do not reuse this instance."""


class Expired(TimeoutError):
    """An absolute monotonic deadline was missed. No scores are returned."""


def checked(scores):
    values = tuple(scores)
    if len(values) != 8 or not all(type(x) in (int, float) and isfinite(x) for x in values):
        raise ValueError("expected eight finite scores")
    return values


@dataclass(frozen=True)
class Receipt:
    order: str
    sequence: int
    started_ns: int
    finished_ns: int
    logits: tuple


@dataclass(eq=False)
class _Request:
    order: str
    sequence: int
    state: object
    deadline_ns: int
    expired: bool = False
    receipt: Receipt | None = None


class Worker:
    """One fixed, stateless scorer per worker. Capacity excludes one in-flight job.

    Use one Worker for the lifetime of a fixed checkpoint. Each call owns its
    snapshot, deadline and private receipt. Keep the checkpoint immutable until
    close() joins the worker, even after an individual request times out.
    """
    def __init__(self, score, capacity=2, watchdog_ms=5000):
        if not callable(score) or type(capacity) is not int or capacity < 1:
            raise ValueError("need a scorer and a positive integer capacity")
        if type(watchdog_ms) is not int or not 1 <= watchdog_ms <= 60000:
            raise ValueError("watchdog must be 1..60000 ms")
        self._score = score
        self._capacity = capacity
        self._watchdog_ns = watchdog_ms * 1_000_000
        self._condition = Condition()
        self._waiting = deque()
        self._sequence = 0
        self._stopped = None
        self._thread = Thread(target=self._run, name="panda-inference", daemon=True)
        self._thread.start()

    @property
    def queued(self):
        with self._condition:
            return len(self._waiting)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self, timeout=5.0):
        """Reject all outstanding calls and wait for any active kernel to drain."""
        with self._condition:
            self._stop("worker closed")
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("scorer still running; do not switch or release its model")

    def _stop(self, reason):
        self._stopped = self._stopped or reason
        self._waiting.clear()
        self._condition.notify_all()

    def __call__(self, state):
        """Existing Actor scorer API. The outer scheduler still owns dispatch."""
        return self.request(state, "actor").logits

    def request(self, state, order, *, deadline_ns=None):
        """Submit a snapshot, then wait only for this request's result."""
        if not isinstance(order, str) or not order:
            raise ValueError("need a nonempty order ID")
        if current_thread() is self._thread:
            raise RuntimeError("recursive inference")
        now = monotonic_ns()
        if deadline_ns is not None and type(deadline_ns) is not int:
            raise TypeError("deadline must use integer monotonic nanoseconds")
        cutoff = now + self._watchdog_ns
        if deadline_ns is not None:
            cutoff = min(cutoff, deadline_ns)
        if cutoff <= now:
            raise Expired(order)
        snapshot = deepcopy(state)
        with self._condition:
            if self._stopped:
                raise Closed(self._stopped)
            if monotonic_ns() >= cutoff:
                raise Expired(order)
            if len(self._waiting) >= self._capacity:
                raise Busy("inference queue full")
            self._sequence += 1
            job = _Request(order, self._sequence, snapshot, cutoff)
            self._waiting.append(job)
            self._condition.notify_all()
            while True:
                if self._stopped:
                    raise Closed(self._stopped)
                remaining = cutoff - monotonic_ns()
                # Also reject replies when the caller woke after its deadline.
                if remaining <= 0 or job.expired:
                    job.expired = True
                    if job in self._waiting:
                        self._waiting.remove(job)
                    raise Expired(order)
                if job.receipt is not None:
                    return job.receipt
                self._condition.wait(remaining / 1e9)

    def _run(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stopped or self._waiting)
                    if self._stopped:
                        return
                    job = self._waiting.popleft()
                    begin = monotonic_ns()
                    if begin >= job.deadline_ns:
                        job.expired = True
                        self._condition.notify_all()
                        continue
                values = checked(self._score(job.state))
                end = monotonic_ns()
                with self._condition:
                    if self._stopped:
                        return
                    if job.expired or end >= job.deadline_ns:
                        job.expired = True
                    else:
                        job.receipt = Receipt(job.order, job.sequence, begin, end, values)
                    self._condition.notify_all()
        except BaseException as exc:
            # Fail closed even if the exception belongs to a timed-out request.
            with self._condition:
                self._stop("scorer failure: " + type(exc).__name__)
