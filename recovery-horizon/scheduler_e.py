"""Wall-clock tool scheduling for the Panda station.

Only the calling thread may step the plant or choose a tool. A worker publishes
timing and a proposal into its *own* generation, never into an action queue.
All timestamps use the same process-wide monotonic clock in nanoseconds.
"""

import math
import threading
from time import monotonic_ns, sleep

PERIOD_NS = 50_000_000
LIMIT = 4
GUARD_TICKS = 1


def limit(remaining, reserve, previous_timeout, mode):
    """Maximum number of 50 ms park periods for the next request.

    remaining is signed so an already overdue task can take one safe step.
    reserve is an estimate available at issue time, never realized future cost.
    """
    if type(remaining) is not int or type(reserve) is not int or reserve < 0:
        raise ValueError("expected integer ticks and non-negative reserve")
    if type(previous_timeout) is not bool or mode not in ("static", "dynamic"):
        raise ValueError("invalid timeout flag or scheduling mode")
    if mode == "static":
        return LIMIT
    if previous_timeout:
        return 1
    return max(1, min(LIMIT, remaining - reserve - GUARD_TICKS))


def _tool(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty tool name")
    return value


def _worker(predict, event, lock):
    start = monotonic_ns()
    error = result = None
    try:
        result = _tool(predict())
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    predicted = monotonic_ns()
    # Link latency is additional to inference, not a minimum service duration.
    if event["delay_ms"]:
        sleep(event["delay_ms"] / 1000)
    with lock:
        end = monotonic_ns()
        event.update(
            worker_start_ns=start,
            predict_end_ns=predicted,
            worker_end_ns=end,
            worker_thread=threading.get_ident(),
            predict_ms=(predicted - start) / 1e6,
            latency_ms=(end - event["request_ns"]) / 1e6,
            reply=result,
            error=error,
            expired=end > event["deadline_ns"],
        )


class Scheduler:
    def __init__(self):
        self._pending = []
        self._generation = 0
        self._previous_timeout = False
        self._owner = threading.get_ident()
        self._closed = False
        self._busy = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._closed = True
        self.drain()

    def _check_owner(self):
        if threading.get_ident() != self._owner or self._busy:
            raise RuntimeError("scheduler requires one non-reentrant control thread")

    def drain(self):
        """Trajectory boundary only. Joining cannot issue or replace a tool."""
        self._check_owner()
        for worker in self._pending:
            worker.join()
        self._pending.clear()

    def choose(self, predict, fallback, tick, delay_ms, remaining, reserve, mode):
        self._check_owner()
        if self._closed:
            raise RuntimeError("scheduler has closed")
        if (
            type(delay_ms) not in (float, int)
            or not math.isfinite(delay_ms)
            or delay_ms < 0
            or delay_ms > 60_000
        ):
            raise ValueError("invalid additional delay in milliseconds")
        if not all(callable(f) for f in (predict, fallback, tick)):
            raise TypeError("expected three callbacks")
        cap = limit(remaining, reserve, self._previous_timeout, mode)
        self._busy = True
        try:
            chosen, event = self._choose(
                predict, fallback, tick, delay_ms, remaining, reserve, mode, cap
            )
            self._previous_timeout = event["timeout"]
            return chosen, event
        finally:
            self._busy = False

    def _choose(self, predict, fallback, tick, delay_ms, remaining, reserve, mode, cap):
        self._generation += 1
        e = dict(
            generation=self._generation,
            ticks=0,
            delay_ms=delay_ms,
            limit=cap,
            remaining=remaining,
            reserve=reserve,
            mode=mode,
            previous_timeout=self._previous_timeout,
            guard_ticks=GUARD_TICKS,
            slack_ticks=remaining - reserve - GUARD_TICKS,
            control_thread=self._owner,
            tick_ns=[],
            tick_intervals_ms=[],
            tick_cost_ms=[],
            reply=None,
            error=None,
            expired=None,
            worker_start_ns=None,
            predict_end_ns=None,
            worker_end_ns=None,
            worker_thread=None,
            latency_ms=None,
            predict_ms=None,
        )
        lock = threading.Lock()
        worker = threading.Thread(
            target=_worker, args=(predict, e, lock), name=f"tool-{self._generation}"
        )
        start = monotonic_ns()
        deadline = start + cap * PERIOD_NS
        e.update(request_ns=start, deadline_ns=deadline)
        worker.start()
        self._pending.append(worker)
        # Park immediately, then on the absolute 50 ms grid. No joins here.
        for i in range(1, cap + 1):
            now = monotonic_ns()
            if e["tick_ns"]:
                e["tick_intervals_ms"].append((now - e["tick_ns"][-1]) / 1e6)
            e["tick_ns"].append(now)
            tick()
            e["ticks"] = i
            e["tick_cost_ms"].append((monotonic_ns() - now) / 1e6)
            left = start + i * PERIOD_NS - monotonic_ns()
            if left > 0:
                sleep(left / 1e9)
            with lock:
                ready = e["worker_end_ns"] is not None
                now = monotonic_ns()
                if ready or now >= deadline or i == cap:
                    # A poll may wake after the boundary. Gate on publication
                    # time, including thread startup, inference and link delay.
                    timeout = not ready or e["expired"]
                    reason = "timeout" if timeout else ("error" if e["error"] else "model")
                    use_rule = reason != "model"
                    e.update(
                        timeout=timeout,
                        fallback=use_rule,
                        discarded=use_rule,
                        reason=reason,
                        decision_ns=now,
                        wait_ms=(now - start) / 1e6,
                    )
                    break
        chosen = _tool(fallback()) if use_rule else e["reply"]
        end = monotonic_ns()
        e.update(
            chosen=chosen,
            return_ns=end,
            total_ms=(end - start) / 1e6,
            fallback_ms=(end - now) / 1e6 if use_rule else 0.0,
        )
        return chosen, e
