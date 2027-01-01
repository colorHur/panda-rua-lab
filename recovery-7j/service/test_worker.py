"""Deterministic stress and negative tests with CPU-only fake scorers."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from time import monotonic, monotonic_ns, sleep
import unittest

from .worker import Worker, Busy, Expired, Closed


def scores(i):
    return [i + j / 10 for j in range(8)]


class Block:
    def __init__(self, fail=False):
        self.entered, self.release = Event(), Event()
        self.calls = []
        self.fail = fail

    def __call__(self, value):
        self.calls.append(value)
        if value == -1:
            self.entered.set()
            if not self.release.wait(3):
                raise RuntimeError("test gate stuck")
            if self.fail:
                raise ValueError("bad model")
        return scores(value)


class WorkerTest(unittest.TestCase):
    def queued(self, w):
        limit = monotonic() + 2
        while not w.queued and monotonic() < limit:
            sleep(.001)
        self.assertEqual(w.queued, 1)

    def test_concurrent_requests_repeat_order(self):
        owners = set()
        def f(value):
            owners.add(get_ident())
            return scores(value)
        with Worker(f, capacity=16) as worker, ThreadPoolExecutor(12) as pool:
            fs = [pool.submit(worker.request, i, f"order-{i%5}") for i in range(240)]
            results = [f.result(timeout=3) for f in fs]
            self.assertEqual({r.sequence for r in results}, set(range(1, 241)))
            for i, r in enumerate(results):
                self.assertEqual((r.order, r.logits), (f"order-{i%5}", tuple(scores(i))))
            self.assertEqual(len(owners), 1)
            self.assertNotIn(get_ident(), owners)
            self.assertEqual(worker(480), tuple(scores(480)))

    def test_late_active_cannot_publish_to_reused_order(self):
        gate = Block()
        with Worker(gate) as w, ThreadPoolExecutor(2) as pool:
            late = pool.submit(w.request, -1, "same", deadline_ns=monotonic_ns()+150_000_000)
            self.assertTrue(gate.entered.wait(1))
            with self.assertRaises(Expired):
                late.result(timeout=1)
            next_job = pool.submit(w.request, 12, "same")
            self.queued(w)
            gate.release.set()
            result = next_job.result(timeout=1)
            self.assertEqual(result.sequence, 2)
            self.assertEqual(result.logits, tuple(scores(12)))
            self.assertEqual(gate.calls, [-1, 12])

    def test_overflow_queued_expiry_and_recovery(self):
        gate = Block()
        with Worker(gate, capacity=1) as w, ThreadPoolExecutor(2) as pool:
            a = pool.submit(w.request, -1, "a")
            self.assertTrue(gate.entered.wait(1))
            b = pool.submit(w.request, 2, "b", deadline_ns=monotonic_ns()+150_000_000)
            self.queued(w)
            with self.assertRaises(Busy):
                w.request(3, "c")
            with self.assertRaises(Expired):
                b.result(timeout=1)
            self.assertEqual(w.queued, 0)
            gate.release.set()
            self.assertEqual(a.result(timeout=1).logits, tuple(scores(-1)))
            self.assertEqual(w(4), tuple(scores(4)))
            self.assertEqual(gate.calls, [-1, 4])

    def test_exception_fails_active_pending_and_future(self):
        gate = Block(fail=True)
        with Worker(gate) as w, ThreadPoolExecutor(2) as pool:
            a = pool.submit(w.request, -1, "a")
            self.assertTrue(gate.entered.wait(1))
            b = pool.submit(w.request, 2, "b")
            self.queued(w)
            gate.release.set()
            for f in (a, b):
                with self.assertRaisesRegex(Closed, "ValueError"):
                    f.result(timeout=1)
            with self.assertRaises(Closed):
                w(3)
            self.assertEqual(gate.calls, [-1])

    def test_reject_invalid_scores_and_past_deadlines(self):
        for bad in ([0.]*7, [1.]*9, [0.]*7+[float('nan')], [0.]*7+[float('inf')]):
            with Worker(lambda x: bad) as w:
                with self.assertRaises(Expired):
                    w.request(1, "x", deadline_ns=monotonic_ns()-1)
                with self.assertRaises(Closed):
                    w(2)
                with self.assertRaises(Closed):
                    w(3)

    def test_close_rejects_active_and_queue_before_kernel_returns(self):
        gate = Block()
        with Worker(gate) as w, ThreadPoolExecutor(2) as pool:
            a = pool.submit(w.request, -1, "a")
            self.assertTrue(gate.entered.wait(1))
            b = pool.submit(w.request, 2, "b")
            self.queued(w)
            with self.assertRaises(TimeoutError):
                w.close(timeout=.001)
            for f in (a, b):
                with self.assertRaises(Closed):
                    f.result(timeout=1)
            gate.release.set()
            w.close()
            self.assertEqual(gate.calls, [-1])
            with self.assertRaises(Closed):
                w(3)

    def test_request_snapshot_survives_caller_mutation(self):
        gate = Block()
        with Worker(lambda item: gate(item[0])) as w, ThreadPoolExecutor(2) as pool:
            a = pool.submit(w.request, [-1], "a")
            self.assertTrue(gate.entered.wait(1))
            original = [19]
            b = pool.submit(w.request, original, "b")
            self.queued(w)
            original[0] = 99
            gate.release.set()
            a.result(timeout=1)
            self.assertEqual(b.result(timeout=1).logits, tuple(scores(19)))


if __name__ == "__main__":
    unittest.main()
