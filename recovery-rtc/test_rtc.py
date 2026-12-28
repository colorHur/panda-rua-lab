"""Synthetic contract tests. No hardware, server, simulator or weights."""
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
import numpy as np
from rtc import ActionWindow, Scheduled, HOLD


class Tests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([.01,.1,.99,1.,0,0,0,.04,-.04])
        self.pin = np.array([.23,.10,.95])
        self.part = np.array([.05,.10,.83,0.])

    def controller(self, mode='rtc', ms=150, planner=None, pool=None):
        r = Scheduled(self.p, self.pin, planner or (lambda prompt: ('GRAB',ms,{})), mode, 0, pool)
        r.switch('locate')
        return r

    def tick(self, r, n=1):
        for _ in range(n):
            a = r.step(self.p, self.part)
            self.assertTrue(np.isfinite(a).all() and max(abs(a)) <= 1)
        return a

    def events(self, r, name):
        return [e for e in r.events if e['event'] == name]

    def test_executed_prefix_and_repeat(self):
        q = ActionWindow()
        u = np.arange(28).reshape(4,7) / 28
        self.assertIsNone(q.take(1))
        q.offer(0,0,u)
        np.testing.assert_array_equal(q.take(2),u[2])
        self.assertEqual(q.dropped,2)
        with self.assertRaises(ValueError):
            q.take(2)

    def test_skipped_slots_and_old_owner(self):
        q = ActionWindow()
        u = np.tile(HOLD,(4,1))
        q.offer(0,0,u)
        self.assertIsNone(q.take(4))
        q.handoff()
        q.offer(0,5,u)
        self.assertIsNone(q.take(5))
        self.assertEqual(q.dropped,8)

    def test_corrupt_action(self):
        q = ActionWindow()
        for a in [np.ones((4,6)),np.full((2,7),np.nan),np.full((1,7),1.1)]:
            with self.assertRaises(ValueError):
                q.offer(0,0,a)

    def test_speculation_needs_receipt(self):
        r = self.controller(ms=0)
        self.tick(r,4)
        self.assertEqual(r.phase,'decide')
        self.assertFalse(self.events(r,'dispatch'))
        self.tick(r)
        self.assertEqual(r.phase,'approach')

    def test_boundary_and_slow(self):
        for ms, event in [(200,'model'),(201,'timeout'),(1000,'timeout')]:
            r = self.controller(ms=ms)
            self.tick(r,5)
            self.assertEqual(len(self.events(r,event)),1)
            self.assertEqual(len(self.events(r,'dispatch')),1)

    def test_serial_waits(self):
        r = self.controller('serial',101)
        self.tick(r,4)
        np.testing.assert_array_equal(self.tick(r,3),HOLD)
        self.tick(r)
        self.assertEqual(len(self.events(r,'wait')),3)
        self.assertEqual(r.wait.dropped,1)
        self.assertEqual(r.phase,'approach')

    def test_unbounded_early_ablation(self):
        r = self.controller('early',600)
        self.tick(r,13)
        self.assertEqual(len(self.events(r,'wait')),8)
        self.assertEqual(len(self.events(r,'timeout')),0)

    def test_anchor_changed_before_receipt(self):
        r = self.controller(ms=0)
        self.tick(r)
        self.part[0] += .012
        self.tick(r,5)
        self.assertEqual(len(self.events(r,'stale')),1)
        self.assertEqual(len(self.events(r,'issue')),2)
        self.assertEqual(r.phase,'approach')

    def test_missing_at_fallback_never_grabs(self):
        r = self.controller(ms=600)
        self.tick(r,4)
        r.step(self.p,None)
        self.assertEqual(r.phase,'locate')
        self.assertFalse(self.events(r,'dispatch'))

    def test_unsafe_reply_is_vetoed(self):
        r = self.controller(planner=lambda _:('SHIFT',1,{}))
        self.tick(r,5)
        self.assertEqual(r.reason,'tool precondition')

    def test_worker_failure(self):
        def fail(_):
            raise TimeoutError()
        with ThreadPoolExecutor(1) as pool:
            r = self.controller(planner=fail,pool=pool)
            self.tick(r)
            pool.submit(lambda: None).result(timeout=2)
            self.tick(r,4)
            self.assertEqual(len(self.events(r,'error')),1)
            self.assertEqual(r.phase,'approach')

    def test_late_stop_cannot_preempt_fallback(self):
        release = threading.Event()
        def blocked(_):
            release.wait(2)
            return 'STOP',500,{}
        with ThreadPoolExecutor(1) as pool:
            try:
                r = self.controller(planner=blocked,pool=pool)
                self.tick(r,5)
                self.assertEqual(r.phase,'decide')
                r.ticket.start -= 1
                self.tick(r)
                self.assertEqual(r.phase,'approach')
            finally:
                release.set()
            r.finish()
            self.assertEqual(len(self.events(r,'timeout')),1)
            self.assertEqual(self.events(r,'timing')[0]['tool'],'STOP')
            self.assertEqual([e['tool'] for e in self.events(r,'dispatch')],['GRAB'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
