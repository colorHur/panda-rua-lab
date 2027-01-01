"""Synthetic timing checks with a small stand-in for the fitted 7I agent."""
from copy import copy
from types import SimpleNamespace
import unittest

from guard_j import PulseStamp, controller_class, guard


class TimingTests(unittest.TestCase):
    def test_delay_boundary_and_reference_windows(self):
        stamp = PulseStamp(4, 9, -12)
        on_time = guard(stamp, 21, -8, 2, -8, 2)
        self.assertEqual(on_time["reference_ends"], [15, 18, 21])
        self.assertEqual(on_time["age"], 17)
        self.assertEqual(on_time["reason"], "compatible")
        self.assertEqual(guard(stamp, 22, -8, 2, -8, 2)["reason"], "delay")

    def test_conflict_requires_both_conditions(self):
        # A 15 mm shift at combined SD 5 gives z=3. A release of 1.5 mm
        # has proxy 5.5 and exactly a 4 mm advantage for the old estimate.
        stamp = PulseStamp(4, 9, 1.5)
        self.assertEqual(guard(stamp, 21, 0, 3, 15, 4)["reason"], "inconsistent")
        self.assertEqual(guard(stamp, 21, 0, 3, 15, 4.1)["reason"], "compatible")
        self.assertEqual(guard(PulseStamp(4, 9, 1.6), 21, 0, 3, 15, 4)["reason"],
                         "compatible")

    def test_bad_clock_or_readings(self):
        for stamp, now in ((PulseStamp(4, 9, 1), 20), (PulseStamp(4, 8, 1), 21),
                           (PulseStamp(-1, 4, 1), 16), (PulseStamp(4, 9, 1), 21.0),
                           (PulseStamp(4, 9, float("nan")), 21)):
            with self.subTest(stamp=stamp, now=now), self.assertRaises(ValueError):
                guard(stamp, now, -8, 2, 9, 2)
        for sd in (0, -1, float("inf")):
            with self.subTest(sd=sd), self.assertRaises(ValueError):
                guard(PulseStamp(4, 9, 1), 21, -8, 2, 9, sd)


class StubAgent:
    """Emulate 7I's snapshot and replace-on-revision semantics without fitted data."""

    def __init__(self, arm, refs):
        self.apply = True
        self.signals = []
        self.latest = None
        self.install(refs)

    def install(self, refs):
        self.cal = dict(estimate=refs[0], sd=2)
        self.model = SimpleNamespace(first=object(), second=[], unread_second=object())

    def snapshot(self):
        return copy(self)

    def category(self, raw):
        delta = raw - self.cal["estimate"]
        return int(delta >= 3) + int(delta >= 9)

    def receive(self, raw, witness):
        self.latest = raw
        self.signals = [*self.signals, self.category(raw)]

    def revise(self, refs):
        if self.apply:
            self.install(refs)
            self.signals = [*self.signals[:-1], self.category(self.latest)]
        self.latest = None
        return dict(applied=self.apply, candidate=refs[0], candidate_sd=2, bin=self.signals[-1])


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.tick = 9
        self.agent = controller_class(StubAgent)("fixed", [-8]*4, lambda: self.tick)

    def test_protected_likelihood_and_future_calibration(self):
        agent = self.agent
        agent.receive(5, -12)
        old = agent.snapshot()
        self.tick = 21
        result = agent.revise([9]*3)
        self.assertTrue(result["timing"]["protected"])
        self.assertEqual((result["timing"]["proposed_bin"], result["bin"]), (0, 2))
        self.assertEqual(agent.cal["estimate"], 9)
        self.assertIs(agent.model.first, old.model.first)
        self.assertEqual(agent.model.second, [agent.model.unread_second]*3)
        self.assertIsNot(agent.model.unread_second, old.model.unread_second)
        with self.assertRaises(ValueError):
            agent.revise([9]*3)
        self.tick = 30
        agent.receive(10, 5)
        self.assertEqual(agent.signals, [2, 0])
        previous = agent.model
        self.tick = 42
        result = agent.revise([-8]*3)
        self.assertTrue(result["timing"]["protected"])
        self.assertIs(agent.model, previous)
        self.assertEqual(agent.signals, [2, 0])
        with self.assertRaises(ValueError):
            agent.receive(5, 0)

    def test_compatible_revision_changes_the_old_bin(self):
        self.agent.receive(5, 5)
        self.tick = 21
        rec = self.agent.revise([9]*3)
        self.assertFalse(rec["timing"]["protected"])
        self.assertEqual(self.agent.signals, [0])

    def test_declined_update_has_no_effect(self):
        self.agent.apply = False
        self.agent.receive(5, -12)
        old = self.agent.snapshot()
        self.tick = 21
        rec = self.agent.revise([9]*3)
        self.assertFalse(rec["timing"]["protected"])
        self.assertIs(self.agent.model, old.model)
        self.assertIs(self.agent.cal, old.cal)
        self.assertEqual(self.agent.signals, [2])

    def test_invalid_clock_leaves_pending_state_unchanged(self):
        self.agent.receive(5, -12)
        old = self.agent.snapshot()
        self.tick = 20
        with self.assertRaises(ValueError):
            self.agent.revise([9]*3)
        self.assertIs(self.agent.model, old.model)
        self.assertIs(self.agent.cal, old.cal)
        self.assertIs(self.agent.stamp, old.stamp)
        self.assertIs(self.agent.latest, old.latest)
        self.assertEqual(self.agent.signals, [2])


if __name__ == "__main__":
    unittest.main()
