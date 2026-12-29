"""Causal controls, physical-time corruption and delayed publication. No fitted files needed."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from shared_i import D
import policy_i
from policy_i import Agent
from driver_i import drift, reference
from gate_i import features, estimate
from mask_i import masked_features
from design_i import profile, evaluation, assignments
from test_policy_g import planner, obs
from test_audit_h import synthetic
from engine_i import choose
from scheduler_e import Scheduler
from memory_f import rule


class Driver(unittest.TestCase):
    def test_time_based_transition(self):
        spec = profile(153, "reverse")
        self.assertEqual(drift(spec, spec["at"] - 1), spec["zero"][0])
        self.assertLess(drift(spec, spec["at"]) * spec["zero"][0], 0)
        for condition in ("stable", "clean"):
            spec = profile(888, condition)
            self.assertEqual(drift(spec, 100), drift(spec, 0))

    def test_physical_clock_not_action_count(self):
        spec = dict(zero=[4] * 4, at=2, duration=4, target_bias=12, tail_at=15, tail=-2)
        self.assertEqual(
            [drift(spec, t) for t in (0, 1, 2, 4, 5, 6, 24)], [4, 4, 6, 10, 12, 12, 10]
        )

    def test_no_future_read(self):
        x = np.ones((31, 9))
        x[:, 7] = np.arange(31)
        spec = dict(profile(10, "drift"), seed=10)
        a = reference(x, 20, 5, spec, 0)
        x[21:] = np.nan
        self.assertEqual(a, reference(x, 20, 5, spec, 0))
        self.assertNotEqual(a, reference(x, 20, 5, spec, 1))

    def test_training_groups_and_duplicates(self):
        self.assertEqual(len(evaluation()), 96)
        self.assertEqual(len(assignments("eval")), 288)
        self.assertEqual(len(assignments("stress")), 96)
        with self.assertRaises(ValueError):
            assignments("train")

    def test_mask_hides_release_from_both_terms(self):
        self.assertEqual(
            masked_features(8.0, 2.0, -4.0, 12.0, 0),
            masked_features(8.0, 2.0, -4.0, -21.0, 0),
        )
        self.assertNotEqual(
            features(8.0, 2.0, -4.0, 12.0, 0), features(8.0, 2.0, -4.0, -21.0, 0)
        )
        with self.assertRaises(ValueError):
            features(5, 2, np.nan, 0, 1)
        with self.assertRaises(ValueError):
            estimate([4.0, 4.0])


class Decision(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name in ("sensor_h.load_fit", "policy_h.load_fit", "gate_i.load_fit"):
            stack.enter_context(patch(name, return_value=synthetic()))
        stack.enter_context(patch("policy_h.baseline", return_value=planner()))
        stack.enter_context(patch("policy_i.load_gate", return_value={}))
        self.pred = stack.enter_context(patch("policy_i.predict", return_value=0.65))
        self.state = obs(history=["SCAN", "PULSE"], remaining=230)

    def agent(self, arm):
        a = Agent(arm, [8.0] * 4)
        a.receive(3.0, -16.0)
        return a

    def test_frozen_h_never_uses_release_or_recheck(self):
        a = self.agent("h")
        b = Agent("h", [8.0] * 4)
        b.receive(3.0, 50.0)
        self.assertEqual(a.proposal(self.state), b.proposal(self.state))
        self.assertNotIn("RECHECK", a.proposal(self.state)[1])
        self.pred.assert_not_called()
        with self.assertRaises(ValueError):
            a.revise([8.0] * 3)

    def test_no_hidden_features_or_unpaid_update(self):
        a = self.agent("adaptive")
        self.assertEqual(
            a.proposal(self.state), a.proposal(dict(self.state, hand=[998] * 9))
        )
        for key in (
            "success",
            "latch",
            "zero",
            "bias",
            "target_bias",
            "seed",
            "condition",
            "at",
            "tail",
            "budget",
        ):
            with self.assertRaises(ValueError):
                a.proposal(dict(self.state, **{key: 1}))
        with self.assertRaises(ValueError):
            Agent("adaptive", [0] * 4).revise([0] * 3)

    def test_budget_threshold_and_legal_gate(self):
        a = self.agent("adaptive")
        self.assertEqual(a.proposal(self.state)[0], "RECHECK")
        self.assertNotEqual(a.proposal(dict(self.state, remaining=155))[0], "RECHECK")
        self.assertEqual(
            self.agent("fixed").proposal(dict(self.state, remaining=135))[0], "RECHECK"
        )
        self.assertNotIn(
            "RECHECK", a.proposal(dict(self.state, history=["PULSE", "SCAN"]))[1]
        )
        self.pred.return_value = -0.03
        self.assertNotEqual(a.proposal(self.state)[0], "RECHECK")

    def test_accept_only_changes_latest_and_preserves_worker(self):
        a = self.agent("adaptive")
        old = a.snapshot()
        first = old.signals[0]
        a.receive(4.0, -18.0)
        result = a.revise([-8.0] * 3)
        self.assertTrue(result["applied"])
        self.assertEqual(a.signals, [first, 2])
        self.assertEqual(old.signals, [first])
        self.assertIsNot(a.model, old.model)
        self.assertEqual(a.model.first, old.model.first)
        self.assertEqual(a.model.emission([0]), a.model.emission([2]))
        self.assertGreater(old.cal["estimate"], 0.0)
        with self.assertRaises(ValueError):
            a.revise([-8.0] * 3)

    def test_rejection_leaves_model_intact(self):
        a = self.agent("adaptive")
        old = a.snapshot()
        self.pred.return_value = -1.0
        self.assertFalse(a.revise([-8.0] * 3)["applied"])
        self.assertIs(a.model, old.model)
        self.assertEqual(a.signals, old.signals)
        self.assertEqual(a.cal, old.cal)

    def test_late_recheck_is_discarded(self):
        a = self.agent("fixed")
        calls = []
        c = SimpleNamespace(n=0, p=np.zeros(9), tick=lambda *x: calls.append(x))
        state = dict(self.state, remaining=147)
        with Scheduler() as s:
            tool, e = choose(c, state, a, s, 90)
            self.assertEqual(tool, rule(state))
            self.assertTrue(e["discarded"])
            self.assertEqual(len(calls), 1)
        self.assertTrue(e["expired"])
        self.assertEqual(e["reply"], "RECHECK")
        self.assertNotEqual(e["chosen"], e["reply"])
        self.assertIsNone(e["recheck"])
        self.assertEqual(a.signals, [0])


if __name__ == "__main__":
    unittest.main()
