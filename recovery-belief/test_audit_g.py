"""Negative controls for 7G sensing, model inputs, calibration and paired sources."""

import copy
import unittest
from types import SimpleNamespace

import numpy as np

import audit_g as a
from design_g import bank, evaluation
from probe_g import measurement


def example(**changes):
    data = dict(
        xy=[-0.08, 0.05],
        fences=[],
        hand=[0.071] * 9,
        tray=[-0.05, 0.015],
        remaining=190,
        verified=True,
        alarm=True,
        pushed=False,
        tested=False,
        scanned=1,
        attempts=0,
        missing=False,
        hint=0.0,
        history=["SCAN"],
    )
    data.update(changes)
    return data


def motion():
    p = np.zeros((11, 9))
    p[:, 7] = [0.059, 0.080, 0.078, 0.073, 0.067, 0.062, 0.061, 0.064, 0.066, 0.071, 0.075]
    x = dict(
        actions=np.zeros((10, 7)),
        proprio=p,
        phases=np.array(["decide"] + ["pulse"] * 3 + ["release_pulse"] * 5 + ["decide"]),
    )
    result = a.f.Motion(x)
    result.issue("decide", a.f.PARK)
    return result


class PulseTests(unittest.TestCase):
    def test_receipt_boundaries(self):
        self.assertEqual([a.category(d) for d in (-1, 2.999, 3, 8.999, 9, 40)], [0, 0, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            a.category(float("nan"))

    def test_clock_and_latch(self):
        for blocked in (True, False):
            m = motion()
            m.latched = blocked
            receipt = a.pulse(m, 1032, 0)
            self.assertEqual(m.t, 9)
            self.assertEqual(receipt, measurement(0.08, 0.067, 1032, 0))
            self.assertEqual(int(m.block.sum()), 3 if blocked else 0)
            np.testing.assert_array_equal(m.grip[1:9], [1.0] * 3 + [-1.0] * 5)
            np.testing.assert_array_equal(m.caps[1:9], [0.83] * 3 + [0.95] * 5)

    def test_no_delayed_or_future_sampling(self):
        reference = a.pulse(motion(), 123, 0)
        other = motion()
        other.x["proprio"][5:, 7] = 0.014
        self.assertEqual(a.pulse(other, 123, 0), reference)
        self.assertNotEqual(a.pulse(motion(), 123, 1)["delta"], reference["delta"])
        with self.assertRaises(ValueError):
            a.pulse(motion(), 123, 2)

    def test_bad_phase_duration(self):
        m = motion()
        m.x["phases"][3] = "release_pulse"
        with self.assertRaises(ValueError):
            a.pulse(m, 9, 0)

    def test_sensor_available_after_completed_action(self):
        obs = example(history=["PULSE"])
        event = dict(obs=obs, signals=[2])
        a.validate_history(event, obs, [2])
        for reported in ([], [1], [2, 2], [2.0]):
            with self.assertRaises(ValueError):
                a.validate_history(dict(event, signals=reported), obs, [2])
        with self.assertRaises(ValueError):
            a.validate_history(dict(event, obs=example()), example(), [2])
        with self.assertRaises(ValueError):
            a.validate_history(dict(event, obs=dict(obs, delta=12.1)), obs, [2])


class PolicyTests(unittest.TestCase):
    def test_mask_after_reset_and_after_empty(self):
        for policy in ("blind", "multi", "rule"):
            self.assertNotIn("PULSE", a.legal(example(), [], policy))
        self.assertIn("PULSE", a.legal(example(), [], "active"))
        for data in (
            example(attempts=1),
            example(tested=True),
            example(pushed=True),
            example(alarm=False),
        ):
            self.assertNotIn("PULSE", a.legal(data, [], "active"))
        self.assertNotIn("PULSE", a.legal(example(history=["PULSE", "PULSE"]), [1, 2], "active"))

    def test_scorer_does_not_receive_raw_hand(self):
        class Model:
            def score(self, visible, signals, policy):
                self.got = visible, signals
                return {"RESET": 0.0, "GRASP": 2.0, "TURN": 1.0, "ASK": -1.0}, {}

        model = Model()
        row = dict(policy="multi", branch=None)
        o = example()
        scores, detail = model.score({}, [], "multi")
        e = dict(
            obs=o,
            signals=[],
            options=a.legal(o, [], "multi"),
            values=scores,
            detail=detail,
            fallback=False,
            reply="GRASP",
            chosen="GRASP",
        )
        self.assertEqual(a.query(row, o, [], e, model), "GRASP")
        self.assertEqual(model.got, (dict(o, hand=[]), []))
        with self.assertRaises(ValueError):
            a.query(row, o, [], dict(e, values=dict(scores, GRASP=3.0)), model)
        with self.assertRaises(ValueError):
            a.query(row, o, [], dict(e, fallback=True), model)

    def test_unobserved_mode_and_incorrect_information_value(self):
        model = SimpleNamespace(prior=[0.375, 0.375, 0.25], table=np.full((2, 3, 3), 1 / 3))
        scores = dict(ASK=-0.18, PULSE=0.05, RESET=0.02)
        detail = dict(
            belief=model.prior,
            voi=dict(best_without_current_pulse=0.02, unread=0.04, information_gain=0.01, net=0.03),
        )
        a.belief_check(model, example(), [0], scores, detail)
        with self.assertRaises(ValueError):
            a.belief_check(model, example(), [0], scores, dict(detail, belief=[0.0, 1.0, 0.0]))
        with self.assertRaises(ValueError):
            a.belief_check(
                model, example(), [0], scores, dict(detail, voi=dict(detail["voi"], net=0.0))
            )


class SplitAndFitTests(unittest.TestCase):
    def test_physical_disjointness(self):
        first = bank()
        test = evaluation()
        a.groups(first, test)
        self.assertEqual(a.old_design(first + test)["sources"], 140)
        for field in ("seed", "layout", "rack"):
            corrupted = copy.deepcopy(test)
            corrupted[0][field] = first[0][field]
            with self.assertRaises(ValueError):
                a.groups(first, corrupted)
        self.assertEqual(len(a.assignments(test, "stress")), 24)
        self.assertEqual(len(a.assignments(test, "eval")), 300)

    def test_overlap_is_an_error(self):
        with self.assertRaises(ValueError):
            a.separate({"prefix": {"p", "q"}}, {"prefix": {"p"}}, "synthetic")
        self.assertEqual(
            a.separate({"prefix": {"p"}}, {"prefix": {"q"}}, "synthetic"), {"prefix": 0}
        )

    def test_class_counts_and_blind_likelihood(self):
        data = [
            dict(label=label, signals=[2, 1] if label == 0 else [0, 0]) for label in (0, 1, 1, 2)
        ]
        b, table, counts = a.reconstruct(data, 1.0)
        np.testing.assert_array_equal(b, [0.25, 0.5, 0.25])
        np.testing.assert_array_equal(table[:, 1], table[:, 2])
        self.assertEqual(int(counts.sum()), 8)
        self.assertAlmostEqual(table[0, 1, 0], 4 / 6)
        z = a.posterior(b, table, [2, 1])
        self.assertAlmostEqual(z[1] / z[2], 2.0)
        self.assertGreater(z[0], b[0])
        scores = a.validation(b, table, data)
        self.assertLess(scores[-1]["log_loss"], scores[0]["log_loss"])


if __name__ == "__main__":
    unittest.main()
