"""Synthetic transitions only. No robot, weights or data files required."""

import unittest
from dataclasses import replace

import numpy as np

from controls_e import FIELDS, allowed
from horizon import ENSEMBLE, Pair, Planner, State, train


def fixture(start, count):
    out = []
    for i in range(start, start + count):
        for j in range(5):
            s = State(-0.034 + j * 0.001, 0.05 * (-1) ** i, 0.001 * i, 0.016, 1, 200)
            origin = f"toy-{i}-{j}"
            out.append(Pair(i, origin, s, j < 2, 130 + (i + j) % 6 if j < 2 else 48, 1))
            if j >= 2:
                out.append(
                    Pair(i, origin, s.after_empty(48), j < 4, 132 + (i + j) % 8 if j < 4 else 48, 1)
                )
    return out


class TestHorizon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = fixture(0, 6)
        cls.b = fixture(7, 3)
        cls.model = train(cls.a, cls.b)
        cls.planner = Planner(cls.model)
        cls.s = cls.a[0].state

    def test_split_isolation(self):
        for x in (
            self.a,
            [replace(r, group=0) for r in self.b],
            [replace(r, origin=self.a[0].origin) for r in self.b],
        ):
            with self.assertRaises(ValueError):
                train(self.a, x)

    def test_duplicate_fork(self):
        with self.assertRaises(ValueError):
            train(self.a + [self.a[0]], self.b)

    def test_no_orphan_second_attempt(self):
        with self.assertRaises(ValueError):
            train(self.a[3:], self.b)

    def test_anti_leakage(self):
        with self.assertRaises(TypeError):
            State(**vars(self.s), jam=3)
        o = dict.fromkeys(FIELDS, None)
        o.update(points=[[0, 0]], pick=[0, 0], attempts=2, stage="empty")
        self.assertEqual(allowed(o), ["REGRASP", "ASK"])
        with self.assertRaises(ValueError):
            allowed(dict(o, delivered=True))
        self.assertEqual(allowed(dict(o, attempts=3)), ["ASK"])

    def test_holdout_changes_only_calibration(self):
        other = train(self.a, [replace(r, duration=r.duration + 9) for r in self.b])
        for k, v in self.model.items():
            np.testing.assert_allclose(other[k], v + (9 if k == "residuals" else 0))

    def test_finite_horizon(self):
        scores, d = self.planner.score(self.s)
        self.assertGreater(scores["REGRASP"], scores["ASK"])
        self.assertIsNone(d["child"]["child"])
        s2 = self.s.after_empty(48)
        self.assertAlmostEqual(s2.tray, self.s.tray + 0.016 * 2.4)
        self.assertEqual(s2.remaining, 152)
        self.assertEqual(self.planner.score(s2)[1], d["child"])
        self.assertIsNone(self.planner.score(self.s, "one")[1]["child"])
        self.assertGreater(d["value"], self.planner.score(self.s, "one")[1]["value"])

    def test_short_deadline_handoff(self):
        scores, d = self.planner.score(replace(self.s, remaining=10))
        self.assertLess(scores["REGRASP"], scores["ASK"])
        self.assertEqual(d["p_timely_given_finish"], 0.0)

    def test_deterministic(self):
        self.assertEqual(self.model["coef"].shape, (ENSEMBLE + 1, 7))
        for k, v in train(self.a, self.b).items():
            np.testing.assert_array_equal(v, self.model[k])
        np.testing.assert_allclose(self.model["probability"][0], [0.4, 2 / 3])

    def test_uncertainty(self):
        p = self.planner
        q = p.score(self.s, "point")[1]
        self.assertEqual(q["value_sd"], 0.0)
        self.assertEqual(q["time_lo"], q["time_hi"])
        self.assertGreater(p.score(self.s)[1]["value_sd"], 0.0)
        self.assertTrue(
            any(
                0 < p.score(replace(self.s, remaining=t))[1]["p_timely_given_finish"] < 1
                for t in range(120, 150)
            )
        )

    def test_monotone_budget(self):
        for mode in ("one", "plan", "point"):
            q = [
                self.planner.score(replace(self.s, remaining=t), mode)[0]["REGRASP"]
                for t in range(80, 221)
            ]
            self.assertGreaterEqual(min(np.diff(q)), -1e-12)

    def test_bellman_expectation_before_max(self):
        p = self.planner
        _, d = p.score(self.s)
        direct = p.score(self.s, "one")[1]
        extra = (1 - d["p_finish"]) * max(0.0, d["child"]["value"] - p.ask)
        self.assertAlmostEqual(d["value"] - direct["value"], extra)


if __name__ == "__main__":
    unittest.main()
