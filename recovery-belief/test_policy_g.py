import unittest
import numpy as np

from design_g import bank, evaluation, fixtures
from belief_g import posterior, after_empty, update
from fit_g import fit, quality
from policy_g import Policy, State, READY, STUCK
from probe_g import allowed, sanitize, measurement, reflex, program


def obs(kind=0, **extra):
    xy = [-0.087, 0.055]
    d = dict(
        xy=xy,
        fences=fixtures([xy], kind),
        hand=[0.0] * 9,
        tray=[-0.10, 0.016],
        remaining=183,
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
    d.update(extra)
    return d


def planner():
    class Motion:
        ticks = [1, 37, 13, 91, 105]
        alarm_close = [0.99, 0.4]
        coef = np.zeros((3, 7))
        coef[:, 0] = [158, 172, 130]
        spread = [2, 2, 5]
        scan = np.array([[[1, 0, 0.055]], [[1, 0.052, 0]], [[1, 0.051, 0]]])

    m = Policy.__new__(Policy)
    m.legacy = Motion()
    m.install(
        np.array([0.375, 0.375, 0.25]),
        np.array([[[0.02, 0.18, 0.80], [0.80, 0.18, 0.02], [0.80, 0.18, 0.02]]] * 2),
    )
    return m


class FilterTests(unittest.TestCase):
    def test_hidden_classes(self):
        m = planner()
        for y in range(3):
            b = posterior(m.prior, m.table, [y])
            self.assertAlmostEqual(sum(b), 1)
            self.assertAlmostEqual(b[1] / b[2], 1.5)
        self.assertGreater(posterior(m.prior, m.table, [2])[0], 0.9)
        self.assertLess(posterior(m.prior, m.table, [0])[0], 0.05)

    def test_missing_outcome(self):
        m = planner()
        b = after_empty(m.prior, 0.99)
        self.assertLess(b[0], 0.01)
        self.assertAlmostEqual(b[1] / b[2], 1.5)
        self.assertEqual(m.infer(State.read(obs(tested=True)), [2]), STUCK)
        self.assertEqual(m.infer(State.read(obs(tested=True, alarm=False)), [0]), READY)

    def test_martingale(self):
        m = planner()
        z = np.zeros(3)
        for y in range(3):
            p = sum(m.prior[k] * m.table[0][k][y] for k in range(3))
            z += p * np.array(update(m.prior, m.table[0], y))
        np.testing.assert_allclose(z, m.prior)

    def test_noisy_bins(self):
        self.assertEqual(measurement(0.08, 0.069, 71, 0), measurement(0.08, 0.069, 71, 0))
        self.assertNotEqual(measurement(0.08, 0.069, 71, 1), measurement(0.08, 0.069, 71, 0))
        with self.assertRaises(ValueError):
            update([1, 0, 0], np.zeros((3, 3)), 3)

    def test_fit(self):
        rows = [dict(label=k, signals=[2, 2] if not k else [0, 0]) for k in (0, 1, 2) * 8]
        b, t, c = fit(rows, 0.25)
        np.testing.assert_array_equal(t[:, 1], t[:, 2])
        scores = quality(b, t, rows)
        self.assertGreater(scores[0]["brier"], scores[1]["brier"])
        self.assertEqual(c.sum(), 48)


class PlanTests(unittest.TestCase):
    def test_extra_input_and_width_bypass(self):
        m = planner()
        for name in (
            "seed",
            "latch",
            "pulse",
            "delta",
            "case",
            "label",
            "after",
            "future",
            "target",
        ):
            with self.assertRaises(ValueError):
                m.score({**obs(), name: 1}, [], "active")
        self.assertEqual(m.score(obs(hand=[9.0] * 9), [], "active"), m.score(obs(), [], "active"))
        with self.assertRaises(ValueError):
            sanitize(obs(), [1])

    def test_mask(self):
        for o, history in [
            (obs(attempts=1), []),
            (obs(tested=True), []),
            (obs(alarm=False), []),
            (obs(missing=True), []),
            (obs(history=["PULSE"] * 2), [2, 2]),
        ]:
            self.assertNotIn("PULSE", allowed(o, history, "active"))
        self.assertNotIn("PULSE", allowed(obs(), [], "blind"))
        self.assertEqual(
            [program(obs(history=["PULSE"] * k)) for k in range(4)],
            ["PULSE", "PULSE", "RESET", "ASK"],
        )

    def test_observation_value(self):
        m = planner()
        q, d = m.score(obs(), [], "active")
        self.assertEqual(max(q, key=q.get), "PULSE")
        self.assertGreater(d["voi"]["net"], 0)
        self.assertGreater(d["voi"]["information_gain"], 0)
        m.table = np.full((2, 3, 3), 1 / 3).tolist()
        q, d = m.score(obs(), [], "active")
        self.assertAlmostEqual(d["voi"]["information_gain"], 0.0, places=10)
        self.assertNotEqual(max(q, key=q.get), "PULSE")

    def test_act_after_report(self):
        m = planner()
        o = obs(history=["SCAN", "PULSE"])
        q, _ = m.score(o, [2], "active")
        self.assertEqual(max(q, key=q.get), "GRASP")
        q, _ = m.score(o, [0], "active")
        self.assertNotEqual(max(q, key=q.get), "GRASP")
        self.assertEqual(reflex(o, [2]), "GRASP")

    def test_deadline(self):
        m = planner()
        for p in ("active", "blind"):
            q, _ = m.score(obs(remaining=2), [], p)
            self.assertEqual(max(q, key=q.get), "ASK")
        q, _ = m.score(obs(remaining=265), [], "active")
        self.assertEqual(max(q, key=q.get), "RESET")

    def test_split(self):
        r = bank() + evaluation()
        self.assertEqual(len({x["seed"] for x in r}), 188)
        for k in ["layout", "rack"]:
            sets = [{str(x[k]) for x in r if x["split"] == s} for s in ["train", "val", "test"]]
            self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))


if __name__ == "__main__":
    unittest.main()
