import unittest
import numpy as np
from design_f import fixtures, bank, evaluation, arms
from memory_f import options, rule, program, reserve
from plan_f import Planner, State, timed


def obs(kind=2, **patch):
    xy = [-0.085, 0.15]
    o = dict(
        xy=xy,
        fences=fixtures([xy], kind),
        hand=[],
        tray=[-0.1, 0.015],
        remaining=376,
        verified=False,
        alarm=True,
        pushed=False,
        tested=False,
        scanned=0,
        attempts=0,
        missing=False,
        hint=0.0,
        history=[],
    )
    o.update(patch)
    return o


def planner():
    m = Planner.__new__(Planner)
    scan = np.zeros((3, 4, 3))
    scan[0, :2] = [[0.5, 0, 0.15], [0.5, 0, -0.15]]
    scan[1:, 0] = [1, 0.054, 0]
    coef = np.zeros((3, 7))
    coef[:, 0] = [154, 181, 119]
    m.load(
        dict(
            coef=coef,
            spread=np.ones(3),
            ticks=np.array([1, 37, 13, 85, 103]),
            failure=np.zeros(6),
            alarm_close=np.array([0.995, 0.3]),
            service=np.array([0.8, 0.5]),
            scan=scan,
            leaf_x=np.zeros((1, 12)),
            leaf_y=np.array([[210, 1, 0, 0, 1.0]]),
        )
    )
    return m


class PlannerTests(unittest.TestCase):
    def test_split(self):
        groups = [
            [r for r in bank() + evaluation() if r["split"] == g] for g in ("train", "val", "test")
        ]
        self.assertEqual([len(g) for g in groups], [60, 20, 48])
        for k in ("rack", "layout", "seed"):
            sets = [{str(r[k]) for r in g} for g in groups]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))
        self.assertEqual(sum(len(arms(r, "stress")) for r in groups[2]), 24)

    def test_firewall(self):
        for key in [
            "future",
            "seed",
            "layout",
            "door",
            "latch",
            "i",
            "target",
            "kind",
            "case",
            "outcome",
        ]:
            with self.assertRaises(ValueError):
                planner().score({**obs(), key: 1}, "multi")
        with self.assertRaises(ValueError):
            State.read(obs(hint=np.nan))

    def test_relocalize(self):
        o = obs(pushed=True, alarm=False)
        self.assertEqual(options(o), ["SCAN", "ASK"])
        self.assertEqual(program(o, "care"), "SCAN")
        self.assertEqual(options(obs(missing=True)), ["ASK"])

    def test_interlocks(self):
        for k, want in enumerate([["GRASP", "TURN"], ["TURN", "PUSH"], ["PUSH"]]):
            o = obs(k, verified=True, alarm=False)
            self.assertEqual(options(o), want + ["ASK"])
            self.assertEqual(list(State.read(o).legal()), options(o))
        for o in [obs(attempts=2), obs(tested=True), obs(history=["SCAN"] * 7)]:
            self.assertEqual(options(o), ["ASK"])
            self.assertEqual(list(State.read(o).legal()), ["ASK"])

    def test_clock(self):
        s = State.read(obs())
        x = s.advance(40, tested=True)
        self.assertAlmostEqual(x.tray - s.tray, 0.03)
        self.assertEqual(x.remaining, s.remaining - 40)
        self.assertTrue(timed(104, 100, 1) > timed(100, 100, 1) > timed(90, 100, 1))

    def test_contingency(self):
        m = planner()
        o = obs()
        values, meta = m.score(o, "multi")
        self.assertGreater(values["RESET"], values["ASK"])
        self.assertEqual(meta["modal_paths"]["RESET"], ["RESET", "SCAN", "PUSH", "SCAN", "GRASP"])
        m.service[:] = 0.0
        other, _ = m.score(o, "multi")
        self.assertLess(other["RESET"], other["ASK"])
        self.assertEqual(other["ASK"], values["ASK"])

    def test_deadline(self):
        o = obs(remaining=2)
        self.assertEqual(rule(o), "ASK")
        for policy in ("one", "multi"):
            q, _ = planner().score(o, policy)
            self.assertEqual(max(q, key=q.get), "ASK")
        self.assertEqual(reserve(o), 182)

    def test_horizon(self):
        m = planner()
        o = obs()
        original = m.score(o, "multi")
        a, d = m.score(o, "one")
        self.assertEqual(d["depth"], 1)
        self.assertGreater(original[1]["nodes"], d["nodes"])
        m.leaf_y[:, 1] = 0
        self.assertNotEqual(m.score(o, "one")[0], a)
        self.assertEqual(m.score(o, "multi"), original)

    def test_same_sensors(self):
        m = planner()
        self.assertEqual(m.score(obs(), "multi"), m.score(obs(hand=[1.0] * 9), "multi"))
        with self.assertRaises(ValueError):
            m.score(obs(), "unknown")


if __name__ == "__main__":
    unittest.main()
