"""Synthetic regressions. No simulator, weights, or archived data required."""
import math
import unittest

from posttrain import FIRST, TOOLS, bandit_loss, legal_tools, pick, sft_loss, update_baseline, utility


class Decisions(unittest.TestCase):
    def test_receipt_mask(self):
        m = dict(history=[], verified=False, zone="free", alarm=True,
                 tested=False, attempts=0, pushed=False, missing=False)
        self.assertEqual(legal_tools(**m), FIRST)
        self.assertIn("RECHECK", legal_tools(**dict(m, history=["PULSE"])))
        m.update(verified=True, history=["SCAN", "GRASP"], attempts=1)
        self.assertEqual(legal_tools(**m), ("RESET", "ASK"))
        self.assertEqual(legal_tools(**dict(m, tested=True)), ("ASK",))
        self.assertEqual(legal_tools(**dict(m, missing=True)), ("ASK",))

    def test_online_tie_order(self):
        q = (1, 1, 0, 0, 0, 2, 0, 0)
        self.assertEqual(pick(q, TOOLS), "GRASP")
        self.assertEqual(pick(q, FIRST), "SCAN")
        self.assertEqual(pick(q, ("ASK",)), "ASK")
        for mask in ((), ("ASK", "ASK"), ("BAD",)):
            with self.assertRaises(ValueError):
                pick(q, mask)
        with self.assertRaises(ValueError):
            pick((*q[:-1], math.nan), FIRST)

    def test_sft_two_denominators(self):
        self.assertAlmostEqual(sft_loss((1000,) * 8, FIRST, "ASK"),
                               0.7 * math.log(4) + 0.3 * math.log(8))
        with self.assertRaises(ValueError):
            sft_loss((0,) * 8, FIRST, "TURN")

    def test_utility_caps_time(self):
        self.assertAlmostEqual(utility(success=False, unsafe=True, late=True,
                                       empty_order=True, used_fraction=3), -2.39)


class Objectives(unittest.TestCase):
    q = (0.4, -0.2, 0.8, 1.0, 1.1, 0.8, 0.0, -0.1)
    ref = (0.5, 0.3, -0.1, 0.4, -0.5, 0.3, 0.1, 0.0)
    rewards = dict(RESET=0.9, SCAN=0.1, PULSE=-0.3, ASK=-0.02)

    def test_exact_gradient_by_differences(self):
        step = bandit_loss(self.q, self.ref, self.rewards)
        for i, derivative in enumerate(step.gradient):
            def shifted(h):
                x = list(self.q)
                x[i] += h
                return bandit_loss(x, self.ref, self.rewards).loss
            numeric = (shifted(1e-5) - shifted(-1e-5)) / 2e-5
            self.assertAlmostEqual(numeric, derivative, places=8)
            if TOOLS[i] not in FIRST:
                self.assertEqual(derivative, 0.0)

    def test_reinforce_expectation_reads_only_the_chosen_reward(self):
        full = bandit_loss(self.q, self.ref, self.rewards)
        weights = {a: math.exp(self.q[TOOLS.index(a)]) for a in FIRST}
        expected = [0.0] * len(TOOLS)
        for tool in FIRST:
            def draw(population, *, weights, k):
                self.assertEqual((population, k), (FIRST, 1))
                self.assertAlmostEqual(sum(weights), 1.0)
                return [tool]
            step = bandit_loss(self.q, self.ref, {tool: self.rewards[tool]},
                               method="sampled", baseline=-0.2, draw=draw)
            for i, g in enumerate(step.gradient):
                expected[i] += weights[tool] * g / sum(weights.values())
        for got, wanted in zip(expected, full.gradient):
            self.assertAlmostEqual(got, wanted)
        self.assertAlmostEqual(update_baseline(0.1, [0.8, -0.2]), 0.12)


if __name__ == "__main__":
    unittest.main()
