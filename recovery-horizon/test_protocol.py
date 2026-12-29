"""Protocol integrity and fallback tests. All inputs are synthetic or generated configuration."""

import json
import unittest

import numpy as np
from legacy_e import old_task
from scheduler_e import Scheduler, limit

from design_e import POLICIES, arms, bank, evaluation, interventions


class Protocol(unittest.TestCase):
    def test_splits(self):
        seen = {}
        for r in bank() + evaluation():
            for k in ("seed", "layout", "rack"):
                key = k, json.dumps(r[k])
                self.assertEqual(seen.setdefault(key, r["split"]), r["split"])
        self.assertEqual(len({r["seed"] for r in bank() + evaluation()}), 134)
        self.assertEqual(len({json.dumps(r["rack"]) for r in bank() + evaluation()}), 22)
        self.assertEqual(len({r["layout"] for r in bank() + evaluation()}), 22)
        for i in range(12):
            old = old_task(i)
            for r in evaluation():
                self.assertNotEqual(old["layout"], r["layout"])
                self.assertNotEqual(old["seed"], r["seed"])

    def test_shift_and_assignment(self):
        for r in bank():
            self.assertLess(abs(np.array(r["rack"])[:, 0] + 0.054).max(), 0.014)
            self.assertEqual("RA" in interventions(r), r["jam"] >= 2)
        for r in evaluation():
            self.assertGreater(abs(np.array(r["rack"])[:, 0] + 0.054).min(), 0.017)
            self.assertEqual(sorted(arms(r)), sorted((p, "dynamic", 0) for p in POLICIES))
        self.assertEqual(sum(len(interventions(r)) for r in bank()), 208)
        self.assertEqual(sum(len(arms(r)) for r in evaluation()), 324)

    def test_expired_reply_and_generation(self):
        ticks = []
        with Scheduler() as scheduler:
            chosen, receipt = scheduler.choose(
                lambda: "REGRASP",
                lambda: "ASK",
                lambda: ticks.append("hold"),
                90,
                5,
                138,
                "dynamic",
            )
            self.assertEqual(chosen, "ASK")
            self.assertTrue(receipt["timeout"])
            _, next_receipt = scheduler.choose(
                lambda: "ASK", lambda: "ASK", lambda: ticks.append("hold"), 0, 200, 138, "dynamic"
            )
        self.assertEqual(receipt["reply"], "REGRASP")
        self.assertTrue(receipt["discarded"])
        self.assertEqual(next_receipt["limit"], 1)
        self.assertEqual(next_receipt["generation"], 2)
        self.assertEqual(len(ticks), 2)
        self.assertEqual(limit(200, 138, False, "dynamic"), 4)


if __name__ == "__main__":
    unittest.main()
