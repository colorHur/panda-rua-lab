"""Negative controls for the 7H offline audit. No models, recordings or simulator required."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import audit_h as a
from design_h import evaluation
from sensor_h import conditionals, sense


def history():
    p = np.zeros((26, 9))
    p[:, 7] = np.linspace(0.003, 0.04, len(p))
    p[:, 8] = -p[:, 7] * 0.95
    return dict(proprio=p, phases=np.array(["probe"] * 4 + ["release_probe"] * 12 + ["decide"] * 9))


def synthetic():
    return {
        "params": np.array([0.20, 12.0]),
        "prior": np.array([0.375, 0.375, 0.25]),
        "mu": np.array([[12.0, 0, 0], [8.0, 0, 0]]),
        "spread": np.array([[3.0, 0.1, 0.1], [1.0, 0.3, 0.3]]),
    }


class SensorTests(unittest.TestCase):
    def test_only_completed_reference_windows(self):
        x = history()
        offsets = [-8.0, 16.0, -8.0, -8.0]
        expected = sense(x["proprio"][4:17], 11, offsets)
        self.assertEqual(a.references(x, 16, 11, offsets), expected)
        x["proprio"][17:, :] = np.nan
        x["proprio"][:4, :] = np.nan
        self.assertEqual(a.references(x, 16, 11, offsets), expected)
        x["proprio"][16, 7] += 0.01
        observed = a.references(x, 16, 11, offsets)
        self.assertEqual(observed[:3], expected[:3])
        self.assertAlmostEqual(expected[3] - observed[3], 10)

    def test_invalid_windows(self):
        x = history()
        with self.assertRaises(ValueError):
            a.references(x, 15, 11, [0.0] * 4)
        x["phases"][5] = "release_pulse"
        with self.assertRaises(ValueError):
            a.references(x, 16, 11, [0.0] * 4)
        with self.assertRaises(ValueError):
            a.references(history(), 16, 11, [0.0] * 3)

    def test_calibration_before_discretization(self):
        raw = dict(before=0.08, after=0.065, delta=11.0, bin=2)
        for estimate, expected in ((0, 1), (0.001, 0), (-6, 2)):
            rec = a.corrected(raw, -8, estimate)
            self.assertEqual(rec["bin"], expected)
            self.assertEqual(rec["delta"], 3 - estimate)
        self.assertEqual(raw["delta"], 11.0)
        with self.assertRaises(ValueError):
            a.corrected(raw, np.nan, 0)

    def test_contaminated_reference_history(self):
        refs = [-9.0, -8.0, 16.0, -7.0]
        with patch("sensor_h.load_fit", return_value=synthetic()), patch.object(
            a, "fit", return_value=synthetic()
        ):
            cal = a.calibration("robust", refs)
            clean = a.calibration("robust", refs[:2] + [-8.0, -7.0])
            self.assertEqual(clean["track"][:2], cal["track"][:2])
            self.assertLess(abs(cal["estimate"] + 8), abs(a.calibration("mean", refs)["estimate"] + 8))
            self.assertEqual(a.calibration("raw", refs), dict(estimate=0.0, sd=0.0))
            with patch("sensor_h.calibrate", return_value=dict(cal, sd=0.0)):
                with self.assertRaises(ValueError):
                    a.calibration("robust", refs)

    def test_second_receipt_conditioned_on_first(self):
        p = synthetic()
        w, track = a.posterior_grid([3.0, 0.0, -2.0, 1.0], *p["params"])
        est = track[-1, 0]
        cells = a.joint(w, est, p)
        first, second = conditionals(w, est, p["mu"], p["spread"])
        reconstructed = first[:, :, None] * second.transpose(1, 0, 2)
        np.testing.assert_allclose(reconstructed, cells, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(cells[1], cells[2])
        self.assertGreater(np.max(abs(second[0] - second[2])), 0.01)
        model = SimpleNamespace(prior=p["prior"])
        obs = dict(alarm=True, tested=False, attempts=0)
        truth = p["prior"] * cells[:, 0, 2]
        truth /= truth.sum()
        detail = dict(belief=truth, voi={})
        a.robust_check(model, obs, [0, 2], {}, detail, cells)
        with self.assertRaises(ValueError):
            a.robust_check(model, obs, [0], {}, detail, cells)


class CausalTests(unittest.TestCase):
    def test_score_sees_only_available_bins_and_redacted_hand(self):
        o = dict(xy=[-0.08, 0.05], fences=[], hand=[0.031] * 9, tray=[-0.05, 0.015],
                 remaining=190, verified=True, alarm=False, pushed=False, tested=True,
                 scanned=1, attempts=0, missing=False, hint=0.0, history=["PULSE", "RESET", "SCAN"])
        q = {"GRASP": 0.0, "TURN": 1.0, "ASK": -0.1}
        detail = dict(belief=[1.0, 0.0, 0.0], voi={})
        seen = []

        def score(visible, signals, policy):
            seen.append((visible, signals, policy))
            return q, detail

        model = SimpleNamespace(score=score)
        e = dict(obs=o, signals=[2], values=q, detail=detail, options=list(q),
                 fallback=False, reply="TURN", chosen="TURN")
        r = dict(arm="robust", offsets=[8, 8], latch="reset", condition="plus")
        self.assertEqual(a.query(r, o, [2], e, model), "TURN")
        self.assertEqual(seen, [(dict(o, hand=[]), [2], "active")])
        for change in (dict(signals=[2, 0]), dict(obs=dict(o, offsets=[8, 8])),
                       dict(values=dict(q, TURN=0.5)), dict(fallback=True)):
            with self.assertRaises(ValueError):
                a.query(r, o, [2], dict(e, **change), model)

    def test_group_integrity(self):
        rows = evaluation()
        a.isolation(rows)
        self.assertEqual(len(a.schedule(rows, "eval")), 264)
        self.assertEqual(len(a.schedule(rows, "stress")), 24)
        for field in ("layout", "rack", "seed"):
            broken = copy.deepcopy(rows)
            broken[0][field] = broken[10][field]
            with self.assertRaises(ValueError):
                a.isolation(broken)
        wrong = copy.deepcopy(rows)
        next(r for r in wrong if r["condition"] == "spike")["zero"][0] += 2
        with self.assertRaises(ValueError):
            a.isolation(wrong)
        rows[0]["budget"] += 1
        with self.assertRaises(ValueError):
            a.schedule(rows, "eval")

    def test_bins_can_differ_while_physics_must_match(self):
        event = dict(chosen="PULSE", ticks=1, pulse=dict(before=0.08, after=0.064))
        forks = [((), 20, "a", {"signals": []}), (("PULSE",), 29, "b", {"signals": [1]})]
        row = dict(i=0, j=0, condition="plus", seed=29, refs=[8.0] * 4,
                   events=[event, dict(chosen="ASK", ticks=1, pulse=None)],
                   _audit=dict(forks=forks, origin="initial", terminal="finish"))
        other = copy.deepcopy(row)
        other["_audit"]["forks"][1][3]["signals"] = [0]
        self.assertEqual(a.pairing([row, other])["matched_pulses"], 1)
        for mutate in (
            lambda x: x["refs"].__setitem__(0, 0.0),
            lambda x: x["events"][0]["pulse"].update(after=0.07),
            lambda x: x["_audit"].update(terminal="different"),
            lambda x: x["_audit"]["forks"][1][3].update(tray=[0.0, 0.1]),
        ):
            damaged = copy.deepcopy(other)
            mutate(damaged)
            with self.assertRaises(ValueError):
                a.pairing([row, damaged])


if __name__ == "__main__":
    unittest.main()
