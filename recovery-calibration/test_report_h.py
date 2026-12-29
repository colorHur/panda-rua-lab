"""Offline tests with the published synthetic 7G fixture and the 7H schedule."""

from contextlib import nullcontext
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import report_h as h
from design_h import assignments
from test_report_g import trial


def fake_order(cfg):
    """No simulator. Make a physically labelled toy order with a unique prefix."""
    i, j, arm, delay = (cfg[k] for k in ("i", "j", "arm", "delay"))
    if j == 9 or delay == 260:
        tools = ["ASK"]
    elif j == 8 or j == 7:
        tools = ["GRASP"]
    elif arm == "raw" and j == 0 and cfg["condition"] != "clean":
        tools = ["PULSE", "GRASP", "ASK"]
    else:
        tools = ["PULSE", "TURN"]
    row, z = trial(tools, delay=delay, signal=int(arm == "robust"), absent=j == 9)
    row.update(cfg)
    row.update(refs=[x + 1. for x in cfg["zero"]], calibration_ms=.25,
               estimate=0. if arm == "raw" else cfg["offsets"][0] + 1.,
               sd=0. if arm == "raw" else 2.)
    z["states"][0, 0] = 10*i+j
    if cfg["target"] == "G":
        z["states"][:, 10:24] = np.roll(z["states"][:, 10:24], 7, axis=1)
    for e in row["events"]:
        e["remaining"] = e["obs"]["remaining"] = row["budget"] - (e["start"] - row["decision"])
        e["slack_ticks"] = e["remaining"] - e["reserve"] - 1
        del e["_pre"]
    del row["_initial"]
    return row, z


def fake_archives():
    """Run the real assignment loader against memory-backed JSON and traces."""
    base = Path("synthetic")
    records, traces = {}, {}
    for stage in ("eval", "stress"):
        for rel, spec in assignments(stage).items():
            folder = base / (stage + "1") / rel
            row, z = fake_order(spec)
            records[folder / "result.json"] = json.dumps(row, allow_nan=False)
            traces[folder / "trace.npz"] = z

    def glob(path, pattern):
        source = records if pattern.endswith("json") else traces
        return [p for p in source if p.is_relative_to(path)]

    def load(p, allow_pickle):
        assert not allow_pickle
        return nullcontext(traces[p])

    with patch.object(Path, "glob", glob), patch.object(Path, "read_text", lambda p, **kw: records[p]), \
            patch.object(np, "load", load):
        return h.load(base)


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fake_archives()
        cls.out = h.summarize(cls.rows)

    def test_panels_and_matching(self):
        result = self.out
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["coverage"]["runs"], 288)
        self.assertEqual(result["coverage"]["distinct_orders"], 60)
        self.assertEqual(result["coverage"]["conditions"], {"minus": 16, "plus": 16, "spike": 16})
        self.assertEqual(result["panels"]["primary"]["raw"]["empty_grasps"], 6)
        self.assertEqual(result["panels"]["clean"]["raw"]["empty_grasps"], 0)
        self.assertEqual(result["panels"]["normal"]["raw"]["success"], 6)
        self.assertEqual(result["panels"]["stockout"]["raw"]["request"], 6)
        self.assertEqual(result["strata"]["condition"]["spike"]["mean"]["n"], 16)
        self.assertEqual(result["strata"]["latch"]["hard"]["raw"]["n"], 12)
        pair = result["paired"]["robust_minus_raw"]
        self.assertEqual(pair["success"]["ci95"], [12.5, 12.5])
        self.assertEqual(pair["success"]["higher"], 6)
        self.assertEqual(pair["both_success"]["n"], 42)
        self.assertEqual(pair["both_success"]["delta_s"], 0.)
        self.assertEqual(result["shifted_minus_clean"]["raw"]["request"]["delta"], 12.5)
        self.assertEqual(pair["resamples"], 46656)

    def test_calibration_includes_unprobed_and_uses_first_offset(self):
        self.assertEqual(self.out["calibration"]["primary"]["mean"]["n"], 48)
        self.assertEqual(self.out["probe"]["primary"]["mean"]["n"], 42)
        self.assertEqual(self.out["calibration"]["clean"]["raw"]["rmse_mm"], 0.)
        rows = [dict(estimate=3., offsets=[1., 100.], sd=0.),
                dict(estimate=-1., offsets=[3., 100.], sd=0.)]
        metrics = h.calibration(rows)
        self.assertEqual(metrics["mae_mm"], 3.)
        self.assertEqual(metrics["bias_mm"], -1.)
        self.assertAlmostEqual(metrics["rmse_mm"], math.sqrt(10))
        with self.assertRaisesRegex(ValueError, "calibration"):
            h.calibration([dict(rows[0], estimate=float("nan"))])

    def test_nonlinear_rmse_inside_block_resample(self):
        def arm(values):
            return {(i, 0): dict(estimate=v, offsets=[0., 0.]) for i, v in enumerate(values)}
        result = h.error_pair(arm([0., 4.]), arm([0., 2.]))
        self.assertEqual(result["mae_mm"]["delta"], 1.)
        self.assertAlmostEqual(result["rmse_mm"]["delta"], math.sqrt(2.))
        self.assertEqual(result["rmse_mm"]["ci95"], [0., 2.])

    def test_first_probe_requires_temporal_and_physical_match(self):
        a, _ = trial(["PULSE", "PULSE", "ASK"], signal=0)
        b, _ = trial(["PULSE", "GRASP"], signal=2)
        r = h.joint_probe({1:a}, {1:b})
        self.assertEqual((r["n"], r["changed_bin"]), (1, 1))
        self.assertAlmostEqual(r["brier"]["left_posterior"], .06)
        b["events"][1]["_pre"] = ("different motion", "receipt")
        r = h.joint_probe({1:a}, {1:b})
        self.assertEqual((r["n"], r["both_scored"]), (0, 1))
        self.assertIsNone(r["brier"]["delta"])
        a["events"][1]["timeout"] = True
        self.assertIsNone(h.first_read(a))

    def test_reject_unmatched_or_duplicate_source(self):
        rows = self.rows
        with self.assertRaisesRegex(ValueError, "coverage"):
            h.group(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            h.group(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "initial evidence"):
            h.group(rows[:-1] + [dict(rows[-1], _initial="changed")])
        with self.assertRaisesRegex(ValueError, "sensor draws"):
            h.group(rows[:-1] + [dict(rows[-1], refs=[-100., 0., 0., 0.])])
        with self.assertRaisesRegex(ValueError, "stress calibration"):
            h.group(rows[:-1] + [dict(rows[-1], estimate=999.)])

    def test_delay_baseline_reuses_only_paired_primary_orders(self):
        s = self.out["stress"]
        self.assertEqual(s["rtc"]["0"]["tasks"], 12)
        self.assertEqual(self.out["rtc"]["primary"]["robust"]["tasks"], 48)
        self.assertEqual(self.out["rtc"]["primary"]["robust"]["calibration_ms"]["p95"], .25)
        self.assertEqual(s["rtc"]["260"]["timeouts_per_order"], {"1": 12})
        self.assertEqual(s["rtc"]["260"]["timeout_orders"], 12)
        self.assertEqual(s["rtc"]["90"]["observed_hz"], 20.)
        self.assertIsNone(s["rtc"]["0"]["observed_hz"])
        self.assertEqual(s["paired"]["260_minus_0"]["success"]["delta"], -100.)


if __name__ == "__main__":
    unittest.main()
