"""7I aggregation tests on synthetic orders without simulator state or model weights."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import report_i as rep


def fake(i, j, arm, delay=0):
    """Fixed policy pays even for a small residual. Delay may block execution."""
    condition = rep.CONTROL.get(j, "drift" if j % 2 == 0 else "reverse")
    tick = 37
    es = []
    colliding = j == 0 and arm == "h"
    stockout = j == 11
    probe = j < 10 and delay != 260
    recheck = probe and (arm == "fixed" or (arm == "adaptive" and j % 2 == 0))

    def push(tool, duration, **extra):
        nonlocal tick
        timeout = delay == 260
        nxt = tick + duration
        e = {
            "start": tick,
            "end": nxt,
            "ticks": 1,
            "chosen": tool,
            "status": "continue",
            "reply": "SCAN" if timeout else tool,
            "timeout": timeout,
            "expired": timeout,
            "discarded": timeout,
            "fallback": timeout,
            "predict_ms": 1.4,
            "latency_ms": delay + 2.0,
            "tick_intervals_ms": [],
            "values": {"score": 1.0},
            "detail": {},
        }
        e.update(extra)
        es.append(e)
        tick = nxt

    if probe:
        push("PULSE", 9, pulse={"bias": -7.0, "estimate": 8.0, "bin": 0})
        if recheck:
            push(
                "RECHECK",
                12,
                recheck={"estimate": -6.0, "applied": j != 1, "bin": 1},
                revision_ms=0.08,
                detail={"gate": {}},
            )
    if colliding:
        push("GRASP", 70)
        push("TURN", 80)
    if colliding or stockout or not probe and j < 10:
        push("ASK", 1, status="handoff")
        action = "REQUEST"
    else:
        push("TURN", 165, status="complete")
        action = "SHIP"

    return dict(
        i=i,
        j=j,
        target="R",
        layout=str(i % 2),
        rack=[i],
        fences=[],
        case="hidden",
        arm=arm,
        split="test",
        mode="dynamic",
        seed=i * 20 + j,
        condition=condition,
        latch=("brief", "reset", "hard")[j % 3],
        decision=37,
        ticks=tick,
        budget=203,
        delay=delay,
        absent=stockout,
        success=action == "SHIP" or stockout,
        action=action,
        calibration_ms=0.05,
        at=2,
        duration=3,
        target_bias=-7.0,
        tail_at=6,
        tail=0.0,
        events=es,
        delivered=action == "SHIP",
        late=False,
        refs=[8.0] * 4,
        zero=[8.0] * 4,
        speed=0.005,
        start=0.18,
        _initial=f"{i},{j}",
        _first="same" if probe else None,
        **{k: False for k in rep.HAZARDS},
    )


def full():
    return [
        fake(i, j, arm, d)
        for i in range(8)
        for j in range(12)
        for arm in rep.ARMS
        for d in ([0, 90, 260] if j < 2 else [0])
    ]


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = full()
        cls.result = rep.summarize(cls.data)

    def test_coverage_and_denominators(self):
        out = self.result
        self.assertEqual(out["coverage"]["runs"], 384)
        self.assertEqual(out["coverage"]["distinct_orders"], 96)
        primary = out["panels"]["primary"]
        self.assertEqual(primary["h"]["empty_grasps"], 16)
        self.assertEqual(primary["h"]["empty_tasks"], 8)
        self.assertEqual(primary["h"]["rates"]["empty_tasks"], 1 / 8)
        self.assertEqual(primary["adaptive"]["recheck_tasks"], 32)
        self.assertEqual(primary["adaptive"]["mean_recheck_s"], 0.3)
        self.assertEqual(out["panels"]["stockout"]["adaptive"]["success"], 8)
        self.assertEqual(out["strata"]["condition"]["reverse"]["adaptive"]["n"], 32)
        self.assertEqual(out["stress"]["0"]["panels"]["h"]["n"], 16)
        self.assertEqual(out["stress"]["260"]["rtc"]["adaptive"]["fallbacks"], 16)
        self.assertIsNone(out["stress"]["260"]["panels"]["adaptive"]["after_mae_mm"])
        self.assertIsNone(out["rtc"]["h"]["control_interval_ms"]["p95"])

    def test_first_pulse_no_hindsight(self):
        m = self.result["common_first"]["primary"]
        self.assertEqual(m["n"], 64)
        self.assertEqual(m["arms"]["adaptive"]["before_mae_mm"], 15.0)
        self.assertEqual(m["arms"]["adaptive"]["after_mae_mm"], 8.0)
        self.assertEqual(m["arms"]["fixed"]["rechecked"], 64)
        self.assertEqual(m["arms"]["fixed"]["updated"], 56)
        self.assertEqual(m["arms"]["fixed"]["after_mae_mm"], 2.75)
        r = fake(0, 0, "adaptive")
        r["events"][1]["recheck"]["applied"] = False
        self.assertEqual(rep.readings(r)[0]["after"], 15.0)

    def test_common_motion_requires_all_arms_and_history(self):
        rows = {a: {0: fake(0, 0, a)} for a in rep.ARMS}
        rows["fixed"][0]["_first"] = "other"
        self.assertEqual(rep.common_first(rows)["all_probed"], 1)
        self.assertEqual(rep.common_first(rows)["n"], 0)
        rows["fixed"][0]["_first"] = "same"
        rows["adaptive"][0]["events"][0]["ticks"] = 2
        self.assertEqual(rep.common_first(rows)["n"], 0)
        rows["adaptive"][0]["events"][0]["ticks"] = 1
        rows["h"][0]["events"][0]["pulse"]["bias"] = -12.0
        with self.assertRaisesRegex(ValueError, "first-pulse bias"):
            rep.common_first(rows)

    def test_clustered_resampling_and_time(self):
        pair = self.result["paired"]["adaptive_minus_h"]
        self.assertEqual(pair["success"]["higher"], 8)
        self.assertEqual(pair["success"]["ci95"], [12.5, 12.5])
        self.assertEqual(pair["both_success"]["n"], 56)
        self.assertAlmostEqual(pair["both_success"]["delta_s"], 0.6 * 3 / 7)
        self.assertEqual(
            self.result["paired"]["adaptive_minus_fixed"]["rechecks"]["delta"], -0.5
        )
        left = {(i, j): fake(i, j, "adaptive") for i in range(2) for j in range(2)}
        right = {k: dict(v, success=bool(k[0])) for k, v in left.items()}
        p = rep.paired(left, right)
        self.assertEqual(p["success"]["ci95"], [0.0, 100.0])
        self.assertEqual(p["success"]["delta"], 50.0)

    def test_missing_duplicates_and_contamination(self):
        r = self.data[0]
        for rows, reason in [
            (self.data[:-1], "coverage"),
            (self.data + [r], "duplicate"),
            ([dict(r, refs=[-7] * 4)] + self.data[1:], "references"),
            ([dict(r, _initial="corrupt")] + self.data[1:], "origin"),
            ([dict(r, split="train")] + self.data[1:], "split"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                rep.group(rows)

    def test_invalid_recheck(self):
        r = fake(0, 0, "adaptive")
        r["events"][1]["end"] -= 1
        with self.assertRaisesRegex(ValueError, "unbilled"):
            rep.record(r)
        r["events"] = r["events"][1:]
        with self.assertRaisesRegex(ValueError, "unpaired"):
            rep.record(r)

    def test_public_table_recomputes_from_counts(self):
        output = json.loads(json.dumps(self.result, allow_nan=False))
        output["panels"]["primary"]["h"]["rates"]["success"] = 0
        self.assertIn("56 (87.5%)", rep.table(output))
        output["panels"]["primary"]["h"]["success"] = 65
        with self.assertRaisesRegex(ValueError, "invalid count"):
            rep.table(output)
        private = {
            "i",
            "j",
            "seed",
            "events",
            "obs",
            "rack",
            "target",
            "refs",
            "_initial",
            "_first",
        }

        def scan(d):
            if isinstance(d, dict):
                self.assertFalse(private.intersection(d))
                for value in d.values():
                    scan(value)
            elif isinstance(d, list):
                for value in d:
                    scan(value)

        scan(output)

    def test_summary_svg_is_self_contained(self):
        from chart_i import render

        svg = render(self.result)
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("56/64", svg)
        self.assertNotIn("href", svg)
        self.assertNotIn("result.json", svg)

    def test_sensor_exposure_does_not_filter_denominator(self):
        rows = [fake(1, j, "adaptive") for j in range(3)]
        rows[0]["events"][0]["pulse"]["bias"] = 8.0
        p = rep.panel(rows)
        self.assertEqual(p["shifted_at_pulse_tasks"], 2)
        self.assertEqual(p["reversed_at_pulse_tasks"], 2)
        self.assertEqual(p["n"], 3)

    def test_loader_requires_both_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            rep.load(Path(tmp))


if __name__ == "__main__":
    unittest.main()
