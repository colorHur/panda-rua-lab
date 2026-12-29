"""Synthetic 7E tests, including a tiny in-memory numerical archive format fixture."""

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import metrics_e as metrics


def archive(before=0, after=0):
    """Valid NumPy v1 unsigned-byte arrays, constructed using the standard library."""
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for name in "states proprio enc requested actions wrist poses axes initial_rgb overview full side".split():
            b = bytearray(20)
            if name == "actions":
                b[4], b[9] = before, after
            head = repr({"descr": "|u1", "fortran_order": False, "shape": (20, 1)}).encode()
            head += b" " * (-(len(head) + 11) % 64) + b"\n"
            z.writestr(
                name + ".npy", b"\x93NUMPY\x01\x00" + len(head).to_bytes(2, "little") + head + b
            )
    return output.getvalue()


def event(seq, ask=False):
    t = 3 if seq == 1 else 9
    start = seq * 1_000_000_000
    tool = "NEAR" if seq == 1 else "ASK" if ask else "REGRASP"
    rem = 21 - t
    return dict(
        generation=seq,
        mode="dynamic",
        delay_ms=0,
        previous_timeout=False,
        start=t,
        options=["NEAR"] if seq == 1 else ["REGRASP", "ASK"],
        obs=dict(stage="start" if seq == 1 else "empty", attempts=seq - 1, remaining=rem),
        chosen=tool,
        reply=tool,
        reason="model",
        error=None,
        forced=None,
        values=None if seq == 1 else {"REGRASP": 1, "ASK": 0},
        picked=tool != "ASK",
        photo=0 if seq == 1 else None,
        limit=4,
        remaining=rem,
        reserve=5,
        slack_ticks=rem - 6,
        guard_ticks=1,
        request_ns=start,
        deadline_ns=start + 200_000_000,
        decision_ns=start + 50_000_000,
        return_ns=start + 50_000_000,
        worker_start_ns=start,
        predict_end_ns=start + 3_000_000,
        worker_end_ns=start + 3_000_000,
        worker_thread=2,
        control_thread=1,
        ticks=1,
        tick_ns=[start],
        tick_intervals_ms=[],
        tick_cost_ms=[1.0],
        timeout=False,
        expired=False,
        fallback=False,
        discarded=False,
        predict_ms=3.0,
        latency_ms=3.0,
        wait_ms=50.0,
        total_ms=50.0,
        fallback_ms=0.0,
    )


def row(i, j, policy):
    ask = policy == "plan" and j == 0
    present = j != 7
    es = [] if j >= 6 else [event(1), event(2, ask)]
    return dict(
        i=i,
        j=j,
        policy=policy,
        mode="dynamic",
        delay=0,
        case="steady" if present else "stockout",
        seed=10 * i + j,
        layout=str(i),
        target="R",
        budget=20,
        closed=j != 8,
        speed=0.02,
        start=-0.17,
        event=False,
        absent=not present,
        jam=[1, 1, 1, 2, 2, 3, 0, 0, 0][j],
        decision=1,
        ticks=10 if ask else 16,
        success=not ask,
        action="REQUEST" if ask or not present else "SHIP",
        delivered=not ask and present,
        events=es,
        late=False,
        wrong=False,
        wrong_pick=False,
        drop=False,
        contact=False,
    )


class TestMetrics(unittest.TestCase):
    def test_cli_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = archive()
            for i in range(6):
                for j in range(9):
                    for policy in ("strong", "guard", "legacy", "point", "one", "plan"):
                        p = root / f"w{i % 4}" / f"{i}-{j}-{policy}-dynamic-0"
                        p.mkdir(parents=True)
                        (p / "result.json").write_text(json.dumps(row(i, j, policy)))
                        (p / "trace.npz").write_bytes(data)
            result = json.loads(
                subprocess.check_output([sys.executable, "-B", metrics.__file__, tmp])
            )
            (p / "result.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing 1"):
                metrics.load(root)
        self.assertEqual(result["coverage"]["runs"], 324)
        self.assertEqual(len(result["paired"]), 5)
        plan = result["panels"]["primary"]["plan"]
        self.assertEqual(plan["n"], 36)
        self.assertEqual(plan["success"], 30)
        self.assertEqual(plan["vs_strong"]["strong_on_time_opportunities"], 36)
        self.assertEqual(plan["vs_strong"]["avoidable_asks"], 6)
        self.assertEqual(plan["vs_strong"]["early_ask_rate"], 1 / 6)
        self.assertEqual(result["panels"]["stockout"]["plan"]["request"], 6)
        self.assertEqual(result["panels"]["normal"]["strong"]["delivered"], 6)
        delta = result["paired"]["plan_minus_strong"]
        self.assertEqual(delta["success"]["lower"], 6)
        self.assertEqual(delta["success"]["ci95"], [-100 / 6, -100 / 6])
        self.assertEqual(delta["both_delivered"], dict(n=30, delta_s=0.0))
        self.assertEqual(delta["resamples"], 46656)
        self.assertIsNone(result["rtc"]["legacy"]["observed_hz"])

    def test_prefix_stops_before_action(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = row(0, 0, "plan"), row(0, 0, "strong")
            a["_trace"], b["_trace"] = Path(d) / "a", Path(d) / "b"
            a["_trace"].write_bytes(archive(after=1))
            b["_trace"].write_bytes(archive())
            self.assertTrue(metrics.matched(a, b, 1))
            a["_trace"].write_bytes(archive(before=1))
            a.pop("_prefix")
            out = metrics.early_ask({0: a}, {0: b}, True)
            self.assertEqual(out["unverified_asks"], 1)
            self.assertIsNone(out["early_ask_rate"])
            self.assertEqual(out["avoidable_asks"], 0)
            a["_trace"].unlink()
            self.assertFalse(metrics.matched(a, b, 1))

    def test_mismatched_observation_or_action_is_excluded(self):
        ref = row(0, 0, "strong")
        for key, value in (("chosen", "FAR"), ("ticks", 2), ("obs", {}), ("start", 17)):
            a = row(0, 0, "plan")
            a["events"][0][key] = value
            self.assertFalse(metrics.matched(a, ref, 1))
        ref["events"] = []
        self.assertEqual(metrics.early_ask({0: a}, {0: ref}, True)["unverified_asks"], 1)

    def test_bootstrap_exact_block_quantiles(self):
        self.assertEqual(metrics.interval([-1, 0, 1], 2, 100), [-50.0, 50.0])
        self.assertEqual(metrics.interval([0] * 6, 6, 100), [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            metrics.pair({(0, 0): {}}, {(1, 0): {}})

    def test_clock_faults(self):
        ref = row(0, 1, "plan")
        metrics.replay_clock(ref)
        for key, bad in (
            ("limit", 2),
            ("previous_timeout", True),
            ("expired", True),
            ("deadline_ns", 100),
            ("worker_thread", 1),
            ("generation", 2),
            ("wait_ms", 12.0),
            ("chosen", "UNAVAILABLE"),
            ("remaining", 50),
        ):
            item = copy.deepcopy(ref)
            item["events"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                metrics.replay_clock(item)


if __name__ == "__main__":
    unittest.main(verbosity=2)
