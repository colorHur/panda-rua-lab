"""Synthetic checks for 7G. No environment, weights, or collected outputs."""

import json
import unittest

import numpy as np
import report_g as g


def trial(tools, delay=0, signal=2, policy="active", absent=False):
    """Construct a small table of physical receipts with consistent timestamps."""
    events, signals = [], []
    t = 3
    for seq, tool in enumerate(tools, 1):
        previous = bool(events and events[-1]["timeout"])
        cap = 1 if previous else 4
        latency = delay + 1
        timeout = latency > cap * 50
        wait = min(cap, 1 + latency // 50)
        start = 1_000_000_000 * seq
        poll = start + wait * 50_000_000
        remaining = 203 - t
        options = ["RESET", "TURN", "GRASP", "SCAN", "ASK"]
        if len(signals) < 2:
            options.append("PULSE")
        status = (
            "handoff"
            if tool == "ASK"
            else ("complete" if tool in g.PICKS and seq == len(tools) else "continue")
        )
        belief = ([0.5, 0.3, 0.2], [0.8, 0.1, 0.1], [0.1, 0.3, 0.6])[len(signals)]
        proposal = "RESET" if timeout else tool
        e = dict(
            generation=seq,
            previous_timeout=previous,
            mode="dynamic",
            delay_ms=delay,
            remaining=remaining,
            reserve=10,
            slack_ticks=remaining - 11,
            guard_ticks=1,
            limit=cap,
            control_thread=1,
            worker_thread=2,
            request_ns=start,
            deadline_ns=start + cap * 50_000_000,
            worker_start_ns=start,
            worker_end_ns=start + latency * 1_000_000,
            predict_end_ns=start + 1_000_000,
            decision_ns=poll,
            return_ns=poll,
            ticks=wait,
            tick_ns=[start + i * 50_000_000 for i in range(wait)],
            tick_intervals_ms=[50.0] * (wait - 1),
            tick_cost_ms=[0.5] * wait,
            expired=timeout,
            timeout=timeout,
            fallback=timeout,
            discarded=timeout,
            error=None,
            reason="timeout" if timeout else "model",
            predict_ms=1.0,
            latency_ms=latency,
            wait_ms=wait * 50,
            total_ms=wait * 50,
            fallback_ms=0.0,
            start=t,
            end=t + wait + (0 if tool == "ASK" else 8),
            status=status,
            chosen=tool,
            reply=proposal,
            options=options,
            values={k: int(k == proposal) for k in options},
            detail={"belief": belief},
            obs={"remaining": remaining, "history": list(tools[: seq - 1])},
            signals=signals.copy(),
            pulse={"bin": signal} if tool == "PULSE" else None,
        )
        if tool == "PULSE":
            signals.append(signal)
        events.append(e)
        t = e["end"]
    z = dict(
        states=np.zeros((t + 1, 73)),
        proprio=np.zeros((t + 1, 9)),
        enc=np.zeros((t + 1, 2)),
        requested=np.zeros((t, 7)),
        actions=np.zeros((t, 7)),
        phases=np.full(t, "park"),
        hits=np.zeros((t, 3)),
        touches=np.full(t, ""),
        guard=np.zeros((t, 25)),
        pads=np.zeros((t, 25)),
        yaw=np.zeros(t),
        initial_rgb=np.zeros((2, 2, 3)),
        overview=np.zeros((2, 2)),
        external=np.zeros(1),
        scans=np.zeros((tools.count("SCAN"), 2)),
    )
    action = "REQUEST" if tools[-1] == "ASK" else "SHIP"
    r = dict(
        policy=policy,
        mode="dynamic",
        decision=3,
        delay=delay,
        budget=200,
        target="R",
        latch="brief",
        action=action,
        ticks=t,
        events=events,
    )
    z["states"][:, 12:38:7] = 0.8205
    z["proprio"][:, 2] = 1.05
    z["proprio"][:, 7:9] = [0.04, -0.04]
    if absent:
        z["states"][:, 11] = 0.27
    if action == "SHIP":
        z["states"][-5:, 10:13] = [0.123, 0, 0.8385]
    r.update(g.truth(r, z))
    g.evidence(r, z)
    return r, z


class TestEvidence(unittest.TestCase):
    def test_fork_boundary_and_historical_signals(self):
        a, z = trial(["PULSE", "ASK"])
        b, _ = trial(["PULSE", "TURN"])
        c, _ = trial(["PULSE", "TURN"], signal=0)
        self.assertTrue(b["success"])
        self.assertEqual(a["events"][1]["_pre"], b["events"][1]["_pre"])
        self.assertEqual(a["events"][0]["_pre"], c["events"][0]["_pre"])
        self.assertNotEqual(a["events"][1]["_pre"], c["events"][1]["_pre"])
        t = a["events"][1]["start"]
        z["actions"][t, 0] = 4.0
        g.evidence(a, z)
        self.assertEqual(a["events"][1]["_pre"], b["events"][1]["_pre"])
        z["proprio"][t, 0] = 4.0
        g.evidence(a, z)
        self.assertNotEqual(a["events"][1]["_pre"], b["events"][1]["_pre"])
        a["events"][1]["signals"] = [0]
        with self.assertRaisesRegex(ValueError, "signals"):
            g.evidence(a, z)

    def test_early_request_uses_unique_legal_matched_orders(self):
        a, _ = trial(["PULSE", "ASK"])
        b, _ = trial(["PULSE", "TURN"])
        c, _ = trial(["PULSE", "TURN"], signal=1)
        d, _ = trial(["TURN"])
        subject = {1: a, 2: a, 3: a}
        refs = {1: b, 2: c, 3: d}
        result = g.ask_comparison(subject, [refs, refs])
        self.assertEqual(result["whole_order_request_gap"], 3)
        self.assertEqual(result["whole_order_success_gap"], 3)
        self.assertEqual(result["early_asks"], 1)
        self.assertEqual(result["verified_asks"], 1)
        self.assertEqual(result["unmatched_asks"], 2)
        self.assertEqual(result["early_fraction_of_verified_asks"], 1.0)
        a["events"][-1]["options"] = ["RESET", "ASK"]
        result = g.ask_comparison(subject, [refs])
        self.assertEqual(result["not_in_action_set"], 1)
        self.assertEqual((result["early_asks"], result["available_early_asks"]), (1, 0))
        a["events"][-1]["options"] = ["ASK"]
        self.assertEqual(g.ask_comparison(subject, [refs])["optional_asks"], 0)

    def test_clock_and_physical_labels(self):
        r, z = trial(["SCAN", "ASK"], delay=260)
        clock = g.clock_summary([r])
        self.assertEqual(clock["fallbacks"], 2)
        self.assertEqual(clock["changed_tools"], 2)
        self.assertEqual(clock["after_timeout_limits"], {"1": 1})
        self.assertEqual(clock["observed_hz"], 20.0)
        r["events"][1]["limit"] = 4
        with self.assertRaisesRegex(ValueError, "clock.limit"):
            g.evidence(r, z)
        s, z = trial(["GRASP"])
        z["guard"][-1, 1] = 1
        with self.assertRaisesRegex(ValueError, "physical label guard"):
            g.evidence(s, z)
        s.update(g.truth(s, z))
        self.assertTrue(s["delivered"])
        self.assertFalse(s["success"])

    def test_brier_aligned_before_second_measurement(self):
        a, _ = trial(["SCAN", "PULSE", "PULSE", "TURN"])
        b, _ = trial(["GRASP"])
        c, _ = trial(["RESET", "PULSE", "TURN"])
        r = g.diagnostic([a, b, c])
        self.assertEqual((r["orders"], r["selected"], r["received"], r["n"]), (3, 2, 1, 1))
        self.assertEqual(r["second_pulse"], 1)
        self.assertAlmostEqual(r["brier"]["prior"], 0.38)
        self.assertAlmostEqual(r["brier"]["posterior"], 0.06)
        self.assertAlmostEqual(r["ready_brier"]["delta"], -0.21)
        self.assertIsNone(r["by_latch"]["hard"]["brier"]["prior"])
        a["events"][2]["timeout"] = True
        self.assertEqual(g.diagnostic([a])["n"], 0)
        a["events"][2]["timeout"] = False
        a["events"][2]["detail"]["belief"] = [1.0, 1.0, 1.0]
        with self.assertRaisesRegex(ValueError, "invalid belief"):
            g.diagnostic([a])

    def test_pair_units_and_common_delivery(self):
        a, _ = trial(["TURN", "GRASP", "ASK"])
        b, _ = trial(["GRASP"])
        c, _ = trial(["RESET", "GRASP"])
        stats = g.stats([a, b])
        self.assertEqual((stats["empty_grasps"], stats["empty_tasks"]), (2, 1))
        self.assertEqual(stats["request_after_empty"], 1)
        left = {(0, 0): a, (1, 0): c}
        right = {(0, 0): b, (1, 0): b}
        paired = g.pair(left, right)
        self.assertEqual(paired["success"]["delta"], -50.0)
        self.assertEqual(paired["success"]["ci95"], [-100.0, 0.0])
        self.assertEqual(paired["empty_grasps"]["delta"], 1.0)
        self.assertEqual(paired["both_success"]["n"], 1)
        self.assertAlmostEqual(paired["both_success"]["delta_s"], 0.45)
        with self.assertRaisesRegex(ValueError, "unmatched task"):
            g.pair(left, {(0, 0): b})
        with self.assertRaisesRegex(ValueError, "unequal"):
            g.pair({**left, (0, 1): a}, {**right, (0, 1): b})
        left[0, 0] = dict(a, _initial="mismatch")
        with self.assertRaisesRegex(ValueError, "origin"):
            g.pair(left, right)

    def test_balanced_panels_and_stress_baseline(self):
        data = {}
        for cfg in g.evaluation():
            i, j = cfg["i"], cfg["j"]
            settings = [(p, 0) for p in g.POLICIES]
            if j < 2:
                settings.extend([("active", 90), ("active", 260)])
            for policy, delay in settings:
                tools = (
                    ["ASK"]
                    if j == 9 or delay == 260
                    else ["PULSE", "GRASP"]
                    if policy == "active" and j < 8
                    else ["GRASP"]
                )
                row, _ = trial(tools, delay, policy=policy, absent=j == 9)
                row.update({k: cfg[k] for k in ("kind", "case", "latch")})
                data[i, j, policy, delay] = row
        out = g.summarize(data)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["coverage"]["runs"], 324)
        self.assertEqual(out["panels"]["primary"]["active"]["success"], 48)
        self.assertEqual(out["panels"]["stockout"]["blind"]["request"], 6)
        self.assertEqual(out["probe"]["n"], 48)
        self.assertEqual(out["active_minus_blind_by_latch"]["hard"]["n"], 12)
        self.assertEqual(out["paired"]["active_minus_blind"]["resamples"], 46656)
        self.assertEqual(out["stress"]["paired"]["260_minus_0"]["success"]["delta"], -100.0)
        self.assertEqual(out["stress"]["rtc"]["0"]["tasks"], 12)
        self.assertIsNone(out["stress"]["rtc"]["0"]["observed_hz"])
        self.assertEqual(out["rtc"]["active"]["tasks"], 60)


if __name__ == "__main__":
    unittest.main()
