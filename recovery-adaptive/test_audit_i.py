"""7I negative controls. No simulator, data archives, fitted weights or network required."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit_i as a
from design_i import evaluation
from driver_i import reference, drift, sample


def synthetic():
    return dict(
        params=[0.20, 12.0],
        prior=np.array([0.375, 0.375, 0.25]),
        mu=np.array([[12.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        spread=np.zeros((2, 3)),
    )


def measurements():
    props = np.zeros((24, 9))
    props[:, 7] = np.linspace(0.024, 0.04, len(props))
    props[:, 8] = -props[:, 7] * 0.97
    return dict(proprio=props, phases=np.array(["decide"] * 5 + ["recheck"] * 11 + ["scan"] * 7))


class Groups(unittest.TestCase):
    def test_source_overlap_and_bad_condition(self):
        plan = evaluation()
        self.assertEqual(a.isolation(plan)["origins"], 96)
        for name in ("seed", "rack", "layout", "condition", "latch", "target_bias", "split"):
            bad = copy.deepcopy(plan)
            if name == "layout":
                for r in bad[:12]:
                    r["layout"] = "BRGY"
            elif name == "split":
                bad[0][name] = "val"
            elif name == "latch":
                bad[0][name] = "none"
            elif name == "target_bias":
                bad[0][name] = 33.0
            else:
                bad[0][name] = bad[1 if name == "condition" else 12][name]
            with self.subTest(field=name), self.assertRaises(ValueError):
                a.isolation(bad)

    def test_registered_arms_and_delays(self):
        plan = evaluation()
        self.assertEqual(len(a.schedule(plan, "eval")), 288)
        self.assertEqual(len(a.schedule(plan, "stress")), 96)
        plan[0]["budget"] -= 1
        with self.assertRaises(ValueError):
            a.schedule(plan, "stress")
        with self.assertRaises(ValueError):
            a.schedule(plan, "unknown")

    def test_disturbance_clock_not_probe_index(self):
        for r in evaluation():
            for t in range(60):
                self.assertEqual(a.drift(r, t), drift(r, t))
            start = r["at"]
            self.assertEqual(a.drift(r, start - 1), r["zero"][0])
            if r["condition"] == "reverse":
                self.assertLess(a.drift(r, start - 1) * a.drift(r, start), 0)


class Measurements(unittest.TestCase):
    def test_settling_and_future_data_not_consumed(self):
        x = measurements()
        row = dict(evaluation()[0], decision=3)
        actual = a.reference_blocks(x, 16, row, 0)
        self.assertEqual(actual, reference(x["proprio"], 16, 3, row, 0))
        self.assertNotEqual(actual, a.reference_blocks(x, 16, row, 1))
        x["proprio"][:7, :] = np.nan
        x["proprio"][17:, :] = np.inf
        self.assertEqual(actual, a.reference_blocks(x, 16, row, 0))
        x["phases"][7] = "scan"
        with self.assertRaises(ValueError):
            a.reference_blocks(x, 16, row, 0)
        with self.assertRaises(ValueError):
            a.reference_blocks(measurements(), 16, row, -1)

    def test_pulse_bias_and_witness_use_two_exposure_times(self):
        x = measurements()
        x["actions"] = np.zeros((23, 7))
        x["phases"] = np.array(["pulse"] * 3 + ["release_pulse"] * 5 + ["scan"] * 15)
        row = dict(evaluation()[0], decision=0, at=4, duration=1, target_bias=-7.0, zero=[7.0] * 4)
        est = 3.0
        raw, witness, receipt = a.observe_pulse(a.f.Motion(x), row, 0, est)
        self.assertEqual(receipt["bias"], 7.0)
        self.assertEqual(witness, sample(x["proprio"], 8, 0, row, [7521, row["seed"], 0]))
        self.assertEqual(receipt["delta"], raw - est)
        self.assertEqual(receipt["bin"], a.g.category(raw - est))
        x["proprio"][9:, :] = np.nan
        self.assertEqual((raw, witness, receipt), a.observe_pulse(a.f.Motion(x), row, 0, est))

    def test_only_latest_pulse_can_change_epoch(self):
        props = synthetic()
        refs = [7.0, 8.0, 5.0]
        w, hist = a.h.posterior_grid(refs, *props["params"])
        est, sd = hist[-1]
        candidate = a.h.joint(w, est, props)
        prev = np.ones((3, 3, 3)) / 9.0
        r = dict(candidate=est, candidate_sd=sd, estimate=est, score=None, applied=True)
        with patch.object(a.h, "fit", return_value=props):
            after = a.verify_revision("fixed", refs, [0.0] * 6, r, -7.0, prev, 2)
            np.testing.assert_allclose(after.sum(axis=2), prev.sum(axis=2))
            np.testing.assert_allclose(after.sum(axis=1), candidate.sum(axis=1))
            with self.assertRaises(ValueError):
                a.verify_revision("fixed", refs, [0.0] * 6, dict(r, candidate_sd=0.0), -7.0, prev, 2)
            with patch.object(a, "projection", return_value=-0.03):
                rejected = dict(r, score=-0.03, estimate=-7.0, applied=False)
                prior = a.verify_revision("adaptive", refs, [0.0] * 6, rejected, -7.0, prev, 1)
                np.testing.assert_array_equal(prior, prev)
                with self.assertRaises(ValueError):
                    a.verify_revision(
                        "adaptive", refs, [0.0] * 6, dict(rejected, applied=True), -7.0, prev, 1
                    )


class Decisions(unittest.TestCase):
    def test_delayed_proposal_cannot_be_released(self):
        task = dict(mode="dynamic", delay=90, budget=200, decision=80)
        e = dict(
            generation=1,
            mode="dynamic",
            delay_ms=90,
            reserve=199,
            remaining=200,
            previous_timeout=False,
            limit=1,
            guard_ticks=1,
            slack_ticks=0,
            start=80,
            request_ns=0,
            deadline_ns=50000000,
            decision_ns=50000000,
            return_ns=50030000,
            worker_start_ns=1000000,
            predict_end_ns=3000000,
            worker_end_ns=93000000,
            control_thread=1,
            worker_thread=2,
            error=None,
            expired=True,
            timeout=True,
            discarded=True,
            fallback=True,
            reason="timeout",
            predict_ms=2.0,
            latency_ms=93.0,
            wait_ms=50.0,
            total_ms=50.03,
            fallback_ms=0.03,
            ticks=1,
            tick_ns=[1000],
            tick_cost_ms=[2.0],
            tick_intervals_ms=[],
        )
        a.f.clock(e, task, 1, 199, None)
        for delta in (
            dict(expired=False),
            dict(discarded=False),
            dict(fallback=False),
            dict(reason="model"),
            dict(worker_thread=1),
            dict(limit=4),
        ):
            with self.assertRaises(ValueError):
                a.f.clock(dict(e, **delta), task, 1, 199, None)

    def test_budget_defeats_high_gain(self):
        obs = dict(verified=False, remaining=165)
        gate = dict(base="ASK", gain=0.8, cost=0.035 + 0.12 * 19 / 30, slack=11, take=False)
        with patch.object(a, "projection", return_value=0.8):
            self.assertEqual(a.gate_decision("adaptive", obs, [], gate, "ASK"), "ASK")
            with self.assertRaises(ValueError):
                a.gate_decision("adaptive", obs, [], dict(gate, take=True), "ASK")
        forced = dict(gate, take=True, gain=None)
        self.assertEqual(a.gate_decision("fixed", obs, [], forced, "ASK"), "RECHECK")

    def test_finger_firewall_and_expired_reply(self):
        obs = dict(
            xy=[-0.08, 0.05],
            fences=[],
            hand=[0.03] * 9,
            tray=[-0.05, 0.015],
            remaining=300,
            verified=True,
            alarm=False,
            pushed=False,
            tested=True,
            scanned=1,
            attempts=0,
            missing=False,
            hint=0.0,
            history=["PULSE", "RESET", "SCAN"],
        )
        scores = dict(GRASP=0.2, TURN=0.5, ASK=-0.3)
        info = dict(belief=[1.0, 0.0, 0.0], voi={})
        seen = []

        def score(visible):
            seen.append(visible)
            return "TURN", list(scores), scores, info

        agent = SimpleNamespace(signals=[1], proposal=score, model=None)
        e = dict(
            obs=obs,
            signals=[1],
            values=scores,
            options=list(scores),
            detail=info,
            fallback=True,
            reply="TURN",
            chosen="GRASP",
        )
        self.assertEqual(a.query("h", obs, [1], e, agent, None, None), "GRASP")
        self.assertEqual(seen, [dict(obs, hand=[])])
        for change in (
            dict(signals=[2]),
            dict(chosen="TURN"),
            dict(obs=dict(obs, latch="hard")),
            dict(options=[*list(scores), "RECHECK"]),
            dict(values=dict(scores, TURN=0.6)),
        ):
            with self.assertRaises(ValueError):
                a.query("h", obs, [1], dict(e, **change), agent, None, None)

    def test_paired_measurements_can_have_different_adoption(self):
        pulse = dict(before=0.08, after=0.065, bias=8.0, witness=-2.0)
        e = dict(chosen="PULSE", ticks=1, pulse=pulse, recheck=None)
        p = dict(
            chosen="RECHECK",
            ticks=1,
            pulse=None,
            recheck=dict(refs=[1.0, 2.0, 3.0], candidate=2.0, applied=True),
        )
        forks = [((), 20, "a", {"signals": []}), (("PULSE",), 29, "b", {"signals": [1]})]
        row = dict(
            i=0,
            j=0,
            seed=123,
            refs=[8.0] * 4,
            condition="drift",
            events=[e, p],
            _audit=dict(forks=forks, origin="initial", terminal="finish"),
        )
        other = copy.deepcopy(row)
        other["events"][1]["recheck"]["applied"] = False
        self.assertEqual(a.pairing([row, other])["matched_diagnostic_receipts"], 2)
        for edit in (
            lambda x: x["events"][1]["recheck"]["refs"].__setitem__(0, 4.0),
            lambda x: x["events"][0]["pulse"].update(witness=2.0),
            lambda x: x["_audit"].update(terminal="changed"),
        ):
            damaged = copy.deepcopy(other)
            edit(damaged)
            with self.assertRaises(ValueError):
                a.pairing([row, damaged])


if __name__ == "__main__":
    unittest.main()
