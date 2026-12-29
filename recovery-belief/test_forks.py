"""Portable negative controls for matched 7G handoff interventions. No robot or recordings needed."""

import copy
from unittest.mock import patch
import unittest

import audit_forks as a


def observation(**kwargs):
    data = dict(
        xy=[-0.08, 0.04],
        fences=[],
        hand=[0.0] * 9,
        tray=[-0.07, 0.016],
        remaining=180,
        alarm=True,
        verified=True,
        tested=False,
        pushed=False,
        scanned=0,
        attempts=0,
        missing=False,
        hint=0.0,
        history=[],
    )
    data.update(kwargs)
    return data


def event(tool, start=5, pre="source", history=(), signals=()):
    o = observation(history=list(history))
    return dict(
        start=start,
        end=start + 1,
        _pre=pre,
        _commit="hold",
        status="handoff" if tool == "ASK" else "complete",
        chosen=tool,
        reply=tool,
        signals=list(signals),
        pulse=None,
        ticks=1,
        timeout=False,
        fallback=False,
        obs=o,
        options=["RESET", "GRASP", "TURN", "ASK"],
        values={},
        detail={},
        width=None,
        found={},
        photo=None,
        remaining=180,
        reserve=187,
        previous_timeout=False,
        limit=1,
    )


def parent(policy="multi"):
    return dict(
        policy=policy,
        i=0,
        j=0,
        _initial="k",
        _audit=dict(origin="s"),
        initial=2,
        decision=5,
        probe_width=0.079,
        seed=373,
        layout="BRGY",
        budget=180,
        ticks=6,
        action="REQUEST",
        events=[event("ASK")],
        success=False,
        delivered=False,
        late=False,
        wrong=False,
        wrong_pick=False,
        guard=False,
        drop=False,
        contact=False,
    )


def success(policy="rule", tool="GRASP"):
    row = parent(policy)
    row.update(
        action="SHIP", events=[event(tool)], success=True, delivered=True, ticks=115, fork_index=0
    )
    row["events"][0]["end"] = row["ticks"]
    return row


class InterventionTests(unittest.TestCase):
    def test_budget_gate_and_tie_order(self):
        options = ["RESET", "SCAN", "GRASP", "PULSE", "ASK"]
        self.assertEqual(a.continuation(observation(remaining=220), options), "RESET")
        self.assertEqual(a.continuation(observation(remaining=219), options), "SCAN")
        self.assertEqual(a.continuation(observation(), ["TURN", "GRASP", "RESET"]), "GRASP")
        self.assertEqual(a.continuation(observation(), ["PUSH", "RESET"]), "RESET")

    def test_forced_order_not_a_learned_score(self):
        r = dict(policy="multi", fork_index=0)
        e = event("GRASP")
        e["values"] = {tool: float(tool == "GRASP") for tool in e["options"]}
        e["detail"] = dict(intervention="continue")
        self.assertEqual(a.query(r, e["obs"], [], e, None), "GRASP")
        for changed in (
            dict(detail={}),
            dict(reply="PULSE"),
            dict(chosen="ASK"),
            dict(values={**e["values"], "RESET": 0.15}),
        ):
            with self.assertRaises(ValueError):
                a.query(r, e["obs"], [], dict(e, **changed), None)

    def test_singleton_is_forced_stop_only_after_intervention(self):
        r, e = dict(policy="multi", branch=None, fork_index=0), event("ASK")
        e.update(obs=observation(attempts=2, history=["TURN", "GRASP"]), options=["ASK"])
        self.assertEqual(a.query(r, e["obs"], [], e, None), "ASK")
        with self.assertRaises(ValueError):
            a.query(dict(r, fork_index=2), e["obs"], [], e, None)

    def test_only_real_discretionary_fault_handoffs(self):
        row = parent()
        self.assertTrue(a.optional(row))
        self.assertFalse(a.optional(dict(row, j=8)))
        self.assertFalse(a.optional(dict(row, policy="blind")))
        row["events"][-1]["options"] = ["ASK"]
        self.assertFalse(a.optional(row))

    def test_shadow_ask_and_commit_evidence(self):
        original = parent()
        child = success("multi")
        with patch.object(a.g, "query", return_value="ASK"):
            a.match(original, child, None)
            for key, value in (("_pre", "other"), ("_commit", "other"), ("signals", [0])):
                bad = copy.deepcopy(child)
                bad["events"][0][key] = value
                with self.assertRaises(ValueError):
                    a.match(original, bad, None)
        with patch.object(a.g, "query", return_value="GRASP"):
            with self.assertRaises(ValueError):
                a.match(original, child, None)

    def test_past_pulse_must_match(self):
        original, child = parent("active"), success("active")
        for r in (original, child):
            e = event("PULSE", start=4)
            e.update(pulse=dict(delta=3.1, bin=1), status="continue")
            r["events"].insert(0, e)
        child["fork_index"] = 1
        child["events"][0]["pulse"]["delta"] = 3.2
        with self.assertRaisesRegex(ValueError, "history.pulse"):
            a.match(original, child, None)


class EvidenceTests(unittest.TestCase):
    def test_ineligible_and_nonmatching_successes_do_not_prove_avoidable_handoff(self):
        ref = success("active", "PULSE")
        other = success("blind")
        other["events"][0]["_pre"] = "different prefix"
        result = a.witnesses(parent(), [ref, other])
        self.assertEqual(result, dict(matching=1, available=0, wins=0, out_of_mask_wins=1))

    def test_count_once_per_policy_and_once_per_source(self):
        multi, active = parent("multi"), parent("active")
        rows = [multi, active, success("rule"), success("blind")]
        reruns = {(0, 0, name): success(name) for name in ("multi", "active")}
        result = a.summary(rows, reruns)
        for key in (
            "optional_asks",
            "direct_success",
            "primary_proven",
            "proven_lower_bound",
            "overlap",
        ):
            self.assertEqual(result["unique_tasks"][key], 1)
        self.assertEqual(result["by_policy"]["multi"]["newly_proven"], 0)

    def test_primary_and_continuation_overlap(self):
        counts = a.bounds({1, 2, 3, 4}, {1, 2}, {2, 3})
        self.assertEqual(counts["newly_proven"], 1)
        self.assertEqual(counts["not_proven"], 1)
        self.assertEqual(counts["lower_bound_fraction"], 0.75)
        with self.assertRaises(ValueError):
            a.bounds({1}, {2}, set())

    def test_charge_only_the_added_steps_and_new_empty_grasps(self):
        r = parent()
        r["events"].insert(0, dict(event("TURN"), status="continue"))
        altered = success("multi")
        altered["events"] = [r["events"][0], dict(event("GRASP"), status="continue"), event("ASK")]
        altered.update(success=False, delivered=False, action="REQUEST")
        result = a.outcomes([(r, altered)])
        self.assertEqual(result["empty_grasps"], 1)
        self.assertEqual(result["request"], 1)
        self.assertEqual(result["additional_time"]["mean_s"], (115 - 6) / 20)
        self.assertIsNone(result["additional_time_success"]["mean_s"])


if __name__ == "__main__":
    unittest.main()
