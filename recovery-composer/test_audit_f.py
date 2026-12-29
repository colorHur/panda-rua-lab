"""Synthetic negative controls for the 7F auditor. No raw data, model or simulator required."""

import copy
import importlib.util
import unittest

import numpy as np

import audit_f as a
import design_f


def shipment():
    r = dict(target="R", action="SHIP", decision=2, budget=12)
    s, p = np.zeros((15, 73)), np.zeros((15, 9))
    p[:, [2, 7, 8]] = [1.012, 0.04, -0.04]
    s[:, [12, 19, 26, 33]] = 0.8205
    s[:, 38] = np.arange(len(s)) * 0.002
    s[-5:, 10] = 0.123
    s[-5:, 11] = s[-5:, 38]
    s[-5:, 12] = 0.8385
    return r, dict(states=s, proprio=p, hits=np.zeros((14, 3), int), guard=np.zeros((14, 25), int))


def memory(**overrides):
    result = dict(
        xy=[0.0, 0.0],
        fences=[],
        remaining=300,
        attempts=0,
        history=[],
        tested=False,
        alarm=False,
        pushed=False,
        missing=False,
        verified=True,
    )
    result.update(overrides)
    return result


class Labels(unittest.TestCase):
    def test_deadline_equality_and_tray_frame(self):
        r, x = shipment()
        self.assertTrue(a.truth(r, x)["success"])
        r["budget"] -= 1
        labels = a.truth(r, x)
        self.assertTrue(labels["delivered"] and labels["late"] and not labels["success"])
        x["states"][-1, 11] += 0.0031
        self.assertFalse(a.truth(r, x)["delivered"])

    def test_predecision_and_last_substep(self):
        r, x = shipment()
        x["hits"][1, 0] = x["guard"][1, -1] = 1
        self.assertTrue(a.truth(r, x)["success"])
        x["guard"][2, -1] = 1
        labels = a.truth(r, x)
        self.assertTrue(labels["guard"] and not labels["contact"] and not labels["success"])
        x["hits"][-1, 1] = 1
        self.assertTrue(a.truth(r, x)["contact"])

    def test_historical_wrong_delivery_requires_five_open_frames(self):
        r, x = shipment()
        x["states"][3:8, 17:20] = [0.123, 0.01, 0.8385]
        self.assertTrue(a.truth(r, x)["wrong"])
        x["proprio"][5, 7:9] = [0.0, 0.0]
        self.assertFalse(a.truth(r, x)["wrong"])

    def test_drop_and_wrong_pick_are_distinct(self):
        r, x = shipment()
        x["states"][4, 19] = 0.876
        self.assertTrue(a.truth(r, x)["drop"])
        self.assertFalse(a.truth(r, x)["wrong_pick"])
        x["states"][4, 19] = 0.891
        self.assertTrue(a.truth(r, x)["wrong_pick"])

    def test_request_counts_only_when_absent(self):
        r, x = shipment()
        r["action"] = "REQUEST"
        self.assertFalse(a.truth(r, x)["success"])
        x["states"][:, 11] = -0.298
        self.assertTrue(a.truth(r, x)["success"])


class Causality(unittest.TestCase):
    def test_no_later_images_actions_or_string_widths(self):
        keys = "states proprio enc actions requested hits guard pads yaw external initial_rgb overview scans"
        x = {k: np.zeros((5, 2)) for k in keys.split()}
        x.update(touches=np.array([""] * 5), phases=np.array(["a"] * 5))
        before = a.prefix(x, 2, 1)
        x["actions"][2] = x["scans"][1] = x["states"][3] = 1
        x["phases"] = np.array(["a", "a", "changed", "time", "post"])
        self.assertEqual(a.prefix(x, 2, 1), before)
        for k, t in (("states", 2), ("actions", 1), ("guard", 1), ("scans", 0)):
            x[k][t] = 2
            self.assertNotEqual(a.prefix(x, 2, 1), before)
            x[k][t] = 0

    def test_reused_layout_and_seed(self):
        train, test = design_f.bank(), design_f.evaluation()
        a.groups(train, test)
        self.assertEqual(len(a.assignments(train, "bank")), 240)
        self.assertEqual(len(a.assignments(test, "eval")), 144)
        self.assertEqual(len(a.assignments(test, "stress")), 24)
        for key in ("layout", "seed", "rack"):
            bad = copy.deepcopy(test)
            bad[0][key] = train[0][key]
            with self.assertRaises(ValueError):
                a.groups(train, bad)

    def test_fields_and_primitive_types(self):
        for bad in (dict(ok=1), dict(ok=True, latch="hard")):
            with self.assertRaises(ValueError):
                a.same(bad, dict(ok=True), "observation")

    def test_matched_waits_require_identical_history(self):
        r = dict(
            i=0,
            j=0,
            seed=12,
            events=[dict(ticks=1)],
            _audit=dict(origin="X", forks=[((), 10, "a", {}), (("SCAN",), 23, "b", {})]),
        )
        other = copy.deepcopy(r)
        self.assertEqual(a.pair([r, other])["matched_later_prefixes"], 1)
        other["_audit"]["forks"][1] = (("SCAN",), 24, "c", {})
        with self.assertRaises(ValueError):
            a.pair([r, other])
        other["events"][0]["ticks"] = 2
        self.assertEqual(a.pair([r, other])["divergent_later_prefixes"], 1)
        with self.assertRaises(ValueError):
            a.pair([r, other], strict=True)

    def test_push_requires_rescan_and_missing_terminates(self):
        fences = [[-0.028, 0.018, 0.034, 0.041], [-0.068, -0.059, -0.027, 0.027]]
        self.assertEqual(a.options(memory(fences=fences)), ["PUSH", "ASK"])
        self.assertEqual(a.options(memory(verified=False, pushed=True)), ["SCAN", "ASK"])
        self.assertEqual(a.options(memory(missing=True)), ["ASK"])
        self.assertEqual(a.options(memory(tested=True, alarm=True)), ["ASK"])

    def test_expired_action_is_not_released(self):
        class Predictor:
            def score(self, obs, policy):
                return {"GRASP": 0.0, "TURN": 1.0, "ASK": -1.0}, {}

        obs = memory()
        predictor = Predictor()
        row = dict(branch=None, policy="multi")
        event = dict(
            obs=obs,
            options=a.options(obs),
            fallback=True,
            values=predictor.score(obs, "multi")[0],
            detail={},
            reply="TURN",
            chosen="GRASP",
        )
        self.assertEqual(a.query(row, obs, event, predictor), "GRASP")
        event["chosen"] = "TURN"
        with self.assertRaises(ValueError):
            a.query(row, obs, event, predictor)


class Actuation(unittest.TestCase):
    def test_reset_needs_open_feedback_and_does_not_clear_hard_fault(self):
        phases = ["reset_open"] * 10 + ["reset_close"] * 14 + ["reset_release"] * 12
        for latch, width, blocked in (
            ("hard", 0.08, True),
            ("reset", 0.070, True),
            ("reset", 0.071, False),
        ):
            p = np.zeros((37, 9))
            p[10, 7] = width
            motion = a.Motion(dict(phases=np.array(phases), actions=np.zeros((36, 7)), proprio=p))
            motion.latched = True
            motion.reset(dict(latch=latch))
            self.assertEqual(int(motion.block.sum()), 14 * blocked)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires SciPy for robot kinematics")
    def test_clipper_and_unexplained_grip_change(self):
        p = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.04, -0.04]] * 2)
        requested = np.array([[0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        sent = requested.copy()
        sent[0, 6] = -1.0
        x = dict(
            actions=sent, requested=requested, yaw=np.zeros(1), proprio=p, phases=np.array(["probe"])
        )
        m = a.Motion(x)
        m.latched = True
        m.issue("probe", np.array([0.2, 0.0, 0.0]), grip=1.0)
        self.assertEqual(m.verify()["inhibited_steps"], 1)
        x["actions"][0, 0] = 0.86
        with self.assertRaises(ValueError):
            m.verify()


if __name__ == "__main__":
    unittest.main()
