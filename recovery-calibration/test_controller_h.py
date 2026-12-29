"""Non-oracle filtering, information value, isolation and the continuation contract."""

from types import SimpleNamespace
import unittest
from fixtures_h import set_up_models
import numpy as np
from shared_h import G
from sensor_h import calibrate, filter_bias
from policy_h import controller, baseline
from test_policy_g import obs
from belief_g import update
from design_h import assignments
from forks_g import Intervene
from ablate_h import jobs


class Calibrator(unittest.TestCase):
    setUp = set_up_models

    def test_outlier_and_reset(self):
        first = calibrate("robust", [-8.0, -8.0, +16.0, -8.0])
        second = calibrate("robust", [8.0, 8.0, -16.0, 8.0])
        self.assertAlmostEqual(first["estimate"], -second["estimate"])
        self.assertLess(abs(first["estimate"] + 8), 1)
        self.assertEqual(first, calibrate("robust", [-8.0, -8.0, 16.0, -8.0]))
        for x in ([], [0] * 3, [0] * 5, [0, 0, 0, float("nan")]):
            with self.assertRaises(ValueError):
                calibrate("robust", x)

    def test_prefix_and_no_label(self):
        x = [1.0, 2.0, 3.0, 4.0]
        for k in range(1, 5):
            a, b = [filter_bias(v, 0.2, 12)[1] for v in [x, x[:k] + [-100.0] * (4 - k)]]
            self.assertEqual(a[:k], b[:k])
        m = controller("robust", calibrate("robust", x))
        for key in (
            "refs",
            "offsets",
            "zero",
            "condition",
            "latch",
            "success",
            "seed",
            "i",
            "j",
            "delta",
        ):
            with self.assertRaises(ValueError):
                m.score(dict(obs(), **{key: 1}), [], "active")
        self.assertEqual(
            m.score(obs(), [], "active"), m.score(obs(hand=[-100] * 9), [], "active")
        )

    def test_two_receipts_marginalize_shared_bias(self):
        m = controller("robust", calibrate("robust", [1.0, 9.0, -6.0, 2.0]))
        joint = np.asarray(m.first)[:, :, None] * np.asarray(m.second).transpose(
            1, 0, 2
        )
        np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1)
        np.testing.assert_allclose(joint.sum(axis=1), m.emission((None,)))
        self.assertFalse(
            np.allclose(
                joint,
                np.asarray(m.first)[:, :, None]
                * np.asarray(m.unread_second)[:, None, :],
            )
        )
        for y in range(3):
            for z in range(3):
                b = np.array(m.prior) * joint[:, y, z]
                post = m.infer(
                    SimpleNamespace(alarm=True, tested=False, tries=0), [y, z]
                )
                np.testing.assert_allclose(post, b / b.sum())
                self.assertAlmostEqual(post[1] / post[2], 1.5)

    def test_total_probability_and_recognition(self):
        m = controller("robust", calibrate("robust", [1.0, 9.0, -6.0, 2.0]))
        for history in [(), (0,), (1,), (2,)]:
            prob = (
                np.array(m.prior)
                if not history
                else np.asarray(update(m.prior, m.first, history[0]))
            )
            table = np.asarray(m.emission(history))
            avg = sum(
                p * np.array(update(prob, table, y)) for y, p in enumerate(prob @ table)
            )
            np.testing.assert_allclose(avg, prob)
        _, d = m.score(obs(), [], "active")
        self.assertGreaterEqual(d["voi"]["information_gain"], -1e-10)

    def test_mask_and_program(self):
        m = controller("robust", calibrate("robust", [2.0, 3.0, 4.0, 5.0]))
        for bad in [
            obs(attempts=1),
            obs(tested=True),
            obs(missing=True),
            obs(alarm=False),
        ]:
            self.assertNotIn("PULSE", m.score(bad, [], "active")[0])
        self.assertEqual(
            list(m.score(obs(history=["SCAN"] * 7), [], "active")[0]), ["ASK"]
        )
        x = Intervene(m, 2)
        self.assertEqual(x.score(obs(), [], "active"), m.score(obs(), [], "active"))
        for rem, action in [(219, "GRASP"), (220, "RESET")]:
            o = obs(history=["PULSE", "SCAN"], remaining=rem)
            scores, d = x.score(o, [1], "active")
            self.assertEqual(max(scores, key=scores.get), action)
            self.assertEqual(d, dict(intervention="continue"))

    def test_baseline_identity_and_panel_coverage(self):
        self.assertIs(controller("raw", {}), baseline())
        self.assertIs(controller("mean", {}), baseline())
        tasks = jobs()
        self.assertEqual(len(tasks), 48)
        schedule = assignments("eval")
        for p, c in tasks.items():
            self.assertEqual(c, dict(schedule[p], ablation="point_only"))
        self.assertEqual(len({c["seed"] for c in tasks.values()}), 48)


if __name__ == "__main__":
    unittest.main()
