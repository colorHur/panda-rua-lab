import unittest

import numpy as np
import torch

from cell import measure
from policy import BC, Direct, History, PolicyNet, noise
from protocol import CASES, TEACHER
from teacher import Guide
from vision import CX, CY, CZ, FOCAL, SIZE, pixels, reconstruct


class Stereo(unittest.TestCase):
    def test_yaw_and_offset(self):
        for yaw in [0.59, -0.15, 0.0]:
            point = np.array([0.235, 0.102, 0.913])
            # Feature yaw points from the grasp tab toward the hole, opposite local +X.
            body = yaw - np.pi
            R = np.array(
                [
                    [np.cos(body), -np.sin(body), 0],
                    [np.sin(body), np.cos(body), 0],
                    [0, 0, 1],
                ]
            )
            xyz = [point + R @ [-0.034, y, 0.0105] for y in [0.033, -0.033]] + [
                [0.231, 0.097, 0.9505]
            ]
            uv = np.array(
                [
                    [
                        [
                            SIZE / 2 + FOCAL * (x - CX) / (CZ - z),
                            SIZE / 2 - FOCAL * (y - c) / (CZ - z),
                        ]
                        for x, y, z in xyz
                    ]
                    for c in CY
                ]
            )
            pose, pin = reconstruct(uv)
            np.testing.assert_allclose(pose, np.r_[point, yaw], atol=1e-10)
            np.testing.assert_allclose(pin, [0.231, 0.097, 0.95], atol=1e-10)
            uv[0, 0] = np.nan
            self.assertIsNone(reconstruct(uv)[0])

    def test_clutter(self):
        im = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        im[0, 0, 0] = 255
        im[95:105, 15:25, 0] = 255
        np.testing.assert_array_equal(pixels(im)[0], [20, 100])
        im[195:205, 315:325, 0] = 255
        self.assertTrue(np.isnan(pixels(im)[0]).all())


class Teacher(unittest.TestCase):
    def test_release_requires_depth_and_alignment(self):
        s = Guide()
        s.phase = "insert"
        s.pin = np.array([0.23, 0.10, 0.95])
        prop = np.array([0.16, 0.10, 0.91, 1.0, 0, 0, 0, 0.015, -0.015])
        for x, z in [
            (0.23, 0.97),
            (0.237, 0.92),
            (0.23, 0.92),
            (0.23, 0.92),
            (0.2358, 0.92),
        ]:
            self.assertGreater(s.act(prop, np.array([x, 0.1, z, 0.0]), None)[6], 0)
        self.assertEqual(s.phase, "insert")
        for _ in range(3):
            s.act(prop, np.array([0.23, 0.1, 0.914, 0.0]), None)
        self.assertEqual(s.phase, "release")
        self.assertLess(s.act(prop, None, None)[6], 0)

    def test_vision_lost(self):
        s = Guide()
        s.phase = "align"
        for i in range(7):
            s.act(np.zeros(9), None, None)
        self.assertEqual(s.reason, "vision lost")


class Policy(unittest.TestCase):
    def test_match(self):
        net = PolicyNet().eval()
        c = torch.zeros(1, 48)
        a = net.sample(c, noise(401, 0))
        self.assertTrue(torch.equal(a, net.sample(c, noise(401, 0))))
        self.assertFalse(torch.equal(noise(401, 0), noise(401, 1)))
        self.assertTrue(
            a.isfinite().all() and a.abs().max() <= 1 and a.shape == (1, 8, 7)
        )

    def test_regression_does_not_use_noise(self):
        model = BC().eval()
        c = torch.zeros(1, 48)
        self.assertTrue(
            torch.equal(model.sample(c, noise(1, 0)), model.sample(c, noise(2, 0)))
        )

    def test_queue_and_history(self):
        net = BC().eval()
        ctrl = Direct(net, 1501)
        prop = np.array([0.16, 0.10, 0.91, 1.0, 0, 0, 0, 0.015, -0.015])
        part = np.array([0.23, 0.10, 0.93, 0])
        pin = np.array([0.23, 0.10, 0.95])
        for i in range(9):
            ctrl.act(prop, part if not i else None, pin if not i else None)
            self.assertEqual(ctrl.calls, i // 4 + 1)
        with self.assertRaises(ValueError):
            History().add(prop, None, pin)

    def test_cases(self):
        self.assertEqual(len(CASES), 16)
        self.assertEqual(len({(c["dx"], c["dy"], c["angle"]) for c in CASES}), 16)
        self.assertTrue(all(c["dx"] and c["angle"] for c in CASES))
        self.assertTrue(all("dx" not in c and "angle" not in c for c in TEACHER))

    def test_native_success_is_insufficient(self):
        diag = np.array([0.23, 0.1, 0.83, 0.0, 0.23, 0.1])
        prop = np.array([0.23, 0.1, 0.97, 1.0, 0, 0, 0, 0.03, -0.03])
        self.assertTrue(measure(diag, prop, True)[-1])
        self.assertFalse(measure(diag, prop, False)[-1])
        for index, value in [(0, 0.237), (2, 0.834), (3, 1)]:
            bad = diag.copy()
            bad[index] = value
            self.assertFalse(measure(bad, prop, True)[-1])
