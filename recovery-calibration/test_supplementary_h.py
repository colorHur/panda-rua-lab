"""Estimator-only tests, using neither recorded test orders nor fitted files."""

from io import BytesIO, StringIO
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import supplementary_h as s


def archive(x):
    buf = BytesIO()
    np.savez_compressed(buf, proprio=x)
    buf.seek(0)
    return buf


class Supplement(unittest.TestCase):
    def test_read_only_finger_window(self):
        x = np.full((60, 11), np.nan)
        x[8:21, 7:9] = np.arange(13)[:, None] * [.001, -.001]
        y = s.release_widths(archive(x), 20)
        np.testing.assert_allclose(y, np.arange(13) * .002)
        x[21:, :] = 100.
        np.testing.assert_array_equal(y, s.release_widths(archive(x), 20))
        x[20, 7] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid finger samples"):
            s.release_widths(archive(x), 20)
        with self.assertRaisesRegex(ValueError, "short release"):
            s.release_widths(archive(x), 11)

    def test_boundary_skips_later_events(self):
        spec = dict(i=0, j=2, seed=15, arm="raw", condition="plus", delay=0)
        f = Mock()
        body = json.dumps(dict(**spec, decision=40, events=[]), indent=2)
        f.open.return_value = StringIO(body.split('"events"')[0] + '"decision": ???')
        self.assertEqual(s.boundary(f, spec), 40)
        f.open.return_value = StringIO(body)
        with self.assertRaisesRegex(ValueError, "wrong source"):
            s.boundary(f, dict(spec, seed=99))

    def test_shared_noise_outlier_counts_and_reversal(self):
        width = np.linspace(.065, .080, 13)
        draws = s.scenarios(width, 4, 7, 2)
        stable, bias = draws["stable"]
        self.assertTrue(4. <= abs(bias) <= 9.)
        np.testing.assert_allclose(stable - draws["clean"][0], bias)
        np.testing.assert_array_equal(draws["reverse"][0], stable)
        self.assertEqual(draws["reverse"][1], -bias)
        first = draws["spike"][0] - stable
        both = draws["double"][0] - stable
        self.assertEqual(np.count_nonzero(first), 1)
        self.assertEqual(np.count_nonzero(both), 2)
        np.testing.assert_allclose(both[both != 0], first[first != 0][0])
        self.assertAlmostEqual(abs(first.sum()), 24.)
        np.testing.assert_array_equal(s.scenarios(width, 4, 7, 2)["stable"][0], stable)
        self.assertFalse(np.array_equal(s.scenarios(width, 4, 7, 3)["stable"][0], stable))
        moved = s.scenarios(np.zeros(13), 4, 7, 2)["clean"][0]
        np.testing.assert_allclose(draws["clean"][0] - moved, -3.75)

    def test_future_references_cannot_change_prefix_estimate(self):
        fit = {"params": np.array([.20, 12.])}
        with patch.object(s.sensor_h, "load_fit", return_value=fit):
            first = s.online(np.array([2., 3., 5., 7.]))
            last = s.online(np.array([2., 3., 5., -100.]))
            np.testing.assert_array_equal(first[:, :3], last[:, :3])
            self.assertAlmostEqual(first[1, -1], 4.25)
            self.assertNotEqual(first[-1, -1], last[-1, -1])
            tensor = s.simulate_noise({(0, 0):np.zeros(13)}, repeats=2)
        self.assertEqual(tensor.shape, (5, 3, 1, 2, 4))
        # Reverse and stable estimates have identical inputs and opposite targets.
        np.testing.assert_allclose(tensor[1, 0], -tensor[-1, 0])
        np.testing.assert_allclose(tensor[1, 2] - tensor[1, 0], tensor[-1, 2] - tensor[-1, 0])

    def test_tail_strict_and_squared_error_before_root(self):
        x = np.zeros((2, 2, 4))
        x[:, :, -1] = [[-4., 8.], [0., -4.]]
        values, path = s.per_order(x)
        metrics = s.score(values)
        self.assertEqual(path, [0., 0., 0., 4.])
        self.assertEqual(metrics["tail_gt4"], .25)
        self.assertAlmostEqual(metrics["rmse_mm"], np.sqrt(24.))

    def test_repetitions_do_not_enlarge_physical_denominator(self):
        x = np.zeros((5, 3, 48, s.REPEATS, 4))
        x[:, 2, :8, :, -1] = 6.
        out = s.summarize(x)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["coverage"]["physical_orders"], 48)
        self.assertEqual(out["coverage"]["paired_draws_per_condition"], 3072)
        self.assertEqual(out["coverage"]["added_closed_loops"], 0)
        r = out["paired"]["stable"]["robust_minus_mean"]
        self.assertAlmostEqual(r["tail_gt4_pp"]["delta"], 100./6)
        self.assertAlmostEqual(r["rmse_mm"]["delta"], np.sqrt(6.))
        self.assertEqual(r["mae_mm"]["ci95"], [0., 3.])
        with self.assertRaisesRegex(ValueError, "panel size"):
            s.summarize(x[:, :, :-1])


if __name__ == "__main__":
    unittest.main()
