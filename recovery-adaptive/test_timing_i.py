import unittest
from timing_i import assess, aggregate
from driver_i import drift


class Timing(unittest.TestCase):
    def test_after_closure_switch_does_not_relabel_the_past(self):
        r = dict(
            decision=86,
            zero=[8.0] * 4,
            at=9,
            duration=1,
            target_bias=-8.0,
            tail=0.0,
            tail_at=20,
            condition="reverse",
        )
        p = dict(
            chosen="PULSE", end=95, pulse=dict(bias=drift(r, 4), estimate=8.0, bin=0)
        )
        q = dict(
            chosen="RECHECK",
            start=95,
            end=107,
            recheck=dict(estimate=-8.0, applied=True, bin=2),
        )
        z = assess(r, p, q)
        self.assertTrue(z["crossed"])
        self.assertEqual((z["previous"], z["revised"], z["latest"]), (0, 16, 0))
        self.assertEqual(aggregate([z])["harmed"], 1)
        with self.assertRaises(ValueError):
            assess(r, p, dict(q, start=94))

    def test_not_rechecked_is_not_unbiased(self):
        self.assertIsNone(aggregate([])["mean_revised"])
