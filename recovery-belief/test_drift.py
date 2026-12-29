import unittest
from probe_g import measurement
from drift_g import shifted, split, required
from audit_drift import rebin, first_receipt


class Drift(unittest.TestCase):
    def test_offset_only_sensor(self):
        for seed in range(20):
            for n in (0, 1):
                for bias in (-8, 0, 8):
                    self.assertEqual(
                        shifted(0.08, 0.074, seed, n, bias),
                        rebin(measurement(0.08, 0.074, seed, n), bias),
                    )
        self.assertEqual(rebin(dict(delta=-5), 8)["bin"], 1)
        self.assertEqual(rebin(dict(delta=17), -8)["bin"], 2)

    def test_fork_selection(self):
        for ok in (True, False):
            for action in ("ASK", "TURN"):
                for free in (True, False):
                    row = dict(
                        events=[
                            dict(
                                chosen=action,
                                options=["TURN", "ASK"] if free else ["ASK"],
                            )
                        ]
                    )
                    self.assertEqual(
                        required(dict(success=ok), row), ok and free and action == "ASK"
                    )

    def test_coverage(self):
        items = {i: [None] * (i + 1) for i in range(8)}
        self.assertEqual(
            sorted(i for w in range(4) for i, v in split(items, w)), list(items)
        )

    def test_same_motion_before_readout(self):
        e = dict(
            _pre=["before", "belief"],
            _commit="commit",
            chosen="PULSE",
            values={},
            signals=[],
            ticks=1,
            start=0,
            end=9,
            fallback=False,
            pulse=dict(delta=2.0, bin=0),
        )
        x = dict(events=[e, dict(_pre=["after", "a"], obs={"alarm": True})])
        y = dict(
            events=[
                dict(e, pulse=dict(delta=10.0, bin=2)),
                dict(_pre=["after", "b"], obs={"alarm": True}),
            ]
        )
        first_receipt(x, y, 8)
        y["events"][1]["_pre"][0] = "changed"
        with self.assertRaises(ValueError):
            first_receipt(x, y, 8)
