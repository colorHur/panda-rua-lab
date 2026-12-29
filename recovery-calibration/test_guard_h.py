import unittest
from fixtures_h import set_up_models
from guard_h import prepare
from policy_h import baseline


class GuardTests(unittest.TestCase):
    setUp = set_up_models

    def test_normal_release_is_not_a_zero_reference(self):
        model, cal = prepare(False, [float("nan")] * 4)
        self.assertIs(model, baseline())
        self.assertIsNone(cal)

    def test_alarm_requires_measurements(self):
        with self.assertRaises(ValueError):
            prepare(True, [0] * 3)
        with self.assertRaises(ValueError):
            prepare(1, [0] * 4)
        self.assertIsNotNone(prepare(True, [0] * 4)[1])
