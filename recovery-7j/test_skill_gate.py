"""Contract tests with synthetic commands, clock ticks and location receipts."""
import unittest

from skill_gate import Gate, parse_instruction


WHITE = "把白点红块送到移动料盘"


class SkillGateTests(unittest.TestCase):
    def test_marker_and_command_boundaries(self):
        self.assertEqual(parse_instruction(WHITE), "G")
        self.assertEqual(parse_instruction("请将带黑点的红块（R）放入移动料盘。"), "R")
        self.assertEqual(parse_instruction("G -> 移动料盘"), "G")
        for text in ("红块→移动料盘", "白点红块R→移动料盘", "黑点红块→固定料盘",
                     "不要"+WHITE, WHITE+"再抓另一个", WHITE+"\n", None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_instruction(text)

    def test_call_is_bound_and_has_no_pose_arguments(self):
        gate = Gate("demo", WHITE, "corner")
        ticket = gate.begin()
        call = ticket.call("PUSH")
        for changes in (dict(order_id="foreign"), dict(target="R"), dict(generation=True),
                        dict(position_version=True), dict(name="GRASP"), dict(name="OPEN"),
                        dict(arguments={"xy": [0, 0]}), dict(extra=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.issue(dict(call, **changes), 1)
        self.assertEqual(gate.issue(call, 1), "PUSH")

    def test_push_invalidates_until_scan_and_blocks_stale_version(self):
        gate = Gate("demo", WHITE, "corner")
        push = gate.begin()
        gate.issue(push.call("PUSH"), 1)
        with self.assertRaises(ValueError):
            gate.finish(push, 4, seen={"G": "free"})
        gate.finish(push, 4)
        self.assertIsNone(gate.zone)
        scan = gate.begin()
        self.assertEqual(scan.legal, ("SCAN", "ASK"))
        with self.assertRaises(ValueError):
            gate.issue(scan.call("GRASP"), 5)
        gate.issue(scan.call("SCAN"), 5)
        gate.finish(scan, 7, seen={"R": "corner", "G": "free"})
        pick = gate.begin()
        self.assertEqual(pick.position_version, 3)
        with self.assertRaisesRegex(ValueError, "位置版本"):
            gate.issue(dict(pick.call("GRASP"), position_version=1), 8)
        self.assertEqual(gate.issue(pick.call("GRASP"), 8), "GRASP")

    def test_cannot_replay_a_late_proposal(self):
        gate = Gate("demo", WHITE)
        ticket = gate.begin(window=2)
        with self.assertRaisesRegex(ValueError, "过期"):
            gate.issue(ticket.call("SCAN"), 3)
        with self.assertRaises(ValueError):
            gate.issue(ticket.call("SCAN"), 2)

    def test_missing_target_and_duplicate_receipts(self):
        gate = Gate("demo", WHITE)
        scan = gate.begin(window=2)
        gate.issue(scan.call("SCAN"), 2)
        with self.assertRaises(ValueError):
            gate.issue(scan.call("SCAN"), 2)
        with self.assertRaises(ValueError):
            gate.finish(scan, 1, seen={})
        with self.assertRaises(ValueError):
            gate.begin()
        gate.finish(scan, 4, seen={"R": "free"})
        ask = gate.begin()
        self.assertEqual(ask.legal, ("ASK",))
        gate.issue(ask.call("ASK"), 5)
        with self.assertRaises(ValueError):
            gate.finish(scan, 5)
        gate.finish(ask, 5)
        with self.assertRaises(ValueError):
            gate.begin()


if __name__ == "__main__":
    unittest.main()
