import unittest
from xml.etree import ElementTree

from chart import render
from report import ROOT, load, validate, change


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.data = load()
        self.panels = self.data["panels"]

    def test_paired_wins_are_not_just_net_gains(self):
        pair = self.panels["reward"]["transitions"][0]
        self.assertEqual(change(pair["counts"]), (5, 1))
        self.assertEqual(self.panels["speed"]["transitions"][0]["counts"][2][1], 12)

    def test_reject_swapped_outcomes(self):
        matrix = self.panels["finish"]["transitions"][0]["counts"]
        matrix[0][2] -= 1
        matrix[0][1] += 1  # same row total, different column totals
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_reject_negative_counts(self):
        self.panels["guard"]["arms"]["fixed"]["protected"] = -1
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_reject_missing_pair(self):
        self.panels["recovery"]["transitions"].pop()
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_exclude_stockouts_from_fault_denominator(self):
        panel = self.panels["guard"]
        panel["orders"] = panel["runs_including_controls"] // len(panel["arms"])
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_missing_branch(self):
        self.data["branches"]["holdout"]["runs"] -= 1
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_validate_recovery_subgroup(self):
        self.panels["recovery"]["arms"]["B"]["resettable"] = 36
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_figure_tracks_evidence(self):
        svg = render(self.data)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (ROOT/"results.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
