"""The public evidence must have complete, distinct, correctly paired trials."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from report import summarize


class Receipts(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "evidence/paired.json"
        self.rows = json.loads(path.read_text())

    def test_paired(self):
        with redirect_stdout(io.StringIO()):
            counts = summarize(self.rows)
        self.assertEqual(sum(counts), 16)

    def test_missing_or_duplicated_failure(self):
        failed = next(r for r in self.rows if not r["accepted"])
        self.rows.remove(failed)
        with self.assertRaises(ValueError):
            summarize(self.rows)
        with self.assertRaises(ValueError):
            summarize(self.rows + [self.rows[0]])

    def test_mismatched_scene(self):
        self.rows[0]["scene"] = "unpaired"
        with self.assertRaises(ValueError):
            summarize(self.rows)
