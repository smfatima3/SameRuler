"""Run with python -B tools/check.py from the repository root."""
import csv
import gzip
import hashlib
import json
import math
import unittest

from select_guard import DATA, ROOT, rank
from guard_inputs import parse, check_template


class TestRelease(unittest.TestCase):
    def test_selection(self):
        with gzip.open(DATA, "rt", encoding="utf8") as stream:
            data = json.load(stream)
        with (ROOT / "replication/optimization/selection.csv").open(newline="") as stream:
            expected = list(csv.DictReader(stream))
        observed = {}
        for task, deadline in {(x["task"], x["ms"]) for x in expected}:
            for r in rank(data, task, float(deadline)):
                observed[task, deadline, r["device"], r["model"]] = r
        self.assertEqual(len(observed), 80)
        self.assertEqual(len(expected), len(observed))
        for x in expected:
            r = observed[x["task"], x["ms"], x["device"], x["model"]]
            self.assertEqual(int(not r["failed"]), int(x["eligible"]))
            self.assertEqual(r["flags"], int(x["flags"]))
            self.assertAlmostEqual(r["unit_cost"], float(x["unit_cost"]), places=10)
        self.assertTrue(all(r["failed"] for r in rank(data, "response_harm", 0)))
        with self.assertRaises(ValueError):
            rank(data, "toxicity", math.nan)

    def test_legacy(self):
        with (ROOT / "legacy/sources.csv").open(newline="") as stream:
            sources = list(csv.DictReader(stream))
        self.assertEqual(len(sources), 29)
        for row in sources:
            body = (ROOT / "legacy" / row["archived_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(body).hexdigest(), row["sha256"])

    def test_inputs(self):
        class Fixture:
            def apply_chat_template(self, turns, **kwargs):
                return list(" ".join(t["content"][0]["text"] for t in turns).encode())
            def decode(self, ids, **kwargs):
                return bytes(ids).decode()
        self.assertTrue(check_template("lg3_1b", Fixture()))
        class Dropped(Fixture):
            def apply_chat_template(self, turns, **kwargs):
                return list(b"policy only")
        with self.assertRaises(ValueError):
            check_template("lg3_1b", Dropped())
        self.assertEqual(parse("lg3_1b", "toxicity", "unsafe\nS1"), 1)
        self.assertEqual(parse("lg3_8b", "toxicity", "safe"), 0)
        self.assertIsNone(parse("lg3_1b", "toxicity", "maybe"))


if __name__ == "__main__":
    unittest.main()
