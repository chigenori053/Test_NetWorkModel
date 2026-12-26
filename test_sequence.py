import unittest

from overhead_summary import read
from sequence_bench import SEED, plan
from sequence_summary import check_schedule, compare
from signal_bench import PATTERNS


class SequenceTests(unittest.TestCase):
    def test_original_schedule(self):
        check_schedule(read("signal_matrix"), plan())

    def test_schedule(self):
        blocks = plan(SEED)
        self.assertEqual(blocks, plan(SEED))
        self.assertCountEqual([cpus for cpus, _ in blocks], PATTERNS)
        self.assertTrue(all(len(trials) == 16 for _, trials in blocks))
        rows = read("signal_matrix")
        with self.assertRaises(ValueError):
            check_schedule(rows, reversed(plan()))
        with self.assertRaises(ValueError):
            check_schedule(rows[:-1], plan())

    def test_paired_difference(self):
        def group(ms, selected):
            return dict(time={"ms": 100}, **{m: {"ms": ms, "selected": selected}
                                            for m in ("full", "quota", "gap")})
        key = ("idle", (2048, 1), 1)
        light = ("idle", (128, 1), 1)
        forward = {key: group(90, "fixed"), light: {}}
        reverse = {key: group(110, "three"), light: {}}
        for row in compare(forward, reverse):
            self.assertEqual(row["pairs"], 1)
            self.assertEqual(row["selection_changes"], 1)
            self.assertEqual(row["forward_pct"], 10)
            self.assertEqual(row["reverse_pct"], -10)
            for field in ("delta_pp", "low_pp", "high_pp"):
                self.assertEqual(row[field], -20)
        with self.assertRaises(ValueError):
            compare(forward, {})
