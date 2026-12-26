import unittest
from collections import Counter
from itertools import permutations

from chunk_feedback import ChunkFeedback
from signal_bench import SIGNALS, orders


class SignalTests(unittest.TestCase):
    def test_order_balance(self):
        for position in zip(*orders()):
            self.assertCountEqual(position, SIGNALS.keys())
        pairs = Counter(pair for seq in orders() for pair in zip(seq, seq[1:]))
        self.assertEqual(pairs, Counter(permutations(SIGNALS, 2)))

    def test_independent_signals(self):
        key = (2048, 4)
        for name, (gap, quota) in SIGNALS.items():
            for delay, limited, enabled in [(12, False, gap), (0, True, quota)]:
                with self.subTest(mode=name, delay=delay):
                    c = ChunkFeedback(use_gap=gap, use_quota=quota)
                    c.observe(key, "fixed", 99, 0, False)
                    c.observe(key, "three", 110, 0, False)
                    c.observe(key, "five", 100, delay, limited)
                    expected = ("fixed", "switch") if enabled else ("five", "keep")
                    self.assertEqual(c.choose(key, "fixed"), expected)
                    if not quota:
                        self.assertTrue(all(row[3] is None for row in c.history[key]))

    def test_missing_quota(self):
        c = ChunkFeedback(use_gap=False)
        c.observe((8192, 1), "fixed", 10, 3, None)
        self.assertEqual(c.history[8192, 1][-1], ("fixed", 10, 0, None))
