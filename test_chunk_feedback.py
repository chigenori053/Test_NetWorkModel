import os
import unittest
from collections import Counter
from itertools import permutations
from unittest.mock import patch

from adaptive import Policy, np
from chunk_bench import five_orders
from chunk_feedback import ChunkFeedback, throttle_count
from workshare import WorkSharingInference


class ControllerTests(unittest.TestCase):
    def decision(self, duration=100, gap=0, limited=False):
        c = ChunkFeedback()
        key = (2048, 4)
        for mode, ms in (("fixed", 99), ("three", 110), ("five", duration)):
            c.observe(key, mode, ms, gap if mode == "five" else 0,
                      limited if mode == "five" else False)
        return c.choose(key, "fixed")

    def test_signals_and_hysteresis(self):
        self.assertEqual(self.decision(), ("five", "keep"))
        self.assertEqual(self.decision(duration=105), ("fixed", "switch"))
        self.assertEqual(self.decision(gap=12), ("fixed", "switch"))
        self.assertEqual(self.decision(limited=True), ("fixed", "switch"))
        self.assertEqual(self.decision(limited=None), ("five", "keep"))

    def test_refresh_and_bound(self):
        c = ChunkFeedback()
        key = (8192, 1)
        decisions = []
        for _ in range(50):
            mode, reason = c.choose(key, "fixed")
            decisions.append(reason)
            c.observe(key, mode, 20 if mode == "fixed" else 50, 1, None)
        self.assertEqual(decisions[:3], ["initial", "probe", "probe"])
        self.assertIn("refresh", decisions)
        self.assertEqual(len(c.history[key]), 16)
        self.assertEqual(c.choose((8192, 2), "three"), ("three", "initial"))
        for i in range(128):
            c.observe((i+1, 1), "fixed", 1, 0, False)
        self.assertEqual(len(c.history), 128)
        self.assertNotIn(key, c.history)

    def test_missing_stat(self):
        with patch("chunk_feedback.STAT") as stat:
            stat.read_text.return_value = "usage_usec 32\nnr_throttled 17\n"
            self.assertEqual(throttle_count(), 17)
            stat.read_text.return_value = "nr_throttled bad"
            self.assertIsNone(throttle_count())
            stat.read_text.side_effect = OSError
            self.assertIsNone(throttle_count())

    def test_order(self):
        modes = tuple(range(5))
        orders = list(five_orders(modes))
        self.assertEqual(len(set(orders)), 10)
        for pos in zip(*orders):
            self.assertEqual(Counter(pos), Counter({m: 2 for m in modes}))
        pairs = Counter(p for seq in orders for p in zip(seq, seq[1:]))
        self.assertEqual(pairs, Counter({p: 2 for p in permutations(modes, 2)}))

    def test_engine(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
        if len(cpus) < 2:
            self.skipTest("Needs two CPUs")
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in (1, 2)])
        for option in ("auto_chunks", "adaptive_chunks"):
            with self.assertRaises(ValueError):
                WorkSharingInference(policy, feedback_chunks=True, **{option: True})
        with WorkSharingInference(policy, feedback_chunks=True) as engine:
            ids = np.arange(2047)[::-1]
            ref, _ = engine.run(ids, workers=1)
            with patch("workshare.throttle_count", side_effect=[1, 2, 2, 2, None, None]) as counter:
                for expected, hit in [("three", 1), ("fixed", 0), ("five", None)]:
                    scores, _ = engine.run(ids)
                    np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                    self.assertEqual(engine.chunk_report["selected"], expected)
                    self.assertEqual(engine.chunk_report["limited"], hit)
                    self.assertEqual(bool(engine.claims), expected != "fixed")
                engine.run(ids[:128])
                self.assertFalse(engine.chunk_report)
                self.assertEqual(counter.call_count, 6)
