import os
import unittest
from collections import Counter
from itertools import permutations

from adaptive import Policy, np
from chunk_bench import balanced_orders
from workshare import WorkSharingInference, use_three_levels


class SwitchTests(unittest.TestCase):
    def test_boundaries(self):
        for nodes in (128, 1279, 1280, 1920, 2047, 2048, 2049, 8192):
            self.assertEqual(use_three_levels(nodes, 1), 1280 <= nodes <= 2048)
            for steps in (2, 4):
                self.assertFalse(use_three_levels(nodes, steps))

    def test_alternating_requests(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
        if len(cpus) != 2:
            self.skipTest("Needs two CPUs")
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in (1, 2)])
        with self.assertRaises(ValueError):
            WorkSharingInference(policy, auto_chunks=True, adaptive_chunks=True)
        with WorkSharingInference(policy, auto_chunks=True) as engine:
            for n, steps, guided in [(2048, 1, True), (2048, 4, False),
                                     (1280, 1, True), (2049, 1, False),
                                     (2047, 1, True), (8192, 1, False)]:
                ids = np.arange(n, dtype=np.int64)[::-1]
                ref, _ = engine.run(ids, steps, workers=1)
                scores, count = engine.run(ids, steps)
                np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                self.assertEqual(count, 2)
                self.assertEqual(bool(engine.claims), guided)
                if guided:
                    widths = [w for seq in engine.claims for w, _ in seq]
                    self.assertEqual(sum(widths), n)
                    self.assertEqual([w for w in widths if w not in (128, 256, 512)],
                                     [n % 128] if n % 128 else [])
                else:
                    self.assertGreater(engine.worker_state[2].value, n)

    def test_balanced_orders(self):
        modes = ("fixed", "five", "three", "auto")
        orders = list(balanced_orders(modes))
        self.assertEqual(len(set(orders)), 12)
        for position in zip(*orders):
            self.assertEqual(Counter(position), Counter({m: 3 for m in modes}))
        pairs = Counter(pair for seq in orders for pair in zip(seq, seq[1:]))
        self.assertEqual(pairs, Counter({p: 3 for p in permutations(modes, 2)}))
