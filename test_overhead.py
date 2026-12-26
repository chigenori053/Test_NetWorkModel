import os
import unittest
from unittest.mock import patch
from itertools import combinations

from overhead_bench import GatedInference, OriginalReuse, Policy, np


class FastPathTests(unittest.TestCase):
    def setUp(self):
        self.cpus = tuple(sorted(os.sched_getaffinity(0))[:5])
        self.policy = Policy(self.cpus, [(128, 1, n, n) for n in range(1, len(self.cpus)+1)])

    def test_selection_matches_previous(self):
        old = OriginalReuse(self.policy, reuse_ms=1000)
        new = GatedInference(self.policy, reuse_ms=1000)
        with patch("gated.monotonic_ns", return_value=10), \
                patch("overhead_bench.monotonic_ns", return_value=10):
            for k in range(len(self.cpus)+1):
                for mask in combinations(self.cpus, k):
                    old.balance.busy = new.balance.busy = set(mask)
                    old.balance.observed_ns = new.balance.observed_ns = 1
                    for count in range(1, len(self.cpus)+1):
                        self.assertEqual(old.light_cpus(count), new.light_cpus(count))

    def test_one_worker_never_splits(self):
        ids = np.arange(256)[::2]
        with GatedInference(self.policy, reuse_ms=1000) as engine:
            expected, _ = engine.run(ids, workers=1)
            with patch("gated.usage_ns", side_effect=AssertionError), \
                    patch("balanced.occupied", side_effect=AssertionError), \
                    patch.object(engine, "_dispatch", side_effect=AssertionError):
                for _ in range(2):
                    scores, count = engine.run(ids)
                    self.assertEqual(count, 1)
                    np.testing.assert_array_equal(scores, expected)
                self.assertEqual(engine._light_count.cache_info().hits, 1)

    def test_multiple_workers(self):
        if len(self.cpus) < 3:
            self.skipTest("Needs three CPUs")
        policy = Policy(self.cpus, [(127, 1, n, 1+abs(n-2))
                                    for n in range(1, len(self.cpus)+1)])
        ids = np.arange(127)
        with GatedInference(policy, reuse_ms=1000) as engine:
            ref, _ = engine.run(ids, workers=1)
            with patch("gated.monotonic_ns", return_value=100):
                engine.balance.observed_ns = 10
                for busy in (set(), {self.cpus[0]}):
                    engine.balance.busy = busy
                    scores, count = engine.run(ids)
                    self.assertEqual(count, 2)
                    self.assertEqual(engine.last["redirected"], int(bool(busy)))
                    np.testing.assert_allclose(scores, ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
