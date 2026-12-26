import os
import unittest
from unittest.mock import patch

from adaptive import Policy, np
from gated import GatedInference


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.original = os.sched_getaffinity(0)
        self.cpus = tuple(sorted(self.original)[:2])
        self.policy = Policy(self.cpus, [(128, 1, n, n) for n in range(1, len(self.cpus)+1)])

    def test_local_scores_and_placement(self):
        ids = np.arange(254)[::2]
        with GatedInference(self.policy, reuse_ms=1000, local_light=True) as engine:
            ref, _ = engine.run(ids, 2, workers=1)
            engine.balance.busy = {self.cpus[0]}
            engine.balance.observed_ns = 100
            with patch("gated.monotonic_ns", return_value=101), \
                    patch("gated.usage_ns", side_effect=AssertionError), \
                    patch("balanced.occupied", side_effect=AssertionError), \
                    patch.object(engine.pools[-1], "submit", side_effect=AssertionError):
                scores, count = engine.run(ids, 2)
            self.assertEqual(count, 1)
            self.assertEqual(engine.last["assigned"], str(self.cpus[-1]))
            self.assertEqual(os.sched_getaffinity(0), self.original)
            np.testing.assert_array_equal(scores, ref)

    def test_exception_restores_affinity(self):
        engine = GatedInference(self.policy, local_light=True)

        def broken(x, steps):
            self.assertEqual(os.sched_getaffinity(0), {self.cpus[0]})
            raise RuntimeError("test failure")

        engine.local_predict = broken
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            engine.run(np.arange(128))
        self.assertEqual(os.sched_getaffinity(0), self.original)

    def test_heavy_and_fixed_use_pool(self):
        with GatedInference(self.policy, local_light=True) as engine:
            with patch.object(engine, "_single_light", side_effect=AssertionError):
                engine.run(np.arange(128), workers=1)
                engine.run(np.arange(512))

    def test_multiple_light_workers(self):
        if len(self.cpus) < 2:
            self.skipTest("Needs two CPUs")
        policy = Policy(self.cpus, [(128, 1, 1, 10), (128, 1, 2, 5)])
        with GatedInference(policy, local_light=True) as engine:
            ref, _ = engine.run(np.arange(128), workers=1)
            with patch.object(engine, "_single_light", side_effect=AssertionError):
                scores, count = engine.run(np.arange(128))
            self.assertEqual(count, 2)
            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
