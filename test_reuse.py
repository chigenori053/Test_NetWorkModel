import os
import unittest
from unittest.mock import patch

from adaptive import Policy, np
from gated import GatedInference


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.cpus = tuple(sorted(os.sched_getaffinity(0))[:3])
        self.policy = Policy(self.cpus, [(128, 1, n, n) for n in range(1, len(self.cpus)+1)])

    def test_expiry_and_priority(self):
        engine = GatedInference(self.policy, reuse_ms=1000)
        engine.balance.busy.add(self.cpus[0])
        self.assertEqual(engine.light_cpus(1), self.cpus[:1])
        engine.balance.observed_ns = 123
        with patch("gated.monotonic_ns", return_value=1_000_000_122):
            self.assertEqual(engine.light_cpus(1), (self.cpus[1 % len(self.cpus)],))
            engine.balance.busy.update(self.cpus)
            self.assertEqual(engine.light_cpus(len(self.cpus)), self.cpus)
        engine.balance.busy = {self.cpus[0]}
        with patch("gated.monotonic_ns", return_value=1_000_000_123):
            self.assertEqual(engine.light_cpus(1), self.cpus[:1])

    def test_light_dispatch_no_monitoring(self):
        if len(self.cpus) < 2:
            self.skipTest("Needs two CPUs")
        ids = np.arange(128)
        with GatedInference(self.policy, reuse_ms=1000) as engine:
            ref, count = engine.run(ids, workers=1)
            engine.balance.busy.add(self.cpus[0])
            engine.balance.observed_ns = 100
            with patch("gated.monotonic_ns", return_value=200), \
                    patch("gated.usage_ns", side_effect=AssertionError), \
                    patch("balanced.occupied", side_effect=AssertionError):
                scores, active = engine.run(ids)
                self.assertEqual(active, count)
                self.assertEqual(engine.last["assigned"], str(self.cpus[1]))
                self.assertEqual(engine.last["redirected"], 1)
                self.assertEqual(engine.balance.observed_ns, 100)
                np.testing.assert_array_equal(scores, ref)
                engine.run(ids, workers=1)
                self.assertEqual(engine.last, {})

    def test_low_load_invalidates_before_sleep(self):
        engine = GatedInference(self.policy, reuse_ms=1000)
        engine.gate.active = True
        b = engine.balance
        b.observed_ns = 50
        zeros = dict.fromkeys(self.cpus, 0)
        with patch("gated.usage_ns", return_value=0):
            b.begin()
            b.update(zeros, zeros, 40_000_000, self.cpus[:1], [range(128)], [0], [1])
        self.assertTrue(engine.gate.active)
        self.assertIsNone(b.observed_ns)

    def test_invalid_lifetime(self):
        for ttl in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                GatedInference(self.policy, reuse_ms=ttl)


if __name__ == "__main__":
    unittest.main()
