import os
import unittest
from unittest.mock import patch

from adaptive import Policy, np
from gated import Gate, GatedInference


class GateTests(unittest.TestCase):
    def test_sampling_and_hysteresis(self):
        gate = Gate()
        self.assertEqual(gate.mode(128, 4), "sample")
        gate.observe(0)
        self.assertEqual(gate.mode(128, 1), "light")
        self.assertEqual([gate.mode(512, 1) for _ in range(3)], ["sleep", "sleep", "sample"])
        gate.observe(.55)
        self.assertEqual(gate.mode(512, 1), "active")
        self.assertEqual(gate.mode(256, 1), "light")
        for pressure in (.1, .1, .3, .1, .1):
            gate.observe(pressure)
            self.assertTrue(gate.active)
        gate.observe(.1)
        self.assertFalse(gate.active)

    def test_no_monitoring_on_bypass(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
        policy = Policy(cpus, [(512, 1, n, 10/n) for n in range(1, len(cpus)+1)])
        with GatedInference(policy) as engine:
            ids = np.arange(513)
            ref, _ = engine.run(ids, workers=1)
            with patch("gated.usage_ns", return_value=0):
                scores, _ = engine.run(ids)
                self.assertEqual(engine.last["reason"], "sample")
                np.testing.assert_allclose(scores, ref, rtol=1e-5, atol=1e-6)
            with patch("gated.usage_ns", side_effect=AssertionError), \
                    patch("balanced.occupied", side_effect=AssertionError):
                for data, reason in [(ids[:128], "light"), (ids, "sleep")]:
                    scores, _ = engine.run(data)
                    self.assertEqual(engine.last["reason"], reason)
                    np.testing.assert_allclose(scores, ref[:len(data)], rtol=1e-5, atol=1e-6)
                with self.assertRaises(ValueError):
                    engine.run(ids[:0])

    def test_thresholds(self):
        with self.assertRaises(ValueError):
            Gate(interval=0)
        with self.assertRaises(ValueError):
            Gate(light_work=-1)


if __name__ == "__main__":
    unittest.main()
