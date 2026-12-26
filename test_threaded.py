import os
import threading
import unittest
from unittest.mock import patch

from adaptive import Policy, np
from threaded import ThreadedInference


class ThreadTests(unittest.TestCase):
    def setUp(self):
        self.mask = os.sched_getaffinity(0)
        self.cpus = tuple(sorted(self.mask)[:2])
        self.policy = Policy(self.cpus, [(128, 1, n, n) for n in range(1, len(self.cpus)+1)])

    def test_resident_and_caller(self):
        ids = np.arange(256)[::2]
        caller = threading.get_native_id()
        with ThreadedInference(self.policy, reuse_ms=1000) as engine:
            tid = engine.light_tid
            self.assertNotEqual(caller, tid)
            expected, _ = engine.run(ids, workers=1)
            original = engine.local_predict
            observed = []

            def check(x, steps):
                observed.append((threading.get_native_id(), os.sched_getaffinity(0)))
                return original(x, steps)

            engine.local_predict = check
            with patch("gated.monotonic_ns", return_value=11), \
                    patch("gated.usage_ns", side_effect=AssertionError), \
                    patch("balanced.occupied", side_effect=AssertionError):
                for target in (*self.cpus, self.cpus[0]):
                    engine.balance.busy = set(self.cpus) - {target}
                    engine.balance.observed_ns = 10
                    result, count = engine.run(ids)
                    self.assertEqual(count, 1)
                    self.assertEqual(observed[-1], (tid, {target}))
                    self.assertEqual(os.sched_getaffinity(0), self.mask)
                    np.testing.assert_array_equal(result, expected)
        self.assertFalse(any(t.native_id == tid for t in threading.enumerate()))

    def test_failure_and_fallback(self):
        with ThreadedInference(self.policy) as engine:
            tid = engine.light_tid
            with patch.object(engine, "local_predict", side_effect=RuntimeError("worker failed")):
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    engine.run(np.arange(128))
                engine.run(np.arange(128), workers=1)
                engine.run(np.arange(512))
            engine.run(np.arange(128))
            self.assertEqual(engine.light_tid, tid)
            self.assertEqual(os.sched_getaffinity(0), self.mask)

    def test_multiworker_light(self):
        if len(self.cpus) < 2:
            self.skipTest("Needs two CPUs")
        policy = Policy(self.cpus, [(128, 1, 1, 9), (128, 1, 2, 4)])
        with ThreadedInference(policy) as engine:
            with patch.object(engine, "_single_light", side_effect=AssertionError):
                _, count = engine.run(np.arange(128))
                self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
