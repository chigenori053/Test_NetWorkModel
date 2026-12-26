import os
import unittest

from adaptive import Policy, np
from workshare import WorkSharingInference


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.cpus = tuple(sorted(os.sched_getaffinity(0))[:3])
        self.policy = Policy(self.cpus, [(2048, 1, n, 1/n) for n in range(1, len(self.cpus)+1)])

    def test_coverage_order_and_reuse(self):
        rng = np.random.default_rng(820)
        with WorkSharingInference(self.policy, max_nodes=4096) as engine:
            for size, depth in [(2047, 1), (2048, 4), (4096, 1), (4097, 1), (300, 1)]:
                ids = rng.integers(0, 65536, size=size*2, dtype=np.int32)[::2]
                ref, _ = engine.run(ids, depth, workers=1)
                output, count = engine.run(ids, depth)
                np.testing.assert_allclose(output, ref, atol=1e-6, rtol=1e-5)
                self.assertEqual(len(engine.worker_times[0]), count)
                self.assertFalse(np.shares_memory(output, np.frombuffer(
                    engine.worker_state[1], dtype=np.float32)))
                if size == 2047 and len(self.cpus) > 1:
                    self.assertGreater(engine.worker_state[2].value, size)
            self.assertFalse(engine.pending)

    def test_sleep_and_light(self):
        with WorkSharingInference(self.policy, reuse_ms=1000) as engine:
            ids = np.arange(2048)
            ref, _ = engine.run(ids, workers=1)
            engine.gate.remaining = 1
            engine.gate.active = False
            values, count = engine.run(ids)
            self.assertEqual(engine.last["reason"], "sleep")
            self.assertEqual(sum(engine.sleep_counts), len(ids))
            self.assertEqual(len(engine.sleep_counts), count)
            np.testing.assert_allclose(values, ref, atol=1e-6, rtol=1e-5)
            tid = engine.light_tid
            engine.run(ids[:128], workers=1)
            self.assertEqual(tid, engine.light_tid)
            with self.assertRaises(ValueError):
                engine.run(ids[:0])

    def test_capacity(self):
        with self.assertRaises(ValueError):
            WorkSharingInference(self.policy, max_nodes=0)


if __name__ == "__main__":
    unittest.main()
