import os
import unittest

from adaptive import BATCH, Policy, np
from workshare import WorkSharingInference, claim_size


class GuidedTests(unittest.TestCase):
    def test_remaining_and_pressure(self):
        for workers in range(2, 6):
            for remaining, low, high in [
                    (workers * BATCH * 8, 512, 128),
                    (workers * BATCH * 4, 256, 128),
                    (workers * BATCH + 1, 128, 128),
                    (workers * BATCH, 64, 32),
                    (37, 37, 32), (17, 17, 17), (0, 0, 0)]:
                self.assertEqual(claim_size(remaining, workers, False), low)
                self.assertEqual(claim_size(remaining, workers, True), high)

    def test_three_level_boundaries(self):
        for workers in range(2, 6):
            for remaining, low in [(1024*workers, 512), (1024*workers-1, 256),
                                   (512*workers, 256), (512*workers-1, 128),
                                   (128*workers, 128), (129, 128), (128, 128),
                                   (127, 127), (1, 1), (0, 0)]:
                self.assertEqual(claim_size(remaining, workers, False, 128), low)
                self.assertEqual(claim_size(remaining, workers, True, 128), min(128, remaining))

    def test_three_level_engine(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:3])
        if len(cpus) < 2:
            self.skipTest("Needs multiple CPUs")
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in range(1, len(cpus)+1)])
        for invalid in (0, 64, 129, 128.0):
            with self.assertRaises(ValueError):
                WorkSharingInference(policy, adaptive_chunks=True, min_chunk=invalid)
        rng = np.random.default_rng(378)
        with WorkSharingInference(policy, adaptive_chunks=True, min_chunk=128) as engine:
            for size, depth in [(8192, 1), (2047, 4), (2049, 1)]:
                ids = rng.integers(0, 65536, size=size*2, dtype=np.int64)[::2]
                ref, _ = engine.run(ids, depth, workers=1)
                scores, count = engine.run(ids, depth)
                np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                self.assertEqual(len(engine.claims), count)
                widths = [width for seq in engine.claims for width, _ in seq]
                self.assertEqual(sum(widths), size)
                tail = [w for w in widths if w not in (128, 256, 512)]
                self.assertEqual(tail, [size % 128] if size % 128 else [])
                self.assertEqual(engine.worker_state[2].value, size)

    def test_progress(self):
        for workers in range(2, 6):
            for size in (1, 127, 129, 2047, 2048, 65535):
                remaining = size
                pressure = False
                while remaining:
                    width = claim_size(remaining, workers, pressure)
                    self.assertTrue(0 < width <= min(remaining, 512))
                    remaining -= width
                    pressure = not pressure

    def test_multicore_and_fallback(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:3])
        if len(cpus) < 2:
            self.skipTest("Needs multiple CPUs")
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in range(1, len(cpus)+1)])
        rng = np.random.default_rng(142)
        with WorkSharingInference(policy, max_nodes=8192, adaptive_chunks=True) as engine:
            for size, depth in [(8192, 1), (2047, 4), (2048, 1), (8193, 1)]:
                ids = rng.integers(0, 65536, size=size*2, dtype=np.int32)[::2]
                ref, _ = engine.run(ids, depth, workers=1)
                result, count = engine.run(ids, depth)
                np.testing.assert_allclose(result, ref, atol=1e-6, rtol=1e-5)
                self.assertFalse(engine.pending)
                if size > 8192:
                    self.assertEqual(engine.claims, ())
                    continue
                self.assertEqual(len(engine.claims), count)
                widths = [width for seq in engine.claims for width, _ in seq]
                self.assertEqual(sum(widths), size)
                self.assertLess(min(widths), BATCH)
                self.assertEqual(engine.worker_state[2].value, size)


if __name__ == "__main__":
    unittest.main()
