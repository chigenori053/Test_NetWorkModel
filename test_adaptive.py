import os
import unittest

from adaptive import Inference, Policy, np
from parallel_test import frontier, make_network


class AdaptiveTests(unittest.TestCase):
    def test_selection(self):
        policy = Policy((0, 1, 2), [
            (n, d, i, ms)
            for n, d, times in [(16, 1, [10.4, 10, 11]), (16, 4, [30, 15, 10]),
                                (128, 1, [30, 10, 12])]
            for i, ms in enumerate(times, 1)])
        self.assertEqual(policy.choose(16, 1), 1)
        self.assertEqual(policy.choose(16, 4), 3)
        self.assertEqual(policy.choose(120, 1), 2)
        self.assertEqual(policy.choose(1, 4), 1)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            Policy((0, 1), [(100, 1, 1, 10)])

    def test_mixed_tasks(self):
        cpus = sorted(os.sched_getaffinity(0))[:3]
        count = len(cpus)
        policy = Policy(cpus, [(257, d, n, n if d == 1 else 1/n)
                               for d in (1, 4) for n in range(1, count+1)])
        ids = frontier(9)[:257]
        net = make_network()
        x = ((ids[:, None] >> np.arange(16)) & 1).astype(np.float32)
        with Inference(cpus, policy) as engine:
            for depth in (1, 4, 1):
                scores, workers = engine.run(ids, depth)
                self.assertEqual(workers, 1 if depth == 1 else count)
                np.testing.assert_allclose(scores, net(x, depth), atol=1e-6, rtol=1e-5)
            with self.assertRaises(ValueError):
                engine.run(ids[:0])
            with self.assertRaises(ValueError):
                engine.run(ids, workers=count+1)


if __name__ == "__main__":
    unittest.main()
