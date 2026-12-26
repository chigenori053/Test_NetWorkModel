import os
import unittest

from adaptive import Policy, np
from balanced import BalancedInference, Balancer
from feedback import TICK_NS


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.cpus = (0, 2, 4, 1, 3)
        self.policy = Policy(self.cpus, [(8192, 1, n, 10+abs(3-n)) for n in range(1, 6)])
        self.b = Balancer(self.policy)

    def test_contention_and_recovery(self):
        t = 10*TICK_NS
        zero = dict.fromkeys(self.cpus, 0)
        loaded = {**zero, 0: t, 1: t, 2: t, 4: t}
        for _ in range(4):
            self.b.update(zero, loaded, t, (2, 4), [range(512)]*2, [t, t], [t, t])
        self.assertEqual(self.b.select(8192, 1), (2, 4, 3))
        self.b.busy.add(3)
        self.assertEqual(self.b.select(8192, 1), (2, 4))
        self.b.busy.update(self.cpus)
        self.assertEqual(self.b.select(8192, 1), (0, 2, 4))
        for _ in range(4):
            self.b.update(zero, zero, t, (0,), [range(128)], [0], [t])
        self.assertFalse(self.b.busy)

    def test_split_and_order(self):
        ids = np.arange(8191)
        cpus = self.b.select(len(ids), 1)
        parts = self.b.split(ids, cpus)
        t = 10*TICK_NS
        zero = dict.fromkeys(self.cpus, 0)
        self.b.update(zero, zero, t, cpus, parts, [0]*3, [t, t/2, t/2])
        new = self.b.split(ids, cpus)
        self.assertLess(len(new[0]), len(parts[0]))
        np.testing.assert_array_equal(np.concatenate(new), ids)
        self.assertEqual(self.b.select(1, 1), (0,))

    def test_engine(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:3])
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in range(1, len(cpus)+1)])
        ids = np.arange(2047)
        with BalancedInference(policy) as engine:
            expected, _ = engine.run(ids, workers=1)
            for _ in range(3):
                scores, used = engine.run(ids)
                np.testing.assert_allclose(scores, expected, atol=1e-6, rtol=1e-5)
                self.assertEqual(len(engine.last["assigned"].split()), used)
            with self.assertRaises(ValueError):
                engine.run(ids[:0])


if __name__ == "__main__":
    unittest.main()
