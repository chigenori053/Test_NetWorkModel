import unittest

from adaptive import Policy
from feedback import Controller


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy(tuple(range(5)), [(100, 1, n, 10+abs(3-n)*3)
                                              for n in range(1, 6)])
        self.ctl = Controller(self.policy, 4)

    def feed(self, external, times, rounds):
        for _ in range(rounds):
            workers, _ = self.ctl.choose(100, 1)
            self.ctl.record(100, 1, workers, times.get(workers, 10), external)

    def test_pressure_and_recovery(self):
        self.feed(2, {}, 10)
        self.assertEqual(self.ctl.limit, 2)
        self.assertLessEqual(self.ctl.choose(100, 1)[0], 2)
        self.feed(0, {}, 10)
        self.assertEqual(self.ctl.limit, 5)
        self.assertEqual(self.ctl.choose(100, 1)[0], 3)

    def test_latency_moves_both_directions(self):
        self.feed(0, {4: 5}, 39)
        self.assertEqual(self.ctl.choose(100, 1)[0], 4)
        self.feed(0, {3: 2}, 50)
        self.assertEqual(self.ctl.choose(100, 1)[0], 3)
        self.assertEqual(self.ctl.choose(1, 1)[0], 1)

    def test_latency_can_override_cpu_estimate(self):
        self.feed(2, {3: 6}, 14)
        self.assertEqual(self.ctl.limit, 2)
        self.assertEqual(self.ctl.choose(100, 1), (3, "recent"))

    def test_placement_and_release(self):
        self.ctl.external = 2
        before = dict.fromkeys(range(5), 0)
        after = dict(before)
        after[0] = after[1] = after[2] = 100_000_000
        self.ctl.update_busy(before, after, {2: 100_000_000}, 100_000_000)
        self.assertEqual(self.ctl.placement(3), [2, 3, 4])
        self.ctl.external = 0
        self.ctl.update_busy(after, after, {}, 100_000_000)
        self.assertEqual(self.ctl.placement(3), [0, 1, 2])

    def test_small_gain_ignored(self):
        self.feed(0, {4: 9.5}, 39)
        self.assertEqual(self.ctl.choose(100, 1)[0], 3)


if __name__ == "__main__":
    unittest.main()
