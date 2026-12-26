"""Randomize the caller's starting CPU while keeping both inference placements fixed."""
import csv
import os
import random
from itertools import permutations, product
from time import perf_counter_ns

from thread_bench import ThreadedInference, GatedInference, Policy, cpu_id, load, frontier, np


def main():
    rng = random.Random(110)
    policy = Policy.load("calibration.csv")
    allowed = os.sched_getaffinity(0)
    light, heavy = frontier(7), frontier(13)
    with ThreadedInference(policy, reuse_ms=1000) as thread, open(
            "thread_control.csv", "w", newline="") as out:
        direct = GatedInference(policy, reuse_ms=1000, local_light=True)
        direct.pools = thread.pools
        engines = {"direct": direct, "thread": thread}
        small = direct.run(light)[0]
        large = thread.run(heavy, workers=1)[0]
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("load trial position mode intended before after_light after_heavy light_ms heavy_ms".split())
        for cpus in [(), (0, 1, 3), (2, 3, 4)]:
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            orders = list(permutations(product(engines, (0, 2))))
            rng.shuffle(orders)
            with load(cpus):
                for i, order in enumerate(orders, 1):
                    for position, (mode, cpu) in enumerate(order, 1):
                        engine = engines[mode]
                        # Start on the assigned CPU but restore identical permissions before timing.
                        try:
                            os.sched_setaffinity(0, {cpu})
                        finally:
                            os.sched_setaffinity(0, allowed)
                        before = cpu_id()
                        start = perf_counter_ns()
                        a, _ = engine.run(light)
                        end = perf_counter_ns()
                        middle = cpu_id()
                        begin = perf_counter_ns()
                        b, _ = engine.run(heavy, workers=3)
                        done = perf_counter_ns()
                        after = cpu_id()
                        assert os.sched_getaffinity(0) == allowed
                        np.testing.assert_array_equal(a, small)
                        np.testing.assert_allclose(b, large, atol=1e-6, rtol=1e-5)
                        writer.writerow([label, i, position, mode, cpu, before, middle, after,
                                         (end-start)/1e6, (done-begin)/1e6])
            out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    main()
