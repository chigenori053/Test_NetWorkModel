"""Isolate placement and worker count under load on CPUs 0 and 1."""
import csv
import random
from time import perf_counter_ns

from adaptive import Inference, Policy, np
from feedback import busy_ns, timed_score
from feedback_bench import load
from parallel_test import frontier


def main():
    policy = Policy.load("calibration.csv")
    rng = random.Random(125)
    configs = [(0,), (2,), (0, 2), (2, 4), (0, 2, 4), (2, 4, 3)]
    with Inference(policy.cpus) as engine, open("diagnose01.csv", "w", newline="") as out:
        pools = dict(zip(policy.cpus, engine.pools))
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["nodes", "trial", "cpus", "ms", "own_ms", "other_ms"])
        for size in (128, 8192):
            ids = frontier(size.bit_length()-1)
            ref = engine.run(ids, 1, 1)[0]
            choices = configs[:2] if size == 128 else configs[2:]
            with load((0, 1)):
                for trial in range(20):
                    for cpus in rng.sample(choices, len(choices)):
                        before = busy_ns()
                        start = perf_counter_ns()
                        jobs = [pools[c].submit(timed_score, part, 1)
                                for c, part in zip(cpus, np.array_split(ids, len(cpus)))]
                        parts, times = zip(*(job.result(timeout=60) for job in jobs))
                        elapsed = perf_counter_ns()-start
                        after = busy_ns()
                        other = [after[c]-before[c]-dict(zip(cpus, times)).get(c, 0)
                                 for c in range(5)]
                        np.testing.assert_allclose(np.concatenate(parts), ref, atol=1e-6, rtol=1e-5)
                        writer.writerow([size, trial, " ".join(map(str, cpus)), elapsed/1e6,
                                         " ".join(str(x/1e6) for x in times),
                                         " ".join(str(x/1e6) for x in other)])


if __name__ == "__main__":
    main()
