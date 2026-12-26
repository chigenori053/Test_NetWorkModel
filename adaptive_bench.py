"""Calibrate once, then compare adaptive and fixed policies on fresh trials."""
import csv
import random
from time import perf_counter_ns

from adaptive import Inference, Policy, np
from parallel_test import frontier

CPUS = (0, 2, 4, 1, 3)
GRID = [(size, steps) for size in (16, 128, 512, 2048, 8192) for steps in (1, 4)]
CHECK = GRID + [(256, 2), (1024, 2), (2047, 1), (32768, 1)]


def measure(engine, path, cases, modes, repeats, seed):
    rng = random.Random(seed)
    inputs = {n: frontier((n-1).bit_length())[:n] for n, _ in cases}
    refs = {(n, d): engine.run(inputs[n], d, 1)[0] for n, d in cases}
    with open(path, "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["cpus", "trial", "nodes", "steps", "mode", "workers", "ms", "max_error"])
        for trial in range(1, repeats+1):
            for n, d in rng.sample(cases, len(cases)):
                for mode in rng.sample(modes, len(modes)):
                    start = perf_counter_ns()
                    scores, count = engine.run(inputs[n], d, mode)
                    ms = (perf_counter_ns() - start) / 1e6
                    ref = refs[n, d]
                    np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                    if scores.argmax() != ref.argmax():
                        raise AssertionError("Best node changed")
                    writer.writerow([" ".join(map(str, CPUS)), trial, n, d,
                                     "fixed" if mode else "auto", count, ms,
                                     np.max(abs(scores - ref))])
            out.flush()
            print(path, trial, flush=True)


if __name__ == "__main__":
    with Inference(CPUS) as engine:
        measure(engine, "calibration.csv", GRID, [1, 2, 3, 4, 5], 9, 31)
    policy = Policy.load("calibration.csv")
    print(policy.choices, flush=True)
    with Inference(CPUS, policy) as engine:
        measure(engine, "adaptive_results.csv", CHECK, [None, 3], 20, 32)
