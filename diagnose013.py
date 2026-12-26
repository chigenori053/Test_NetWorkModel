"""Randomized placement and split controls under contention on CPUs 0,1,3."""
import csv
import random
from time import perf_counter_ns

from adaptive import Policy, np
from balanced import BalancedInference, measure_part
from feedback_bench import load
from parallel_test import frontier
from scaling import throttled


def main():
    policy = Policy.load("calibration.csv")
    rng = random.Random(315)
    cases = [(8192, 1), (2048, 4)]
    configs = {"024": (0, 2, 4), "243": (2, 4, 3), "24": (2, 4), "24weighted": (2, 4)}
    with BalancedInference(policy) as engine, open("diagnose013.csv", "w", newline="") as out:
        pools = dict(zip(engine.cpus, engine.pools))
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("nodes steps trial config ms throttled chunks duration_ms".split())
        inputs = {n: frontier(n.bit_length()-1) for n, _ in cases}
        refs = {(n, d): engine.run(inputs[n], d, 1)[0] for n, d in cases}
        with load((0, 1, 3)):
            for trial in range(1, 21):
                for n, d in rng.sample(cases, 2):
                    for name in rng.sample(list(configs), 4):
                        cpus = configs[name]
                        before = throttled()
                        start = perf_counter_ns()
                        parts = (engine.balance.split(inputs[n], cpus) if name == "24weighted"
                                 else np.array_split(inputs[n], len(cpus)))
                        jobs = [pools[c].submit(measure_part, part, d) for c, part in zip(cpus, parts)]
                        values, cpu, durations = zip(*(job.result(timeout=60) for job in jobs))
                        result = np.concatenate(values)
                        elapsed = perf_counter_ns()-start
                        delta = throttled()-before
                        if name == "24weighted":
                            zero = dict.fromkeys(engine.cpus, 0)
                            engine.balance.update(zero, zero, elapsed, cpus, parts, cpu, durations)
                        np.testing.assert_allclose(result, refs[n, d], atol=1e-6, rtol=1e-5)
                        writer.writerow([n, d, trial, "cpu"+name, elapsed/1e6, delta,
                                         " ".join(str(len(p)) for p in parts),
                                         " ".join(str(t/1e6) for t in durations)])


if __name__ == "__main__":
    main()
