"""Measure the parent path alone and repeat full inference with CPU 0 held fixed."""
import csv
import random
from itertools import permutations
from statistics import median
from time import monotonic_ns, perf_counter_ns

from overhead_bench import OriginalReuse, GatedInference, Policy, PATTERNS, frontier, load, np


class Immediate:
    """Bypass real inference and IPC, keeping selection, split and result assembly."""
    result_data = np.zeros(128, dtype=np.float32)

    def submit(self, fn, part, steps):
        return self

    def result(self, timeout):
        return self.result_data


def variants(policy):
    return {"gated": GatedInference(policy), "reuse": OriginalReuse(policy, reuse_ms=1000),
            "fast": GatedInference(policy, reuse_ms=1000)}


def local(policy, ids):
    rng = random.Random(52)
    engines = variants(policy)
    for engine in engines.values():
        engine.pools = [Immediate() for _ in engine.cpus]
    with open("overhead_local.csv", "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["busy", "trial", "mode", "us_per_call"])
        for busy in (set(), {2}, {0}):
            samples = {name: [] for name in engines}
            for i in range(21):
                for name in rng.sample(list(engines), 3):
                    engine = engines[name]
                    engine.balance.busy = busy
                    engine.balance.observed_ns = monotonic_ns()
                    engine.run(ids)
                    start = perf_counter_ns()
                    for _ in range(1000):
                        engine.run(ids)
                    us = (perf_counter_ns()-start)/1e6
                    assert monotonic_ns()-engine.balance.observed_ns < 1_000_000_000
                    writer.writerow([" ".join(map(str, busy)) or "none", i, name, us])
                    samples[name].append(us)
            print(busy, {k: median(v) for k, v in samples.items()}, flush=True)


def fixed(policy, ids):
    rng = random.Random(37)
    engines = variants(policy)
    with engines["gated"] as base, open("overhead_fixed.csv", "w", newline="") as out:
        for engine in engines.values():
            engine.pools = base.pools
        ref, _ = base.run(ids, workers=1)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("load trial position mode ms".split())
        for cpus in rng.sample(PATTERNS, len(PATTERNS)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            orders = list(permutations(engines))*4
            rng.shuffle(orders)
            with load(cpus):
                for trial, order in enumerate(orders, 1):
                    for pos, name in enumerate(order, 1):
                        engine = engines[name]
                        # Synthetic recent entry forces the reuse check but never redirects CPU 0.
                        engine.balance.busy = {2}
                        engine.balance.observed_ns = monotonic_ns()
                        start = perf_counter_ns()
                        values, count = engine.run(ids)
                        ms = (perf_counter_ns()-start)/1e6
                        assert count == 1 and engine.last["assigned"] == "0"
                        np.testing.assert_array_equal(values, ref)
                        writer.writerow([label, trial, pos, name, ms])
            out.flush()


if __name__ == "__main__":
    policy = Policy.load("calibration.csv")
    ids = frontier(7)
    local(policy, ids)
    fixed(policy, ids)
