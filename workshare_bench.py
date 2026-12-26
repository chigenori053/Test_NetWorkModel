"""Compare the same worker pools and CPU order, with task-level cgroup accounting."""
import csv
import random
from pathlib import Path
from time import perf_counter_ns

from adaptive import Policy, np
from balanced import measured
from feedback_bench import load
from load_matrix import CASES, PATTERNS
from parallel_test import frontier
from workshare import ThreadedInference, WorkSharingInference


def counters():
    data = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return tuple(int(data[k]) for k in ("nr_periods", "nr_throttled", "throttled_usec", "usage_usec"))


class Baseline(ThreadedInference):
    def _sleep(self, ids, steps):
        # Match the existing equal split in sleep mode, recording the same timestamps.
        n = self.policy.choose(len(ids), steps)
        parts = np.array_split(ids, n)
        jobs = [p.submit(measured, part, steps) for p, part in zip(self.pools, parts)]
        scores, _, starts, ends = zip(*(job.result(timeout=60) for job in jobs))
        self.worker_times = starts, ends
        self.sleep_counts = tuple(map(len, parts))
        return np.concatenate(scores), n


def record(engine, ids, steps, ref):
    initial = counters()
    begin = perf_counter_ns()
    scores, count = engine.run(ids, steps)
    elapsed = (perf_counter_ns()-begin)/1e6
    periods, hits, blocked, usage = [b-a for a, b in zip(initial, counters())]
    np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
    if scores.argmax() != ref.argmax():
        raise AssertionError("Different best node")
    stats = engine.last.copy()
    if stats["reason"] != "light":
        starts, ends = engine.worker_times
        if stats["reason"] == "sleep":
            stats["chunks"] = " ".join(map(str, engine.sleep_counts))
        assert sum(map(int, stats["chunks"].split())) == len(ids)
        assert len(starts) == len(ends) == count
        stats.update(start_ms=" ".join(str((t-begin)/1e6) for t in starts),
                     finish_ms=" ".join(str((t-begin)/1e6) for t in ends),
                     gap_ms=(max(ends)-min(ends))/1e6,
                     start_gap_ms=(max(starts)-min(starts))/1e6,
                     tail_ms=elapsed-(max(ends)-begin)/1e6)
    return dict(ms=elapsed, count=count, periods=periods, hits=hits, throttled_us=blocked,
                usage_us=usage, max_error=np.max(abs(scores-ref)), **stats)


def run(path, patterns, rounds, seed):
    policy = Policy.load("calibration.csv")
    rng = random.Random(seed)
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    with WorkSharingInference(policy, reuse_ms=1000) as shared, open(path, "w", newline="") as out:
        base = Baseline(policy, reuse_ms=1000)
        base.pools = shared.pools
        base.light_pool = shared.light_pool
        engines = {"current": base, "shared": shared}
        refs = {(n, d): shared.run(inputs[n], d, 1)[0] for n, d in CASES}
        fields = ("load trial nodes steps position mode ms count assigned reason chunks start_ms "
                  "finish_ms start_gap_ms gap_ms tail_ms periods hits throttled_us usage_us max_error")
        writer = csv.DictWriter(out, fields.split(), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cpus in rng.sample(patterns, len(patterns)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            orders = {case: rng.sample([0, 1]*(rounds//2), rounds) for case in CASES}
            with load(cpus):
                for i in range(rounds):
                    for n, d in rng.sample(CASES, len(CASES)):
                        names = list(engines)
                        if orders[n, d][i]:
                            names.reverse()
                        for pos, name in enumerate(names, 1):
                            stats = record(engines[name], inputs[n], d, refs[n, d])
                            writer.writerow(dict(load=label, trial=i+1, nodes=n, steps=d,
                                                 position=pos, mode=name, **stats))
                    out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run("workshare_matrix.csv", PATTERNS, 8, 142)
    run("workshare013.csv", [(0, 1, 3)], 40, 918)
