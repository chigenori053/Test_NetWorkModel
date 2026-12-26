"""Paired sequences: one light request then three heavy requests, no intervening checks."""
import csv
import ctypes
import os
import random
from itertools import permutations
from time import perf_counter_ns

from adaptive import Policy, np
from feedback_bench import load
from gated import GatedInference
from load_matrix import CASES, PATTERNS
from parallel_test import frontier
from threaded import ThreadedInference

cpu_id = ctypes.CDLL(None).sched_getcpu
cpu_id.argtypes = ()
cpu_id.restype = ctypes.c_int


def run(path, patterns, repeats, seed):
    rng = random.Random(seed)
    policy = Policy.load("calibration.csv")
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    allowed = os.sched_getaffinity(0)
    with ThreadedInference(policy, reuse_ms=1000) as threaded, open(path, "w", newline="") as out:
        direct = GatedInference(policy, reuse_ms=1000, local_light=True)
        direct.pools = threaded.pools
        engines = {"direct": direct, "thread": threaded}
        refs = {(n,d): threaded.run(inputs[n], d, 1)[0] for n,d in CASES}
        direct.run(inputs[128])
        fields = ("load trial position mode seq nodes steps ms cpu_before cpu_after "
                  "count assigned reason chunks max_error").split()
        writer = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cpus in rng.sample(patterns, len(patterns)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            orders = [(heavy, modes) for heavy in permutations(CASES[1:])
                      for modes in permutations(engines)] * repeats
            rng.shuffle(orders)
            with load(cpus):
                for trial, (heavy, modes) in enumerate(orders, 1):
                    for pos, name in enumerate(modes, 1):
                        engine = engines[name]
                        records = []
                        for n, d in (CASES[0], *heavy):
                            before = cpu_id()
                            start = perf_counter_ns()
                            scores, count = engine.run(inputs[n], d)
                            elapsed = perf_counter_ns()-start
                            after = cpu_id()
                            records.append((n, d, before, after, elapsed, scores, count, engine.last))
                        assert os.sched_getaffinity(0) == allowed
                        for seq, (n, d, before, after, elapsed, scores, count, stats) in enumerate(records):
                            ref = refs[n, d]
                            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                            if scores.argmax() != ref.argmax():
                                raise AssertionError("Best node changed")
                            writer.writerow(dict(load=label, trial=trial, position=pos, mode=name,
                                                 seq=seq, nodes=n, steps=d, ms=elapsed/1e6,
                                                 cpu_before=before, cpu_after=after, count=count,
                                                 max_error=np.max(abs(scores-ref)), **stats))
                    out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run("thread_matrix.csv", PATTERNS, 1, 142)
    run("thread013.csv", [(0, 1, 3)], 3, 222)
