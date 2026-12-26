"""Compare single-worker IPC and local inference on the same CPU placements."""
import csv
import random
from time import perf_counter_ns

from adaptive import np, Policy
from feedback_bench import load
from gated import GatedInference
from load_matrix import CASES, PATTERNS
from parallel_test import frontier


def run(path, patterns, rounds, seed):
    policy = Policy.load("calibration.csv")
    rng = random.Random(seed)
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    with GatedInference(policy, reuse_ms=1000) as pool, open(path, "w", newline="") as out:
        local = GatedInference(policy, reuse_ms=1000, local_light=True)
        local.pools = pool.pools
        engines = {"process": pool, "local": local}
        refs = {(n,d): pool.run(inputs[n], d, 1)[0] for n,d in CASES}
        fields = "load trial nodes steps position mode ms count assigned reason redirected max_error".split()
        writer = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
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
                            engine = engines[name]
                            start = perf_counter_ns()
                            scores, count = engine.run(inputs[n], d)
                            elapsed = (perf_counter_ns()-start)/1e6
                            ref = refs[n, d]
                            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                            if scores.argmax() != ref.argmax():
                                raise AssertionError("Best node changed")
                            writer.writerow(dict(load=label, trial=i+1, nodes=n, steps=d,
                                                 position=pos, mode=name, ms=elapsed, count=count,
                                                 max_error=np.max(abs(scores-ref)), **engine.last))
                    out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run("ipc_matrix.csv", PATTERNS, 8, 142)
    run("ipc013.csv", [(0, 1, 3)], 40, 918)
