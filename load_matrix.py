"""Balanced order of all three methods within each workload and CPU subset."""
import csv
import random
from itertools import combinations, permutations
from time import perf_counter_ns

from adaptive import Inference, Policy, np
from balanced import BalancedInference
from feedback import FeedbackInference
from feedback_bench import load
from parallel_test import frontier

CASES = [(128, 1), (2048, 1), (2048, 4), (8192, 1)]
METHODS = {"auto": Inference.run, "previous": FeedbackInference.run,
           "balanced": BalancedInference.run}
PATTERNS = [p for k in range(6) for p in combinations(range(5), k)]


def run(path, patterns, rounds, seed, *, gated=False):
    policy = Policy.load("calibration.csv")
    rng = random.Random(seed)
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    with BalancedInference(policy) as engine, open(path, "w", newline="") as f:
        methods = METHODS
        if gated:
            from gated import GatedInference
            candidate = GatedInference(policy)
            candidate.pools = engine.pools
            methods = {"auto": Inference.run, "balanced": BalancedInference.run,
                       "gated": GatedInference.run}
        refs = {(n, d): engine.run(inputs[n], d, 1)[0] for n, d in CASES}
        fields = "load trial nodes steps position mode ms count assigned chunks detected reason max_error".split()
        if gated:
            fields.extend(["external", "next_active"])
        writer = csv.DictWriter(f, fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for cpus in rng.sample(patterns, len(patterns)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            with load(cpus):
                orders = {}
                for trial in range(rounds):
                    for n, d in rng.sample(CASES, len(CASES)):
                        if trial % 6 == 0:
                            orders[n, d] = list(permutations(methods))
                            rng.shuffle(orders[n, d])
                        for pos, mode in enumerate(orders[n, d][trial % 6]):
                            target = candidate if mode == "gated" else engine
                            start = perf_counter_ns()
                            scores, count = methods[mode](target, inputs[n], d)
                            ms = (perf_counter_ns()-start)/1e6
                            ref = refs[n, d]
                            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                            if scores.argmax() != ref.argmax():
                                raise AssertionError("Best node changed")
                            stats = target.last if mode != "auto" else dict(
                                assigned=" ".join(map(str, policy.cpus[:count])))
                            writer.writerow(dict(load=label, trial=trial+1, nodes=n, steps=d,
                                                 position=pos+1, mode=mode, ms=ms, count=count,
                                                 max_error=np.max(abs(scores-ref)), **stats))
                    f.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run("load_matrix.csv", PATTERNS, 6, 142)
    run("load01_retest.csv", [(0, 1)], 30, 203)
