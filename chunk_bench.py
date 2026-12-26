"""Paired benchmark with identical process pools and separate controller histories."""
import csv
import random
from itertools import permutations

from adaptive import Policy
from feedback_bench import load
from load_matrix import CASES, PATTERNS
from parallel_test import frontier
from workshare import WorkSharingInference
from workshare_bench import record


def balanced_orders(names):
    # The 12 even permutations balance positions and ordered adjacent pairs.
    for order in permutations(range(4)):
        inversions = sum(a > b for i, a in enumerate(order) for b in order[i+1:])
        if inversions % 2 == 0:
            yield tuple(names[i] for i in order)


def five_orders(names):
    # Williams design for five treatments with reversed sequences.
    for start in range(5):
        order = tuple(names[(start+i) % 5] for i in (0, 1, -1, 2, -2))
        yield order
        yield order[::-1]


def run(path, patterns, rounds, seed, *, three_way=False, include_auto=False,
        include_feedback=False):
    if include_feedback and rounds % 10:
        raise ValueError("Five-way comparison requires a multiple of 10 rounds")
    if include_auto and rounds % 12:
        raise ValueError("Four-way comparison requires a multiple of 12 rounds")
    if rounds < 1 or rounds % (6 if three_way else 2):
        raise ValueError("Every execution order must occur equally often")
    policy = Policy.load("calibration.csv")
    rng = random.Random(seed)
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    with WorkSharingInference(policy, reuse_ms=1000) as base, open(path, "w", newline="") as out:
        engines = {"fixed": base}
        modes = {"five": 32, "three": 128} if three_way or include_auto or include_feedback else {"guided": 32}
        if include_auto or include_feedback:
            modes["auto"] = 128
        if include_feedback:
            modes["feedback"] = 128
        for name, minimum in modes.items():
            engine = WorkSharingInference(policy, reuse_ms=1000,
                                          adaptive_chunks=name in ("five", "three", "guided"),
                                          feedback_chunks=name == "feedback",
                                          auto_chunks=name == "auto",
                                          min_chunk=minimum)
            engine.worker_state = base.worker_state
            engine.pools = base.pools
            engine.light_pool = base.light_pool
            engines[name] = engine
        refs = {(n, d): base.run(inputs[n], d, 1)[0] for n, d in CASES}
        fields = ("load trial nodes steps position mode ms count assigned reason chunks start_ms "
                  "finish_ms start_gap_ms gap_ms tail_ms periods hits throttled_us usage_us max_error "
                  "widths pressure")
        if include_feedback:
            fields += " selected decision dispatch_ms limited"
        writer = csv.DictWriter(out, fields.split(), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cpus in rng.sample(patterns, len(patterns)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            permutations_list = (list(balanced_orders(tuple(engines))) if include_auto
                                 else list(permutations(engines)))
            if include_feedback:
                permutations_list = list(five_orders(tuple(engines)))
            orders = {case: rng.sample(permutations_list * (rounds//len(permutations_list)), rounds)
                      for case in CASES}
            with load(cpus):
                for i in range(rounds):
                    for n, d in rng.sample(CASES, len(CASES)):
                        names = orders[n, d][i]
                        for pos, name in enumerate(names, 1):
                            stats = record(engines[name], inputs[n], d, refs[n, d])
                            if name == "feedback":
                                stats.update(engines[name].chunk_report)
                            if name != "fixed" and stats["reason"] != "light":
                                stats["widths"] = "|".join(" ".join(str(w) for w, _ in seq)
                                                           for seq in engines[name].claims)
                                stats["pressure"] = "|".join(" ".join(str(p) for _, p in seq)
                                                             for seq in engines[name].claims)
                            writer.writerow(dict(load=label, trial=i+1, nodes=n, steps=d,
                                                 position=pos, mode=name, **stats))
                    out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run("chunk_matrix.csv", PATTERNS, 8, 142)
    run("chunk013.csv", [(0, 1, 3)], 40, 918)
