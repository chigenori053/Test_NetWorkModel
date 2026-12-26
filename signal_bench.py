"""Measure independent online histories for the two scheduling signals."""
import csv
import random

from adaptive import Policy
from chunk_feedback import ChunkFeedback
from feedback_bench import load
from load_matrix import CASES, PATTERNS
from parallel_test import frontier
from workshare import WorkSharingInference
from workshare_bench import record

SIGNALS = {"full": (True, True), "gap": (True, False),
           "quota": (False, True), "time": (False, False)}


def orders():
    names = tuple(SIGNALS)
    return [tuple(names[(i+j) % 4] for j in (0, 1, 3, 2)) for i in range(4)]


def plan(seed=1701):
    """Precompute trial order so reversing placements preserves each local schedule."""
    rng = random.Random(seed)
    blocks = []
    for cpus in rng.sample(PATTERNS, len(PATTERNS)):
        schedule = {case: rng.sample(orders(), 4) for case in CASES}
        trials = [(i+1, n, d, schedule[n, d][i])
                  for i in range(4) for n, d in rng.sample(CASES, len(CASES))]
        blocks.append((cpus, trials))
    return blocks


def run(path="signal_matrix.csv", blocks=None):
    if blocks is None:
        blocks = plan()
    policy = Policy.load("calibration.csv")
    inputs = {n: frontier(n.bit_length()-1) for n, _ in CASES}
    engines = {}
    with WorkSharingInference(policy, reuse_ms=1000) as base, open(
            path, "w", newline="") as out:
        for mode, (gap, quota) in SIGNALS.items():
            controller = ChunkFeedback(use_gap=gap, use_quota=quota)
            engine = WorkSharingInference(policy, reuse_ms=1000, feedback_chunks=controller)
            engine.worker_state = base.worker_state
            engine.pools = base.pools
            engine.light_pool = base.light_pool
            engines[mode] = engine
        refs = {(n, d): base.run(inputs[n], d, 1)[0] for n, d in CASES}
        fields = ("load trial nodes steps position mode ms count assigned reason chunks start_ms "
                  "finish_ms gap_ms hits max_error widths pressure selected decision dispatch_ms limited")
        writer = csv.DictWriter(out, fields.split(), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for cpus, trials in blocks:
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            with load(cpus):
                for trial, n, d, names in trials:
                    for pos, mode in enumerate(names, 1):
                        engine = engines[mode]
                        stats = record(engine, inputs[n], d, refs[n, d])
                        stats.update(engine.chunk_report)
                        for index, field in enumerate(("widths", "pressure")):
                            stats[field] = "|".join(" ".join(str(pair[index]) for pair in seq)
                                                    for seq in engine.claims)
                        writer.writerow(dict(load=label, trial=trial, nodes=n, steps=d,
                                             position=pos, mode=mode, **stats))
            out.flush()
            print(label, flush=True)


if __name__ == "__main__":
    run()
