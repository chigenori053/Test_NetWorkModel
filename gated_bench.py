import csv
from time import perf_counter_ns

from adaptive import Policy, np
from feedback_bench import load
from gated import GatedInference
from load_matrix import PATTERNS, run
from parallel_test import frontier


def transitions():
    with GatedInference(Policy.load("calibration.csv")) as engine, open(
            "transitions.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, "phase trial nodes reason next_active external assigned ms".split(),
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        inputs = [frontier(7), frontier(13)]
        refs = [engine.run(ids, workers=1)[0] for ids in inputs]
        for phase, cpus in [("idle", ()), ("busy", (0, 1, 3)), ("recovery", ())]:
            with load(cpus):
                for i in range(15):
                    for ids, ref in zip(inputs, refs):
                        start = perf_counter_ns()
                        scores, _ = engine.run(ids)
                        elapsed = (perf_counter_ns()-start)/1e6
                        np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                        writer.writerow(dict(phase=phase, trial=i+1, nodes=len(ids), ms=elapsed,
                                             **engine.last))


if __name__ == "__main__":
    transitions()
    run("gated_matrix.csv", PATTERNS, 6, 142, gated=True)
    run("gated013.csv", [(0, 1, 3), ()], 30, 89, gated=True)
