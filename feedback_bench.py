"""Paired, randomized comparisons under changing CPU contention."""
import csv
import multiprocessing as mp
import os
import random
from contextlib import contextmanager
from time import perf_counter_ns

from adaptive import Policy, np
from feedback import FeedbackInference
from parallel_test import frontier


def busy(cpu, ready, stop):
    os.sched_setaffinity(0, {cpu})
    ready.set()
    while not stop.is_set():
        sum(range(10000))


@contextmanager
def load(cpus):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    processes = []
    try:
        for cpu in cpus:
            ready = ctx.Event()
            process = ctx.Process(target=busy, args=(cpu, ready, stop))
            process.start()
            processes.append(process)
            if not ready.wait(15):
                raise RuntimeError("CPU load failed to start")
        yield
    finally:
        stop.set()
        for process in processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join()


def main():
    policy = Policy.load("calibration.csv")
    rng = random.Random(245)
    cases = [(128, 1), (2048, 1), (2048, 4), (8192, 1)]
    inputs = {n: frontier(n.bit_length()-1) for n, _ in cases}
    phases = [("normal", ()), ("load43", (4, 3)), ("recovery", ()),
              ("load01", (0, 1)), ("recovery2", ())]
    with FeedbackInference(policy) as engine, open("feedback_results.csv", "w", newline="") as out:
        refs = {(n, d): engine.run(inputs[n], d, 1)[0] for n, d in cases}
        fields = ["phase", "trial", "nodes", "steps", "mode", "workers", "ms",
                  "max_error", "assigned", "cpu_pct", "external_cores", "limit", "next_limit", "reason"]
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        for phase, cpus in phases:
            with load(cpus):
                for trial in range(1, 31):
                    for n, d in rng.sample(cases, len(cases)):
                        # Share warmed networks and CPU affinities across both methods.
                        for mode in rng.sample(["auto", "feedback"], 2):
                            run = engine.run if mode == "feedback" else super(FeedbackInference, engine).run
                            start = perf_counter_ns()
                            scores, count = run(inputs[n], d)
                            ms = (perf_counter_ns()-start)/1e6
                            ref = refs[n, d]
                            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                            if scores.argmax() != ref.argmax():
                                raise AssertionError("Best node changed")
                            writer.writerow(dict(phase=phase, trial=trial, nodes=n, steps=d,
                                                 mode=mode, workers=count, ms=ms,
                                                 max_error=np.max(abs(scores-ref)),
                                                 **(engine.last if mode == "feedback" else {})))
                    out.flush()
                print(phase, flush=True)


if __name__ == "__main__":
    main()
