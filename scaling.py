"""Randomized paired trials, followed by a Linux CPU placement experiment."""
import parallel_test as test
import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def throttled():
    path = Path("/sys/fs/cgroup/cpu.stat")
    return int(dict(line.split() for line in path.read_text().splitlines())["nr_throttled"])


def initialize(barrier, cpus):
    if cpus is not None:
        os.sched_setaffinity(0, {cpus.get(timeout=10)})
    test.initialize(barrier)


def run(filename, configs, sizes, repeats, *, by_size=None, seed=1729):
    ctx = test.mp.get_context("spawn")
    rng = random.Random(seed)
    with ExitStack() as stack:
        pools = {}
        for name, (n, placement) in configs.items():
            queue = None
            if placement:
                queue = ctx.Queue()
                for cpu in placement:
                    queue.put(cpu)
            pools[name] = stack.enter_context(ProcessPoolExecutor(
                n, mp_context=ctx, initializer=initialize, initargs=(ctx.Barrier(n), queue)))
            test.measure(pools[name], n, test.frontier(10))
        inputs = {size: test.frontier((size - 1).bit_length())[:size] for size in sizes}
        baseline = next(name for name, (n, _) in configs.items() if n == 1)
        expected = {size: test.measure(pools[baseline], 1, ids)[0] for size, ids in inputs.items()}
        out = stack.enter_context(open(filename, "w", newline=""))
        writer = None
        names = list(configs)
        for trial in range(1, repeats + 1):
            rng.shuffle(sizes)
            for size in sizes:
                ids = inputs[size]
                if by_size is not None:
                    names = list(by_size[size])
                rng.shuffle(names)
                for pos, name in enumerate(names):
                    n, placement = configs[name]
                    before = throttled()
                    scores, stats = test.measure(pools[name], n, ids)
                    delta = throttled() - before
                    if placement:
                        masks = [os.sched_getaffinity(int(pid)) for pid in stats["pids"].split()]
                        if any(len(mask) != 1 for mask in masks) or set.union(*masks) != set(placement):
                            raise AssertionError(f"Unexpected affinity: {masks}")
                        if by_size is not None:
                            stats["cpus"] = " ".join(str(next(iter(mask))) for mask in masks)
                    ref = expected[size]
                    np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                    if scores.argmax() != ref.argmax():
                        raise AssertionError("Different best node")
                    row = dict(nodes=size, config=name, networks=n, trial=trial,
                               order=pos + 1, throttled=delta, best=ids[scores.argmax()],
                               max_error=np.max(abs(scores - ref)), **stats)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            out.flush()
            if trial % 5 == 0:
                print(filename, trial, flush=True)


if __name__ == "__main__":
    run("scaling.csv", {str(i): (i, None) for i in range(1, 6)},
        [2047, 2048, 8192, 32768], 40)
    # On this host CPUs 0/1 and 2/3 share L2, CPU 4 has its own L2.
    run("placement.csv", {"1": (1, [0]), "2shared": (2, [0, 1]),
                          "2spread": (2, [0, 2]), "3spread": (3, [0, 2, 4]),
                          "4paired": (4, [0, 1, 2, 3]), "4spread": (4, [0, 1, 2, 4])},
        [2048, 32768], 20)
    run("comparison.csv", {"1": (1, None), "3auto": (3, None),
                           "3spread": (3, [0, 2, 4]), "5auto": (5, None)},
        [2047, 2048, 8192, 32768], 24)
