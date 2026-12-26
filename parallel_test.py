"""CPU inference on a binary search frontier. Run as a standalone script."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
from contextlib import ExitStack
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

BATCH = 128
DEPTHS = (11, 13, 15)
REPEATS = 6


def frontier(depth):
    nodes = np.array([1])
    for _ in range(depth):
        nodes = (nodes[:, None] * 2 + np.arange(2)).ravel()
    return nodes


def make_network():
    rng = np.random.default_rng(42)

    def weights(n, m):
        return rng.standard_normal((n, m), dtype=np.float32) / np.float32(n**0.5)

    a, b, c = weights(16, 512), weights(512, 512), weights(512, 1)

    def predict(x, steps=1):
        hidden = np.maximum(x @ a, 0)
        for _ in range(steps):
            hidden = np.maximum(hidden @ b, 0)
        return (hidden @ c).ravel()

    return predict


def initialize(barrier):
    global start, predict
    start = barrier
    predict = make_network()
    predict(np.zeros((BATCH, 16), dtype=np.float32))


def evaluate(ids):
    x = ((ids[:, None] >> np.arange(16)) & 1).astype(np.float32)
    batches = [x[i:i + BATCH] for i in range(0, len(x), BATCH)]
    scores = np.empty(len(ids), dtype=np.float32)
    intervals = []
    start.wait(timeout=30)
    cpu = process_time_ns()
    offset = 0
    for batch in batches:
        before = perf_counter_ns()
        values = predict(batch)
        intervals.append((before, perf_counter_ns()))
        scores[offset:offset + len(batch)] = values
        offset += len(batch)
    return os.getpid(), ids, scores, intervals, process_time_ns() - cpu


def measure(pool, count, ids):
    begin = perf_counter_ns()
    parts = list(pool.map(evaluate, np.array_split(ids, count), timeout=60))
    elapsed = perf_counter_ns() - begin
    pids, chunks, scores, spans, cpu = zip(*parts)
    if len(set(pids)) != count or any(not len(chunk) for chunk in chunks):
        raise AssertionError("Missing inference worker")
    np.testing.assert_array_equal(np.concatenate(chunks), ids)
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all():
        raise AssertionError("Invalid scores")

    events = []
    for worker in spans:
        for lo, hi in worker:
            events.extend([(lo, 1), (hi, -1)])
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    window = max(s[-1][1] for s in spans) - min(s[0][0] for s in spans)
    return scores, dict(ms=elapsed / 1e6, peak=peak, cpu_ratio=sum(cpu) / window,
                        inference_ms=window / 1e6, cpu_ms=sum(cpu) / 1e6,
                        outside_ms=(elapsed - window) / 1e6,
                        finish_gap_ms=(max(s[-1][1] for s in spans) -
                                       min(s[-1][1] for s in spans)) / 1e6,
                        pids=" ".join(map(str, pids)),
                        loads=" ".join(str(len(chunk)) for chunk in chunks))


def main():
    ctx = mp.get_context("spawn")
    reference = {}
    baseline = {}
    rows = []
    counts = (1, 2, 4)
    with ExitStack() as stack:
        pools = {}
        for count in counts:
            pool = stack.enter_context(ProcessPoolExecutor(
                count, mp_context=ctx, initializer=initialize, initargs=(ctx.Barrier(count),)
            ))
            pools[count] = pool
            measure(pool, count, frontier(10))
        for ids in [frontier(11)[:-1], *map(frontier, DEPTHS)]:
            size = len(ids)
            groups = {count: [] for count in counts}
            for trial in range(REPEATS):
                shift = trial % len(counts)
                for count in counts[shift:] + counts[:shift]:
                    pool = pools[count]
                    scores, stats = measure(pool, count, ids)
                    expected = reference.setdefault(size, scores)
                    np.testing.assert_allclose(scores, expected, atol=1e-6, rtol=1e-5)
                    best = ids[scores.argmax()]
                    if best != ids[expected.argmax()]:
                        raise AssertionError("Different best node")
                    row = dict(nodes=len(ids), networks=count, trial=trial + 1,
                               best=best, max_error=np.max(abs(scores - expected)), **stats)
                    groups[count].append(row)
                    rows.append(row)
            for count, trials in groups.items():
                ms = median(t["ms"] for t in trials)
                speedup = baseline.setdefault(size, ms) / ms
                peak = max(t["peak"] for t in trials)
                ratio = median(t["cpu_ratio"] for t in trials)
                print(f"{len(ids):5} {count} {ms:7.2f} ms {speedup:.2f}x "
                      f"peak={peak} CPU={ratio:.2f}", flush=True)
                if peak != count:
                    raise AssertionError("Full inference overlap never observed")
    with open("results.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
