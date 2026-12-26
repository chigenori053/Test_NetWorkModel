"""Hold transport, CPUs and batch size constant. Vary only work assignment."""
import csv
import random
from time import perf_counter_ns

import adaptive
from adaptive import BATCH, Policy, np
from feedback_bench import load
from parallel_test import frontier
from workshare import WorkSharingInference, consume
from workshare_bench import counters


def striped(first, size, steps, count):
    # Static round robin with the same input/output buffers and per-batch scoring.
    start = perf_counter_ns()
    source, dest, _ = adaptive.shared_state
    ids = np.frombuffer(source, dtype=np.int64, count=size)
    scores = np.frombuffer(dest, dtype=np.float32, count=size)
    rows = 0
    for offset in range(first, size, count*BATCH):
        end = min(offset+BATCH, size)
        scores[offset:end] = adaptive.score(ids[offset:end], steps)
        rows += end-offset
    return rows, 0, start, perf_counter_ns()


def main():
    rng = random.Random(121)
    ids = frontier(13)
    with WorkSharingInference(Policy.load("calibration.csv")) as engine, open(
            "workshare_control.csv", "w", newline="") as out:
        ref, _ = engine.run(ids, 1, 1)
        src, dst, cursor = engine.worker_state
        assert engine.cpus[:3] == (0, 2, 4)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("load trial mode ms gap_ms hits throttled_us usage_us chunks".split())
        for cpus in [(), (1, 3), (0, 1, 3), (0, 1, 2, 3, 4)]:
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            with load(cpus):
                for trial, rev in enumerate(rng.sample([0, 1]*10, 20), 1):
                    for mode in sorted(["striped", "shared"], reverse=bool(rev)):
                        before = counters()
                        start = perf_counter_ns()
                        np.frombuffer(src, dtype=np.int64, count=len(ids))[:] = ids
                        cursor.value = BATCH*3
                        jobs = [pool.submit(consume, i*BATCH, len(ids), 1) if mode == "shared"
                                else pool.submit(striped, i*BATCH, len(ids), 1, 3)
                                for i, pool in enumerate(engine.pools[:3])]
                        counts, _, _, ends = zip(*(job.result(timeout=60) for job in jobs))
                        result = np.frombuffer(dst, dtype=np.float32, count=len(ids)).copy()
                        elapsed = (perf_counter_ns()-start)/1e6
                        _, hits, blocked, usage = [b-a for a, b in zip(before, counters())]
                        np.testing.assert_allclose(result, ref, atol=1e-6, rtol=1e-5)
                        assert sum(counts) == len(ids)
                        writer.writerow([label, trial, mode, elapsed, (max(ends)-min(ends))/1e6,
                                         hits, blocked, usage, " ".join(map(str, counts))])
            out.flush()


if __name__ == "__main__":
    main()
