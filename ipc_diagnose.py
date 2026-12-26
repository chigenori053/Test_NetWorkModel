"""Timestamp ProcessPool boundaries on Linux. All timestamps use CLOCK_MONOTONIC."""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

from adaptive import initialize, mp, np, score
from feedback_bench import load
from parallel_test import BATCH, frontier


def setup(cpu):
    global startup
    start = now()
    initialize(cpu)
    startup = (start, now())


def ready():
    score(np.arange(BATCH), 1)
    return os.getpid(), *startup, now()


def sched_wait(pid):
    return int(Path(f"/proc/{pid}/schedstat").read_text().split()[1])


def restore(stamp):
    return stamp, now()


class Stamp:
    def __reduce__(self):
        return restore, (now(),)


def probe(marker, ids, compute):
    entry = now()
    wait = sched_wait("self")
    start = now()
    result = score(ids, 1) if compute else np.zeros(len(ids), dtype=np.float32)
    return *marker, entry, wait, start, now(), result


def main():
    ctx = mp.get_context("spawn")
    ids = frontier(7)
    with open("ipc_cold.csv", "w", newline="") as cold, open("ipc_warm.csv", "w", newline="") as warm:
        c = csv.writer(cold, lineterminator="\n")
        w = csv.writer(warm, lineterminator="\n")
        c.writerow("trial cpu spawn_ms model_ms warm_ms ready_ms all_ready_ms".split())
        w.writerow("load trial compute enqueue_us transfer_us decode_us wait_us instrument_us score_us return_us total_us".split())
        for trial in range(5):
            with ExitStack() as stack:
                begin = now()
                pools = [stack.enter_context(ProcessPoolExecutor(
                    1, mp_context=ctx, initializer=setup, initargs=(cpu,))) for cpu in (0, 2, 4, 1, 3)]
                jobs = []
                for pool in pools:
                    sent = now()
                    jobs.append((sent, pool.submit(ready)))
                info = [(sent, *job.result(timeout=60)) for sent, job in jobs]
                end = now()
                for cpu, (sent, pid, entry, model, done) in zip((0, 2, 4, 1, 3), info):
                    c.writerow([trial, cpu, (entry-sent)/1e6, (model-entry)/1e6,
                                (done-model)/1e6, (done-sent)/1e6, (end-begin)/1e6])
                if trial != 4:
                    continue
                pid = info[0][1]
                for cpus in [(), (0, 1, 3), (2, 3, 4)]:
                    with load(cpus):
                        for i in range(80):
                            for compute in (i%2, 1-i%2):
                                before = sched_wait(pid)
                                sent = now()
                                a, b, entry, wait, start, done, result = pools[0].submit(
                                    probe, Stamp(), ids, compute).result(timeout=60)
                                end = now()
                                assert result.shape == ids.shape
                                w.writerow(["cpu"+"".join(map(str, cpus)) if cpus else "idle", i,
                                            compute, *[v/1e3 for v in (a-sent, b-a, entry-b, wait-before,
                                                                       start-entry, done-start, end-done, end-sent)]])


if __name__ == "__main__":
    main()
