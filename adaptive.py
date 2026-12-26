"""Choose a worker count using locally measured latency by size and depth."""
import csv
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from math import log
from statistics import median

from parallel_test import BATCH, make_network, np


def initialize(cpu, worker_state=None):
    global predict, shared_state
    shared_state = worker_state
    os.sched_setaffinity(0, {cpu})
    predict = make_network()


def score(ids, steps):
    return score_with(predict, ids, steps)


def score_with(predict, ids, steps):
    x = ((ids[:, None] >> np.arange(16)) & 1).astype(np.float32)
    return np.concatenate([predict(x[i:i+BATCH], steps) for i in range(0, len(x), BATCH)])


class Policy:
    def __init__(self, cpus, samples):
        self.cpus = tuple(cpus)
        self.costs = {}
        for size, steps, count, ms in samples:
            self.costs.setdefault((size, steps), {}).setdefault(count, []).append(ms)
        self.choices = {}
        for key, timings in self.costs.items():
            if set(timings) != set(range(1, min(key[0], len(cpus)) + 1)):
                raise ValueError("Incomplete calibration")
            costs = {n: median(values) for n, values in timings.items()}
            # Prefer fewer active workers when timings are nearly tied.
            cutoff = min(costs.values()) * 1.05
            self.choices[key] = min(n for n, ms in costs.items() if ms <= cutoff)
        if not self.choices:
            raise ValueError("Empty calibration")

    @classmethod
    def load(cls, path):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        orders = {r["cpus"] for r in rows}
        if len(orders) != 1:
            raise ValueError("Expected one CPU order")
        return cls(tuple(map(int, orders.pop().split())),
                   ((int(r["nodes"]), int(r["steps"]), int(r["workers"]), float(r["ms"]))
                    for r in rows))

    def choose(self, size, steps):
        # Relative distance in size and cost per node, independent of units.
        key = min(self.choices, key=lambda k: log(size/k[0])**2 + log(steps/k[1])**2)
        return min(size, self.choices[key])


class Inference:
    """One resident network per CPU. Only selected workers receive a task."""
    def __init__(self, cpus, policy=None):
        self.cpus = tuple(cpus)
        self.policy = policy
        if not self.cpus or len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
            raise ValueError("Expected distinct available CPUs")
        if policy and policy.cpus != self.cpus:
            raise ValueError("Recalibrate for this CPU order")

    def __enter__(self):
        with ExitStack() as stack:
            self.pools = [stack.enter_context(ProcessPoolExecutor(
                1, mp_context=mp.get_context("spawn"), initializer=initialize, initargs=(cpu, getattr(self, "worker_state", None))
            )) for cpu in self.cpus]
            warm = [pool.submit(score, np.arange(BATCH), 1) for pool in self.pools]
            for job in warm:
                job.result(timeout=60)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        self.stack.close()

    def run(self, ids, steps=1, workers=None):
        if steps < 1 or ids.ndim != 1 or not len(ids):
            raise ValueError("Expected a nonempty vector and positive steps")
        if workers is None:
            if self.policy is None:
                raise ValueError("Provide a policy or specify workers")
            workers = self.policy.choose(len(ids), steps)
        if not 1 <= workers <= min(len(ids), len(self.cpus)):
            raise ValueError("Invalid worker count")
        return self._dispatch(ids, steps, self.pools[:workers]), workers

    @staticmethod
    def _dispatch(ids, steps, pools):
        jobs = [pool.submit(score, part, steps)
                for pool, part in zip(pools, np.array_split(ids, len(pools)))]
        return np.concatenate([job.result(timeout=60) for job in jobs])
