"""Task-boundary feedback for a sequential stream of inference requests."""
import os
from collections import deque
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from adaptive import Inference, np, score


def capacity(cpus):
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    return min(len(cpus), float("inf") if quota == "max" else int(quota) / int(period))


def usage_ns():
    with open("/sys/fs/cgroup/cpu.stat") as f:
        for line in f:
            if line.startswith("usage_usec "):
                return int(line.split()[1]) * 1000
    raise RuntimeError("Missing cgroup v2 CPU accounting")


TICK_NS = 1e9 / os.sysconf("SC_CLK_TCK")


def busy_ns():
    result = {}
    with open("/proc/stat") as f:
        next(f)
        for line in f:
            if not line.startswith("cpu"):
                break
            label, *ticks = line.split()
            result[int(label[3:])] = sum(int(ticks[i]) for i in (0, 1, 2, 5, 6)) * TICK_NS
    return result


def timed_score(ids, steps):
    start = process_time_ns()
    values = score(ids, steps)
    return values, process_time_ns() - start


class Controller:
    def __init__(self, policy, cores):
        self.policy = policy
        self.cores = cores
        self.external = 0.
        self.busy = dict.fromkeys(policy.cpus, 0.)
        self.avoided = set()
        self.limit = len(policy.cpus)
        self.pressure = False
        # Bound history even for streams with many distinct input sizes.
        self.history = lru_cache(maxsize=128)(self._state)

    @staticmethod
    def _state(size, steps, limit, base):
        return {"current": base, "calls": 0, "samples": {}, "probe": 0}

    def placement(self, count):
        return sorted(self.policy.cpus, key=lambda c: (c in self.avoided,
                      self.busy[c] if c in self.avoided else 0.))[:count]

    def update_busy(self, before, after, own, elapsed):
        if elapsed >= TICK_NS:
            for cpu in self.busy:
                ratio = (after[cpu] - before[cpu] - own.get(cpu, 0)) / elapsed
                self.busy[cpu] = .55*self.busy[cpu] + .45*min(1., max(0., ratio))
                if self.busy[cpu] > .38:
                    self.avoided.add(cpu)
                elif self.busy[cpu] < .22:
                    self.avoided.discard(cpu)
        if self.external < .35:
            self.avoided.clear()

    def choose(self, size, steps):
        base = min(self.policy.choose(size, steps), self.limit)
        state = self.history(size, steps, self.limit, base)
        current = state["current"]
        samples = state["samples"]
        # A CPU quota is a time budget. A burst above the estimate may finish sooner.
        ceiling = min(size, len(self.policy.cpus), self.limit + 1)
        neighbors = [n for n in (current+1, current-1) if 1 <= n <= ceiling]
        if not neighbors or len(samples.get(current, [])) < 3:
            return current, "initial"
        # Try a neighbor periodically. A single fast sample cannot change the default.
        if self.pressure and current == self.limit and current < ceiling:
            higher = current + 1
            if len(samples.get(higher, [])) < 2 and median(samples[current]) >= 5:
                return higher, "probe"
        if median(samples[current]) >= 5 and state["calls"] % 12 == 0:
            n = neighbors[state["probe"] % len(neighbors)]
            state["probe"] += 1
            return n, "probe"
        return current, "recent"

    def record(self, size, steps, workers, ms, external):
        base = min(self.policy.choose(size, steps), self.limit)
        state = self.history(size, steps, self.limit, base)
        state["calls"] += 1
        samples = state["samples"]
        samples.setdefault(workers, deque(maxlen=5)).append(ms)
        current = state["current"]
        if len(samples.get(current, [])) >= 3:
            candidates = [n for n in samples if abs(n-current) <= 1 and len(samples[n]) >= 2]
            best = min(candidates, key=lambda n: median(samples[n]))
            if median(samples[best]) < 0.92 * median(samples[current]):
                state["current"] = best
                state["probe"] = 0
                samples.clear()
        self.external = .6 * self.external + .4 * max(0., min(self.cores, external))
        # Keep the original choices (including short bursts) at low background load.
        if self.external < .35:
            self.pressure = False
            self.limit = len(self.policy.cpus)
        elif self.external > .65:
            if not self.pressure:
                self.history.cache_clear()
            self.pressure = True
            available = self.cores - self.external
            if abs(available - self.limit) > .75:
                self.limit = min(len(self.policy.cpus), max(1, round(available)))


class FeedbackInference(Inference):
    def __init__(self, policy):
        super().__init__(policy.cpus, policy)
        self.controller = Controller(policy, capacity(self.cpus))
        self.last = {}

    def run(self, ids, steps=1, workers=None):
        if workers is not None:
            self.last = {}
            return super().run(ids, steps, workers)
        if steps < 1 or ids.ndim != 1 or not len(ids):
            raise ValueError("Expected a nonempty vector and positive steps")
        ctl = self.controller
        limit = ctl.limit
        start = perf_counter_ns()
        parent = process_time_ns()
        before = usage_ns()
        busy = busy_ns() if ctl.external > .35 else None
        count, reason = ctl.choose(len(ids), steps)
        cpus = ctl.placement(count)
        jobs = [self.pools[self.cpus.index(cpu)].submit(timed_score, part, steps)
                for cpu, part in zip(cpus, np.array_split(ids, count))]
        parts, cpu = zip(*(job.result(timeout=60) for job in jobs))
        values = np.concatenate(parts)
        used = usage_ns() - before
        own = sum(cpu) + (process_time_ns() - parent)
        elapsed = perf_counter_ns() - start
        ctl.record(len(ids), steps, count, elapsed / 1e6, (used-own)/elapsed)
        if busy is not None:
            ctl.update_busy(busy, busy_ns(), dict(zip(cpus, cpu)), elapsed)
        self.last = dict(assigned=" ".join(map(str, cpus)), cpu_pct=100*used/elapsed/ctl.cores, external_cores=ctl.external,
                         limit=limit, next_limit=ctl.limit, reason=reason)
        return values, count
