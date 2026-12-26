"""CPU pressure and per-worker service-time feedback for pinned inference."""
from collections import defaultdict
from time import perf_counter_ns

from feedback import FeedbackInference, TICK_NS, timed_score
from adaptive import Inference, np


def occupied():
    # Steal is unavailable execution time, not guest CPU usage.
    with open("/proc/stat") as f:
        next(f)
        result = {}
        for line in f:
            if not line.startswith("cpu"):
                break
            name, *ticks = line.split()
            result[int(name[3:])] = sum(int(ticks[i]) for i in (0, 1, 2, 5, 6, 7)) * TICK_NS
    return result


def measured(ids, steps):
    start = perf_counter_ns()
    scores, cpu = timed_score(ids, steps)
    return scores, cpu, start, perf_counter_ns()


def measure_part(ids, steps):
    scores, cpu, start, end = measured(ids, steps)
    return scores, cpu, end-start


class Balancer:
    def __init__(self, policy):
        self.policy = policy
        self.pressure = dict.fromkeys(policy.cpus, 0.)
        self.busy = set()
        self.speed = defaultdict(dict)

    def select(self, size, steps):
        base = self.policy.choose(size, steps)
        free = [c for c in self.policy.cpus if c not in self.busy]
        # One uncontended core rarely compensates for losing all parallelism.
        if len(free) >= 2:
            base = min(base, len(free))
        order = free + [c for c in self.policy.cpus if c in self.busy]
        return tuple(order[:base])

    def split(self, ids, cpus):
        rates = self.speed.get(cpus)
        if not rates or len(ids) < 512 * len(cpus):
            return np.array_split(ids, len(cpus))
        weights = np.array([rates[c] for c in cpus])
        edges = np.rint(len(ids) * np.cumsum(weights)[:-1] / weights.sum()).astype(int)
        return np.split(ids, edges)

    def update(self, before, after, elapsed, cpus, parts, times, durations):
        if elapsed < TICK_NS:
            return
        own = dict(zip(cpus, times))
        for c in self.policy.cpus:
            value = (after[c]-before[c]-own.get(c, 0))/elapsed
            self.pressure[c] = .55*self.pressure[c]+.45*min(1., max(0., value))
            if self.pressure[c] > .55:
                self.busy.add(c)
            elif self.pressure[c] < .30:
                self.busy.discard(c)
        if min(map(len, parts)) >= 256:
            # Normalize within the request so changes in model depth cancel out.
            rates = [len(p)/max(t, 1) for p, t in zip(parts, durations)]
            avg = sum(rates)/len(rates)
            recent = self.speed[cpus]
            for c, rate in zip(cpus, rates):
                recent[c] = .55*recent.get(c, 1.) + .45*min(1.6, max(.4, rate/avg))


class BalancedInference(FeedbackInference):
    def __init__(self, policy):
        super().__init__(policy)
        self.balance = Balancer(policy)

    def _evaluate(self, ids, steps, cpus):
        parts = self.balance.split(ids, cpus)
        jobs = [self.pools[self.cpus.index(c)].submit(measured, part, steps)
                for c, part in zip(cpus, parts)]
        values, times, starts, ends = zip(*(job.result(timeout=60) for job in jobs))
        self.worker_times = (starts, ends)
        return np.concatenate(values), parts, times, [b-a for a, b in zip(starts, ends)]

    def run(self, ids, steps=1, workers=None):
        if workers is not None:
            self.last = {}
            return Inference.run(self, ids, steps, workers)
        if steps < 1 or ids.ndim != 1 or not len(ids):
            raise ValueError("Expected a nonempty vector and positive steps")
        cpus = self.balance.select(len(ids), steps)
        start = perf_counter_ns()
        before = occupied()
        scores, parts, times, durations = self._evaluate(ids, steps, cpus)
        after = occupied()
        self.balance.update(before, after, perf_counter_ns()-start, cpus, parts, times, durations)
        self.last = dict(assigned=" ".join(map(str, cpus)),
                         chunks=" ".join(str(len(p)) for p in parts),
                         detected=" ".join(map(str, sorted(self.balance.busy))))
        return scores, len(cpus)
