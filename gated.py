"""Suspend feedback on cheap tasks and periodically sample when idle."""
from functools import lru_cache
import os
from math import isfinite
from time import monotonic_ns, process_time_ns

from adaptive import Inference, score, score_with, make_network
from balanced import BalancedInference, Balancer
from feedback import TICK_NS, usage_ns


class Gate:
    def __init__(self, light_work=256, interval=3):
        if light_work < 0 or interval < 1:
            raise ValueError("Invalid gating thresholds")
        self.light_work = light_work
        self.interval = interval
        self.active = False
        self.quiet = 0
        self.remaining = 0

    def mode(self, nodes, steps):
        if nodes * steps <= self.light_work:
            return "light"
        if self.active:
            return "active"
        if self.remaining:
            self.remaining -= 1
            return "sleep"
        return "sample"

    def observe(self, external):
        if external >= .55:
            self.active = True
        self.quiet = self.quiet + 1 if external < .25 else 0
        if self.quiet >= 3:
            self.active = False
        self.remaining = 0 if self.active else self.interval - 1


class GatedBalancer(Balancer):
    def __init__(self, policy, gate):
        super().__init__(policy)
        self.gate = gate
        self.observed_ns = None

    def begin(self):
        self.parent = process_time_ns()
        self.used = usage_ns()

    def update(self, before, after, elapsed, cpus, parts, times, durations):
        used = usage_ns() - self.used
        own = sum(times) + (process_time_ns() - self.parent)
        self.external = max(0., (used-own)/elapsed)
        self.gate.observe(self.external)
        if not self.gate.active or self.external < .25:
            self.observed_ns = None
        elif elapsed >= TICK_NS:
            self.observed_ns = monotonic_ns()
        if not self.gate.active:
            self.pressure = dict.fromkeys(self.policy.cpus, 0.)
            self.busy.clear()
            self.speed.clear()
            return
        super().update(before, after, elapsed, cpus, parts, times, durations)
        # An almost fully occupied CPU need not wait for a second smoothed sample.
        if elapsed >= 30_000_000:
            own_by_cpu = dict(zip(cpus, times))
            for c in self.policy.cpus:
                other = (after[c]-before[c]-own_by_cpu.get(c, 0))/elapsed
                if other >= .85:
                    self.busy.add(c)
                elif other <= .10:
                    self.busy.discard(c)


class GatedInference(BalancedInference):
    def __init__(self, policy, *, light_work=256, interval=3, reuse_ms=0, local_light=False):
        super().__init__(policy)
        if not isfinite(reuse_ms) or reuse_ms < 0:
            raise ValueError("Expected a finite nonnegative cache lifetime")
        self.local_predict = make_network() if local_light else None
        self.reuse_ns = int(reuse_ms * 1_000_000)
        self._light_count = lru_cache(maxsize=128)(policy.choose)
        self._cpu_labels = tuple(map(str, self.cpus))
        self.gate = Gate(light_work, interval)
        self.balance = GatedBalancer(policy, self.gate)

    def light_cpus(self, count):
        # Reads never extend the lifetime. Preserve priority among equal candidates.
        default = self.cpus[:count]
        seen = self.balance.observed_ns
        if not self.reuse_ns or seen is None or not self.balance.busy:
            return default
        if count == 1 and self.cpus[0] not in self.balance.busy:
            return default
        if monotonic_ns() - seen >= self.reuse_ns:
            return default
        if count == 1:
            for c in self.cpus:
                if c not in self.balance.busy:
                    return (c,)
            return default
        return tuple(sorted(self.cpus, key=self.balance.busy.__contains__)[:count])

    def _single_light(self, index, ids, steps):
        if self.local_predict is None:
            return self.pools[index].submit(score, ids, steps).result(timeout=60)
        # On Linux pid 0 targets only the calling thread. Never widen its allowed mask.
        original = os.sched_getaffinity(0)
        cpu = self.cpus[index]
        if cpu not in original:
            return self.pools[index].submit(score, ids, steps).result(timeout=60)
        if len(original) == 1:
            return score_with(self.local_predict, ids, steps)
        os.sched_setaffinity(0, {cpu})
        try:
            return score_with(self.local_predict, ids, steps)
        finally:
            os.sched_setaffinity(0, original)

    def _sleep(self, ids, steps):
        return Inference.run(self, ids, steps)

    def run(self, ids, steps=1, workers=None):
        if workers is not None:
            return super().run(ids, steps, workers)
        if steps < 1 or ids.ndim != 1 or not len(ids):
            raise ValueError("Expected a nonempty vector and positive steps")
        mode = self.gate.mode(len(ids), steps)
        if mode == "light" and (self.reuse_ns or self.local_predict is not None):
            count = self._light_count(len(ids), steps)
            cpus = self.light_cpus(count)
            if count == 1:
                # No partitioning or reassembly for a single contiguous job.
                index = 0 if cpus[0] == self.cpus[0] else self.cpus.index(cpus[0])
                scores = self._single_light(index, ids, steps)
                self.last = dict(assigned=self._cpu_labels[index], redirected=int(index != 0))
            else:
                redirected = cpus != self.cpus[:count]
                pools = ([self.pools[self.cpus.index(c)] for c in cpus] if redirected
                         else self.pools[:count])
                scores = self._dispatch(ids, steps, pools)
                self.last = dict(assigned=" ".join(map(str, cpus)), redirected=int(redirected))
        elif mode in ("light", "sleep"):
            scores, count = (self._sleep(ids, steps) if mode == "sleep"
                             else Inference.run(self, ids, steps))
            self.last = dict(assigned=" ".join(map(str, self.cpus[:count])))
        else:
            self.balance.begin()
            scores, count = super().run(ids, steps)
            self.last["external"] = self.balance.external
        self.last.update(reason=mode, next_active=int(self.gate.active))
        return scores, count
