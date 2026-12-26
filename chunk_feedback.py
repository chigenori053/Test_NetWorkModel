"""Online scheduling from completed requests only. Times are milliseconds."""
from collections import OrderedDict, deque
from pathlib import Path

MODES = ("fixed", "three", "five")
STAT = Path("/sys/fs/cgroup/cpu.stat")


def throttle_count():
    try:
        for line in STAT.read_text().splitlines():
            if line.startswith("nr_throttled "):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


class ChunkFeedback:
    def __init__(self, *, use_gap=True, use_quota=True, collect_quota=True):
        if use_quota and not collect_quota:
            raise ValueError("Quota feedback requires quota collection")
        self.collect_quota = collect_quota
        self.use_gap = use_gap
        self.use_quota = use_quota
        self.history = OrderedDict()

    def choose(self, key, initial):
        history = self.history.get(key, ())
        if not history:
            return initial, "initial"
        # Revisit stale alternatives even if the previous winner still looks good.
        last = {mode: i for i, (mode, *_) in enumerate(history)}
        for mode in MODES:
            if mode not in last:
                return mode, "probe"
        oldest = min(last, key=last.get)
        if len(history) - last[oldest] >= 9:
            return oldest, "refresh"

        current = history[-1][0]
        costs = {}
        for mode in MODES:
            samples = [r for r in history if r[0] == mode][-4:]
            # Weight recent observations and comparable CPU quota conditions.
            cost = total = 0.
            for i, (_, ms, gap, limited) in enumerate(reversed(samples)):
                weight = .7 ** i
                if limited is not None and history[-1][3] is not None and limited != history[-1][3]:
                    weight *= .5
                cost += weight * (ms + .25 * gap + (.03 * ms if limited else 0))
                total += weight
            costs[mode] = cost / total
        best = min(costs, key=costs.get)
        if costs[best] < .97 * costs[current]:
            return best, "switch"
        return current, "keep"

    def observe(self, key, mode, ms, gap, limited):
        if key not in self.history:
            if len(self.history) >= 128:
                self.history.popitem(last=False)
            self.history[key] = deque(maxlen=16)
        self.history.move_to_end(key)
        # Mask at ingestion so quota affects neither penalties nor similarity weights.
        if not self.use_gap:
            gap = 0
        if not self.use_quota:
            limited = None
        self.history[key].append((mode, ms, gap, limited))
