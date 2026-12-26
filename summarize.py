"""Summarize median latency and paired differences within randomized rounds."""
import csv
from collections import defaultdict
from statistics import median

import numpy as np


def analyze(filename):
    rng = np.random.default_rng(42)
    groups = defaultdict(lambda: defaultdict(list))
    with open(filename) as f:
        for row in csv.DictReader(f):
            groups[int(row["nodes"])][row["config"]].append(row)
    for size, configs in sorted(groups.items()):
        times = {}
        print(size, "config median p90 inference outside cpu_ms cpu_ratio gap throttled peak_misses")
        for name, rows in sorted(configs.items()):
            assert [int(r["trial"]) for r in rows] == list(range(1, len(rows) + 1))
            times[name] = t = np.array([float(r["ms"]) for r in rows])
            metrics = [median(float(r[k]) for r in rows) for k in
                       ("inference_ms", "outside_ms", "cpu_ms", "cpu_ratio", "finish_gap_ms")]
            print(name, *(round(x, 2) for x in [median(t), np.percentile(t, 90), *metrics]),
                  sum(int(r["throttled"]) > 0 for r in rows),
                  sum(r["networks"] != r["peak"] for r in rows))
        ranking = sorted(times, key=lambda name: median(times[name]))
        pairs = [(ranking[0], name) for name in ranking[1:]]
        if "2" in times:
            pairs.append(("2", "4"))
        elif "2spread" in times:
            pairs.extend([("2spread", "2shared"), ("4spread", "4paired")])
        for a, b in pairs:
            diff = times[b] - times[a]
            resampled = rng.choice(diff, (10000, len(diff)))
            ci = np.percentile(np.median(resampled, axis=1), [2.5, 97.5])
            print(f"{b} minus {a}: {median(diff):.2f} [{ci[0]:.2f}, {ci[1]:.2f}] "
                  f"{a} wins {sum(diff > 0)}/{len(diff)}")


if __name__ == "__main__":
    for file in ("scaling.csv", "placement.csv", "comparison.csv"):
        analyze(file)
