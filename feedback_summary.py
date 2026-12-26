"""Summarize paired latency including monitoring and probe overhead."""
import csv
from collections import Counter
from statistics import median

import numpy as np


def summarize(rows):
    by_mode = {mode: [r for r in rows if r["mode"] == mode] for mode in ("auto", "feedback")}
    a, b = by_mode.values()
    key = lambda r: (r["phase"], r["trial"], r["nodes"], r["steps"])
    if list(map(key, a)) != list(map(key, b)):
        raise ValueError("Mismatched pairs")
    times = [[float(r["ms"]) for r in group] for group in (a, b)]
    result = dict(pairs=len(a), wins=sum(x > y for x, y in zip(*times)))
    for mode, t in zip(by_mode, times):
        result[mode+"_total"] = round(sum(t), 3)
        result[mode+"_median"] = round(median(t), 3)
        result[mode+"_p90"] = round(np.percentile(t, 90), 3)
    result["saved_pct"] = round(100*(1-sum(times[1])/sum(times[0])), 2)
    for name in ("cpu_pct", "external_cores"):
        result[name] = round(median(float(r[name]) for r in b), 2)
    for mode, group in by_mode.items():
        counts = Counter(r["workers"] for r in group)
        result[mode+"_counts"] = " ".join(f"{n}x{counts[n]}" for n in sorted(counts))
    result["probes"] = sum(r["reason"] == "probe" for r in b)
    return result


def main():
    with open("feedback_results.csv") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1200:
        raise ValueError("Incomplete benchmark")
    output = [dict(phase="all", nodes="all", steps="all", **summarize(rows))]
    for phase in dict.fromkeys(r["phase"] for r in rows):
        group = [r for r in rows if r["phase"] == phase]
        output.append(dict(phase=phase, nodes="all", steps="all", **summarize(group)))
        for nodes, steps in sorted({(r["nodes"], r["steps"]) for r in group}):
            cases = [r for r in group if (r["nodes"], r["steps"]) == (nodes, steps)]
            output.append(dict(phase=phase, nodes=nodes, steps=steps, **summarize(cases)))
    with open("feedback_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
