"""Audit coverage and summarize the three-way crossover benchmark."""
import csv
from collections import Counter, defaultdict
from itertools import permutations
from statistics import median

from load_matrix import CASES, METHODS, PATTERNS, np


def metrics(rows, label, methods=tuple(METHODS)):
    grouped = {name: [float(r["ms"]) for r in rows if r["mode"] == name] for name in methods}
    out = dict(group=label, tasks=len(grouped["auto"]))
    for name, values in grouped.items():
        out[name+"_ms"] = round(sum(values), 3)
        out[name+"_p90"] = round(np.percentile(values, 90), 3)
    for name in methods[:-1]:
        out["saved_vs_"+name] = round(100*(1-sum(grouped[methods[-1]])/sum(grouped[name])), 2)
        out["wins_vs_"+name] = sum(a < b for a, b in zip(grouped[methods[-1]], grouped[name]))
    return out


def summarize(path, labels, rounds, methods=tuple(METHODS)):
    with open(path+".csv") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    orders = defaultdict(list)
    for row in rows:
        label = row["load"]
        key = (label, int(row["nodes"]), int(row["steps"]), int(row["trial"]))
        orders[key].append(row["mode"])
        groups[label].append(row)
        cpus = row["assigned"].split()
        assert len(set(cpus)) == len(cpus) == int(row["count"])
        if row["mode"] == "gated":
            assert (row["reason"] == "light") == (key[1] * key[2] <= 256)
            assert (row["reason"] in ("sample", "active")) == bool(row["external"])
        if row["mode"] == "balanced" or row["reason"] in ("sample", "active"):
            chunks = list(map(int, row["chunks"].split()))
            assert len(chunks) == len(cpus) and min(chunks) > 0 and sum(chunks) == key[1]
    assert set(groups) == set(labels)
    for label in labels:
        for n, d in CASES:
            runs = Counter(tuple(orders[label, n, d, i]) for i in range(1, rounds+1))
            assert runs == Counter({p: rounds//6 for p in permutations(methods)})
    assert len(rows) == len(labels)*rounds*len(CASES)*len(methods)
    output = [metrics(rows, "all", methods)]
    for label in labels:
        output.append(metrics(groups[label], label, methods))
    for n, d in CASES:
        output.append(metrics([r for r in rows if (int(r["nodes"]), int(r["steps"])) == (n,d)],
                              f"{n}x{d}", methods))
    if len(labels) == len(PATTERNS):
        for k in range(1, 6):
            output.append(metrics([r for r in rows if r["load"].startswith("cpu")
                                   and len(r["load"]) == 3+k], f"busy_{k}", methods))
    with open(path+"_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(path, len(rows), max(float(r["max_error"]) for r in rows))
    return output


def diagnosis():
    with open("diagnose01.csv") as f:
        rows = list(csv.DictReader(f))
    for cpus in sorted(set(r["cpus"] for r in rows)):
        times = [float(r["ms"]) for r in rows if r["cpus"] == cpus]
        print(cpus, len(times), round(median(times), 3))


if __name__ == "__main__":
    diagnosis()
    summarize("load_matrix", ["cpu"+"".join(map(str, p)) if p else "idle" for p in PATTERNS], 6)
    summarize("load01_retest", ["cpu01"], 30)
