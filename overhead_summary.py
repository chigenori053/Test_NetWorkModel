"""Audit matched trials and resample CPU placements, preserving paired times."""
import csv
from collections import Counter, defaultdict
from itertools import permutations
from statistics import median

from overhead_bench import CASES, PATTERNS, np


def read(path):
    with open(path+".csv") as f:
        return list(csv.DictReader(f))


def summary(pairs, name, scope, old="reuse", new="fast"):
    a, b = [[float(p[m]["ms"]) for p in pairs] for m in (old, new)]
    out = dict(load=name, scope=scope, pairs=len(pairs),
               old_ms=round(sum(a), 4), new_ms=round(sum(b), 4),
               saved_pct=round(100*(1-sum(b)/sum(a)), 2),
               old_median=round(median(a), 4), new_median=round(median(b), 4),
               old_p90=round(np.percentile(a, 90), 4), new_p90=round(np.percentile(b, 90), 4),
               wins=sum(y < x for x, y in zip(a, b)), low="", high="")
    if name == "all":
        clusters = defaultdict(lambda: np.zeros(2))
        for pair, x, y in zip(pairs, a, b):
            clusters[pair[old]["load"]] += [x, y]
        if len(clusters) > 1:
            data = np.array(list(clusters.values()))
            idx = np.random.default_rng(132).integers(len(data), size=(10000, len(data)))
            sums = data[idx].sum(axis=1)
            out["low"], out["high"] = np.round(np.percentile(
                100*(1-sums[:, 1]/sums[:, 0]), [2.5, 97.5]), 2)
    return out


def save(path, output):
    with open(path+"_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for r in output:
        if r["load"] == "all":
            print(r["scope"], r["pairs"], r["saved_pct"], r["low"], r["high"])


def paired(path, labels, rounds):
    rows = read(path)
    pairs = defaultdict(dict)
    counts = Counter()
    for r in rows:
        n, d = int(r["nodes"]), int(r["steps"])
        k = (r["load"], n, d, int(r["trial"]))
        pairs[k][r["mode"]] = r
        counts[k[:3], r["mode"], r["position"]] += 1
        assert len(set(r["assigned"].split())) == int(r["count"])
        if n*d <= 256:
            assert r["reason"] == "light" and not r["external"]
            assert r["redirected"] == str(int(r["assigned"] != "0"))
    assert len(rows) == 2*len(labels)*len(CASES)*rounds
    for label in labels:
        for n, d in CASES:
            for trial in range(1, rounds+1):
                p = pairs[label, n, d, trial]
                assert p["reuse"]["position"] != p["fast"]["position"]
                if n*d <= 256:
                    assert p["reuse"]["count"] == p["fast"]["count"] == "1"
            for m in ("reuse", "fast"):
                for pos in ("1", "2"):
                    assert counts[(label, n, d), m, pos] == rounds//2
    output = []
    for label in ["all", *labels]:
        group = [p for k, p in pairs.items() if label == "all" or k[0] == label]
        light = [p for p in group if p["reuse"]["reason"] == "light"]
        output.extend([summary(group, label, "mixed"), summary(light, label, "light")])
        for name, key in [("unchanged", "00"), ("redirected", "11"), ("different", None)]:
            subset = [p for p in light if (p["reuse"]["redirected"] + p["fast"]["redirected"]
                      == key if key else p["reuse"]["redirected"] != p["fast"]["redirected"])]
            if subset:
                output.append(summary(subset, label, name))
    print(path, max(float(r["max_error"]) for r in rows))
    save(path, output)


def historical():
    pairs = defaultdict(dict)
    for r in read("reuse_matrix"):
        if r["reason"] == "light":
            pairs[r["load"], r["trial"]][r["mode"]] = r
    same = [p for p in pairs.values() if p["reuse"]["redirected"] == "0"]
    print("previous", summary(same, "all", "unchanged", "gated", "reuse"))
    delta = sorted(float(p["reuse"]["ms"])-float(p["gated"]["ms"]) for p in same)
    print("delta median, total, min and max", median(delta), sum(delta), delta[0], delta[-1])


def fixed(labels):
    data = defaultdict(dict)
    for r in read("overhead_fixed"):
        data[r["load"], r["trial"]][r["mode"]] = r
    output = []
    for label in ["all", *labels]:
        pairs = [p for (k, _), p in data.items() if label == "all" or k == label]
        if label != "all":
            assert len(pairs) == 24
            assert Counter(tuple(p) for p in pairs) == Counter(
                {order: 4 for order in permutations(("gated", "reuse", "fast"))})
        for a, b in (("gated", "reuse"), ("reuse", "fast"), ("gated", "fast")):
            output.append(summary(pairs, label, a+"_to_"+b, a, b))
    save("overhead_fixed", output)


if __name__ == "__main__":
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in PATTERNS]
    historical()
    paired("overhead_matrix", labels, 8)
    paired("overhead013", ["cpu013"], 40)
    fixed(labels)
