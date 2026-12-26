"""Verify matched trials and separate light-task latency from mixed totals."""
import csv
from collections import Counter, defaultdict
from statistics import median

from reuse_bench import CASES, PATTERNS, np


def metrics(label, scope, pairs):
    old, new = [[float(pair[mode]["ms"]) for pair in pairs] for mode in ("gated", "reuse")]
    return dict(load=label, scope=scope, pairs=len(pairs),
                redirected=sum(p["reuse"]["redirected"] == "1" for p in pairs),
                gated_total=round(sum(old), 4), reuse_total=round(sum(new), 4),
                saved_pct=round(100*(1-sum(new)/sum(old)), 2),
                gated_median=round(median(old), 4), reuse_median=round(median(new), 4),
                gated_p90=round(np.percentile(old, 90), 4), reuse_p90=round(np.percentile(new, 90), 4),
                wins=sum(b < a for a, b in zip(old, new)))


def summarize(path, labels, rounds):
    pairs = defaultdict(dict)
    positions = Counter()
    with open(path+".csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        label, mode = r["load"], r["mode"]
        n, d, trial = int(r["nodes"]), int(r["steps"]), int(r["trial"])
        key = label, n, d, trial
        assert mode not in pairs[key]
        pairs[key][mode] = r
        positions[label, n, d, mode, r["position"]] += 1
        assert int(r["count"]) == len(set(r["assigned"].split()))
        if n*d <= 256:
            assert r["reason"] == "light" and not r["external"]
    assert len(rows) == len(labels)*len(CASES)*rounds*2
    for label in labels:
        for n, d in CASES:
            for mode in ("gated", "reuse"):
                for pos in ("1", "2"):
                    assert positions[label, n, d, mode, pos] == rounds//2
            for trial in range(1, rounds+1):
                pair = pairs[label, n, d, trial]
                a, b = pair["gated"], pair["reuse"]
                assert a["position"] != b["position"]
                if n*d <= 256:
                    assert a["count"] == b["count"]
                    assert int(b["redirected"]) == int(a["assigned"] != b["assigned"])
    output = []
    for label in ["all", *labels]:
        group = [p for key, p in pairs.items() if label == "all" or key[0] == label]
        light = [p for p in group if p["reuse"]["reason"] == "light"]
        output.extend([metrics(label, "light", light), metrics(label, "mixed", group)])
    for name, selected in [
        ("changed", lambda r: r["redirected"] == "1"),
        ("unchanged", lambda r: r["redirected"] == "0"),
        ("cpu0_busy", lambda r: r["reason"] == "light" and "0" in r["load"]),
        ("cpu0_free", lambda r: r["reason"] == "light" and "0" not in r["load"])]:
        subset = [p for p in pairs.values() if selected(p["reuse"])]
        if subset:
            output.append(metrics(name, "light", subset))
    with open(path+"_summary.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(path, len(rows), max(float(r["max_error"]) for r in rows))


if __name__ == "__main__":
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in PATTERNS]
    summarize("reuse_matrix", labels, 8)
    summarize("reuse013", ["cpu013"], 40)
