"""Audit paired measurements. Keep task-level throttle counters separate from wall time."""
import csv
from collections import Counter, defaultdict
from statistics import median

from overhead_summary import read, summary
from load_matrix import CASES, PATTERNS, np


def write(name, rows):
    with open(name+".csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(label, scope, pairs, old):
    out = summary(pairs, label, scope, old, "shared")
    for mode in (old, "shared"):
        rows = [p[mode] for p in pairs if p[mode]["gap_ms"] != ""]
        gaps = [float(r["gap_ms"]) for r in rows]
        out[mode+"_gap_median"] = round(median(gaps), 3)
        out[mode+"_gap_p90"] = round(np.percentile(gaps, 90), 3)
        out[mode+"_limited"] = sum(int(r["hits"]) > 0 for r in rows)
        out[mode+"_blocked_ms"] = round(sum(int(r["throttled_us"]) for r in rows)/1000, 3)
    return out


def analyze(path, patterns, repeats):
    rows = read(path)
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in patterns]
    groups = defaultdict(dict)
    order = Counter()
    for r in rows:
        key = r["load"], int(r["nodes"]), int(r["steps"]), int(r["trial"])
        mode = r["mode"]
        assert mode not in groups[key]
        groups[key][mode] = r
        order[key[:3], mode, r["position"]] += 1
        assert len(set(r["assigned"].split())) == int(r["count"])
        if key[1] != 128:
            starts = list(map(float, r["start_ms"].split()))
            ends = list(map(float, r["finish_ms"].split()))
            chunks = list(map(int, r["chunks"].split()))
            assert len(starts) == len(ends) == len(chunks) == int(r["count"])
            assert all(0 <= a < b <= float(r["ms"]) for a, b in zip(starts, ends))
            assert min(chunks) > 0 and sum(chunks) == key[1]
    assert len(rows) == len(labels)*len(CASES)*repeats*2
    for label in labels:
        for n, d in CASES:
            for i in range(1, repeats+1):
                pair = groups[label, n, d, i]
                assert pair["current"]["position"] != pair["shared"]["position"]
            for mode in ("current", "shared"):
                for pos in ("1", "2"):
                    assert order[(label, n, d), mode, pos] == repeats//2
    heavy = [p for k, p in groups.items() if k[1] != 128]
    output = [metrics("all", "heavy", heavy, "current"),
              metrics("all", "mixed", list(groups.values()), "current")]
    for name in labels:
        output.append(metrics(name, "heavy", [p for p in heavy if p["current"]["load"] == name], "current"))
    for n, d in CASES[1:]:
        subset = [p for k, p in groups.items() if k[1:3] == (n, d)]
        output.append(metrics("all", f"{n}x{d}", subset, "current"))
    for k in range(1, 6):
        subset = [p for p in heavy if p["current"]["load"].startswith("cpu")
                  and len(p["current"]["load"]) == k+3]
        if subset:
            output.append(metrics(f"busy_{k}", "heavy", subset, "current"))
    same = [p for p in heavy if p["current"]["assigned"] == p["shared"]["assigned"]]
    if same:
        output.append(metrics("all", "same_cpu", same, "current"))
    write(path+"_summary", output)
    print(path, len(rows), max(float(r["max_error"]) for r in rows))
    return heavy


def association(heavy):
    # Within one CPU load and input size, compare observations with the same worker mask.
    output = []
    for mode in ("current", "shared"):
        strata = defaultdict(list)
        for pair in heavy:
            r = pair[mode]
            strata[r["load"], r["nodes"], r["steps"], r["assigned"]].append(r)
        for factor in ("throttle", "gap"):
            for key, rows in strata.items():
                if factor == "throttle":
                    flags = [int(r["hits"]) > 0 for r in rows]
                else:
                    # Contrast larger versus smaller finish gaps in the same stratum.
                    midpoint = median(float(r["gap_ms"]) for r in rows)
                    flags = [float(r["gap_ms"]) > midpoint for r in rows]
                sets = [[float(r["ms"]) for r, flag in zip(rows, flags) if flag == b] for b in (0, 1)]
                if min(map(len, sets)) < 2:
                    continue
                low, high = map(median, sets)
                output.append(dict(mode=mode, factor=factor, load=key[0], nodes=key[1], steps=key[2],
                                   assigned=key[3], n_low=len(sets[0]), n_high=len(sets[1]),
                                   low_ms=low, high_ms=high, delta_pct=100*(high/low-1)))
            deltas = [r["delta_pct"] for r in output if r["mode"] == mode and r["factor"] == factor]
            print(mode, factor, len(deltas), "slower", sum(d>0 for d in deltas),
                  "median %", round(median(deltas), 2) if deltas else "NA")
    write("workshare_association", output)


def control():
    groups = defaultdict(dict)
    for r in read("workshare_control"):
        groups[r["load"], r["trial"]][r["mode"]] = r
    assert len(groups) == 80
    write("workshare_control_summary", [metrics(label, "8192x1",
          [p for k, p in groups.items() if k[0] == label], "striped")
          for label in ("idle", "cpu13", "cpu013", "cpu01234")])


if __name__ == "__main__":
    association(analyze("workshare_matrix", PATTERNS, 8))
    analyze("workshare013", [(0, 1, 3)], 40)
    control()
