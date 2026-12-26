"""Check execution order and report latency, imbalance and allocation counts."""
from collections import Counter, defaultdict
from itertools import permutations
from statistics import median

from load_matrix import CASES, PATTERNS
from overhead_summary import np, read, summary
from workshare_summary import write

MODES = ("fixed", "five", "three")


def audit(row, histogram):
    mode = row["mode"]
    n = int(row["nodes"])
    count = int(row["count"])
    cpus = row["assigned"].split()
    assert len(set(cpus)) == len(cpus) == count
    if n == 128:
        assert row["reason"] == "light" and not row["widths"]
        return
    chunks = list(map(int, row["chunks"].split()))
    starts = list(map(float, row["start_ms"].split()))
    ends = list(map(float, row["finish_ms"].split()))
    assert len(starts) == len(ends) == len(chunks) == count
    assert all(0 <= a <= b <= float(row["ms"]) for a, b in zip(starts, ends))
    assert abs(max(ends)-min(ends)-float(row["gap_ms"])) < 1e-6
    assert min(chunks) > 0 and sum(chunks) == n
    # Check the pre-registered routing independently of the runtime selector.
    effective = mode
    if mode == "auto":
        effective = "three" if (n, int(row["steps"])) == (2048, 1) else "fixed"
    if mode == "feedback":
        effective = row["selected"]
        assert effective in MODES
    if effective == "fixed":
        assert not row["widths"] and all(k % 128 == 0 for k in chunks)
        row["claims"] = n//128
        histogram[n, row["steps"], mode, 128] += row["claims"]
        return
    allowed = {128, 256, 512} if effective == "three" else {32, 64, 128, 256, 512}
    row["claims"] = 0
    for total, widths, pressure in zip(chunks, row["widths"].split("|"),
                                      row["pressure"].split("|"), strict=True):
        sizes = list(map(int, widths.split()))
        assert sizes[0] == 128 and sum(sizes) == total
        for width, level in zip(sizes, map(float, pressure.split()), strict=True):
            assert width in allowed and 0 <= level <= 1
            assert level < .20 or width <= 128
            histogram[n, row["steps"], mode, width] += 1
        row["claims"] += len(sizes)


def metrics(label, scope, groups, modes=MODES):
    out = dict(load=label, scope=scope, trials=len(groups))
    for mode in modes:
        rows = [g[mode] for g in groups]
        times = [float(r["ms"]) for r in rows]
        heavy = [r for r in rows if r["reason"] != "light"]
        gaps = [float(r["gap_ms"]) for r in heavy]
        out[mode+"_ms"] = round(sum(times), 3)
        out[mode+"_median"] = round(median(times), 3)
        out[mode+"_p90"] = round(np.percentile(times, 90), 3)
        out[mode+"_gap"] = round(median(gaps), 3) if gaps else ""
        out[mode+"_gap_p90"] = round(np.percentile(gaps, 90), 3) if gaps else ""
        out[mode+"_limited"] = sum(int(r["hits"]) > 0 for r in heavy)
        out[mode+"_claims"] = sum(r["claims"] for r in heavy)
    for old in modes[:-1]:
        paired = summary(groups, label, scope, old, modes[-1])
        for k in ("saved_pct", "wins", "low", "high"):
            out[k+"_vs_"+old] = paired[k]
    return out


def analyze(path, patterns, repeats, *, include_auto=False, include_feedback=False):
    include_auto = include_auto or include_feedback
    modes = MODES + ("auto",) if include_auto else MODES
    if include_feedback:
        modes += ("feedback",)

    def report(label, scope, groups):
        return metrics(label, scope, groups, modes)

    rows = read(path)
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in patterns]
    assert len(rows) == len(labels)*len(CASES)*len(modes)*repeats
    groups = defaultdict(dict)
    histogram = Counter()
    for row in rows:
        key = row["load"], int(row["nodes"]), int(row["steps"]), int(row["trial"])
        group = groups[key]
        assert row["mode"] not in group and len(group)+1 == int(row["position"])
        group[row["mode"]] = row
        audit(row, histogram)
    for label in labels:
        for n, d in CASES:
            order = Counter(tuple(groups[label, n, d, i]) for i in range(1, repeats+1))
            if include_auto:
                assert all(set(seq) == set(modes) and len(seq) == len(modes) for seq in order)
                for pos in range(len(modes)):
                    counts = Counter(seq[pos] for seq in order.elements())
                    assert counts == Counter({m: repeats//len(modes) for m in modes})
                pairs = Counter(pair for seq in order.elements() for pair in zip(seq, seq[1:]))
                assert pairs == Counter({pair: repeats//len(modes) for pair in permutations(modes, 2)})
            else:
                assert order == Counter({p: repeats//6 for p in permutations(MODES)})
    heavy = [g for k, g in groups.items() if k[1] != 128]
    output = [report("all", "heavy", heavy), report("all", "mixed", list(groups.values()))]
    for label in labels:
        output.append(report(label, "heavy", [g for g in heavy if g["fixed"]["load"] == label]))
    for n, d in (CASES if include_auto else CASES[1:]):
        output.append(report("all", f"{n}x{d}", [g for k, g in groups.items() if k[1:3] == (n,d)]))
    for size in range(1, 6):
        subset = [g for g in heavy if g["fixed"]["load"].startswith("cpu")
                  and len(g["fixed"]["load"]) == 3+size]
        if subset:
            output.append(report(f"busy_{size}", "heavy", subset))
    same = [g for g in heavy if len({r["assigned"] for r in g.values()}) == 1]
    if same:
        output.append(report("all", "same_cpu", same))
    write(path+"_summary", output)
    write(path+"_widths", [dict(nodes=n, steps=d, mode=mode, width=w, claims=v)
                            for (n,d,mode,w),v in sorted(histogram.items())])
    print(path, len(rows), "max error", max(float(r["max_error"]) for r in rows))


if __name__ == "__main__":
    analyze("three_matrix", PATTERNS, 12)
    analyze("three013", [(0, 1, 3)], 36)
