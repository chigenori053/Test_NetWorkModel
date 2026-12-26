"""Audit pairs, reported worker loads and actual claim sizes."""
from collections import Counter, defaultdict
from statistics import median

from load_matrix import CASES, PATTERNS, np
from overhead_summary import read, summary
from workshare_summary import write


def report(label, scope, pairs):
    out = summary(pairs, label, scope, "fixed", "guided")
    for mode in ("fixed", "guided"):
        heavy = [p[mode] for p in pairs if p[mode]["gap_ms"]]
        gaps = [float(r["gap_ms"]) for r in heavy]
        out[mode+"_gap_median"] = round(median(gaps), 3)
        out[mode+"_gap_p90"] = round(np.percentile(gaps, 90), 3)
        out[mode+"_limited"] = sum(int(r["hits"]) > 0 for r in heavy)
        out[mode+"_claims"] = sum(int(r["claims"]) for r in heavy)
    return out


def analyze(path, patterns, repeats):
    rows = read(path)
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in patterns]
    pairs = defaultdict(dict)
    orders = Counter()
    distribution = Counter()
    for r in rows:
        n, d, mode = int(r["nodes"]), int(r["steps"]), r["mode"]
        key = r["load"], n, d, int(r["trial"])
        assert mode not in pairs[key]
        pairs[key][mode] = r
        orders[key[:3], mode, r["position"]] += 1
        count = int(r["count"])
        assert len(set(r["assigned"].split())) == count
        if n == 128:
            assert r["reason"] == "light" and not r["widths"]
            continue
        totals = list(map(int, r["chunks"].split()))
        assert len(totals) == count and min(totals) > 0 and sum(totals) == n
        if mode == "fixed":
            r["claims"] = (n+127)//128
            continue
        widths = r["widths"].split("|")
        pressure = r["pressure"].split("|")
        assert len(widths) == len(pressure) == count
        r["claims"] = 0
        for sizes, levels, total in zip(widths, pressure, totals):
            chunks = list(map(int, sizes.split()))
            assert chunks[0] == 128 and sum(chunks) == total
            r["claims"] += len(chunks)
            for index, (width, p) in enumerate(zip(chunks, levels.split(), strict=True)):
                assert width in (32, 64, 128, 256, 512) and 0 <= float(p) <= 1
                # The first benchmark rounded pressure to five decimals.
                # A claim over 128 is possible only below the threshold.
                if not index:
                    band = "initial"
                elif float(p) < .20 or (p == "0.20000" and width > 128):
                    band = "low"
                else:
                    band = "high"
                distribution[n, d, band, width] += 1
    assert len(rows) == len(labels)*len(CASES)*repeats*2
    for label in labels:
        for n, d in CASES:
            for i in range(1, repeats+1):
                pair = pairs[label, n, d, i]
                assert pair["fixed"]["position"] != pair["guided"]["position"]
            for mode in ("fixed", "guided"):
                for pos in ("1", "2"):
                    assert orders[(label, n, d), mode, pos] == repeats//2
    heavy = [p for k, p in pairs.items() if k[1] != 128]
    output = [report("all", "heavy", heavy), report("all", "mixed", list(pairs.values()))]
    for label in labels:
        output.append(report(label, "heavy", [p for p in heavy if p["fixed"]["load"] == label]))
    for n, d in CASES[1:]:
        output.append(report("all", f"{n}x{d}", [p for k, p in pairs.items() if k[1:3] == (n, d)]))
    for k in range(1, 6):
        subset = [p for p in heavy if p["fixed"]["load"].startswith("cpu")
                  and len(p["fixed"]["load"]) == 3+k]
        if subset:
            output.append(report(f"busy_{k}", "heavy", subset))
    same = [p for p in heavy if p["fixed"]["assigned"] == p["guided"]["assigned"]]
    if same:
        output.append(report("all", "same_cpu", same))
    write(path+"_summary", output)
    write(path+"_widths", [dict(nodes=n, steps=d, pressure=band, width=w, claims=v)
                           for (n, d, band, w), v in sorted(distribution.items())])
    print(path, len(rows), max(float(r["max_error"]) for r in rows))


if __name__ == "__main__":
    analyze("chunk_matrix", PATTERNS, 8)
    analyze("chunk013", [(0, 1, 3)], 40)
