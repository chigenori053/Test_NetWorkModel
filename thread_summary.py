"""Summarize paired sequences, CPU movement, and the starting-CPU experiment."""
import csv
from collections import Counter, defaultdict
from itertools import permutations, product
from statistics import median

from thread_bench import CASES, PATTERNS, np
from overhead_summary import read, summary


def write(path, rows):
    with open(path+"_summary.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def moved(r):
    return r["cpu_before"] != r["cpu_after"]


def analyze(path, patterns, repeats):
    rows = read(path)
    blocks = defaultdict(lambda: defaultdict(list))
    for r in rows:
        blocks[r["load"], r["trial"]][r["mode"]].append(r)
        assert len(set(r["assigned"].split())) == int(r["count"])
        assert min(int(r["cpu_before"]), int(r["cpu_after"])) >= 0
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in patterns]
    assert len(rows) == len(labels)*12*repeats*8
    expected = Counter({(order, pos): repeats for order in permutations(CASES[1:]) for pos in ("1","2")})
    for label in labels:
        for mode in ("direct", "thread"):
            orders = Counter()
            for i in range(1, 12*repeats+1):
                seq = blocks[label, str(i)][mode]
                assert [r["seq"] for r in seq] == list("0123")
                assert seq[0]["reason"] == "light" and seq[0]["count"] == "1"
                assert len(set(r["position"] for r in seq)) == 1
                orders[tuple((int(r["nodes"]), int(r["steps"])) for r in seq[1:]),
                       seq[0]["position"]] += 1
            assert orders == expected
    pairs = defaultdict(list)
    for block in blocks.values():
        for j, (d, t) in enumerate(zip(block["direct"], block["thread"], strict=True)):
            assert (d["nodes"], d["steps"]) == (t["nodes"], t["steps"])
            assert d["position"] != t["position"]
            pair = {"direct": d, "thread": t}
            pairs["mixed"].append(pair)
            pairs[("light", "first", "later", "later")[j]].append(pair)
            if j:
                pairs["heavy"].append(pair)
            if j == 1:
                prev = block["direct"][0]
                pairs["first_direct_moved" if moved(prev) else "first_direct_stayed"].append(pair)
                pairs["first_"+d["nodes"]+"x"+d["steps"]].append(pair)
                if (d["assigned"], d["chunks"]) == (t["assigned"], t["chunks"]):
                    pairs["first_same_split"].append(pair)
    output = []
    for label in ["all", *labels]:
        for name, group in pairs.items():
            items = group if label == "all" else [p for p in group if p["direct"]["load"] == label]
            if not items:
                continue
            result = summary(items, label, name, "direct", "thread")
            for mode in ("direct", "thread"):
                result[mode+"_moved"] = sum(moved(p[mode]) for p in items)
            output.append(result)
    write(path, output)
    print(path, len(rows), max(float(r["max_error"]) for r in rows))


def controls():
    rows = read("thread_control")
    assert len(rows) == 288
    output = []
    for label in ("idle", "cpu013", "cpu234"):
        for mode in ("direct", "thread"):
            for cpu in ("0", "2"):
                group = [r for r in rows if (r["load"], r["mode"], r["intended"]) == (label, mode, cpu)]
                assert Counter(r["position"] for r in group) == dict.fromkeys("1234", 6)
                output.append(dict(load=label, mode=mode, start=cpu, trials=len(group),
                                   correct_start=sum(r["before"] == cpu for r in group),
                                   moved=sum(r["before"] != r["after_light"] for r in group),
                                   light_median=round(median(float(r["light_ms"]) for r in group), 3),
                                   heavy_median=round(median(float(r["heavy_ms"]) for r in group), 3),
                                   heavy_mean=round(np.mean([float(r["heavy_ms"]) for r in group]), 3)))
    write("thread_control", output)


if __name__ == "__main__":
    analyze("thread_matrix", PATTERNS, 1)
    analyze("thread013", [(0, 1, 3)], 3)
    controls()
