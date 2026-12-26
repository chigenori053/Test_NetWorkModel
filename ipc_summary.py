"""Summarize latency boundaries, validate balanced execution order and compare pairs."""
import csv
from collections import Counter, defaultdict
from statistics import median

from load_matrix import CASES, PATTERNS, np
from overhead_summary import read, save, summary


def diagnostics():
    cold = read("ipc_cold")
    assert len(cold) == 25
    print("cold ms", {k: round(median(float(r[k]) for r in cold), 3)
                      for k in cold[0] if k.endswith("_ms")})
    groups = defaultdict(list)
    for row in read("ipc_warm"):
        t = {k: float(v) for k, v in row.items() if k.endswith("_us")}
        t["request_us"] = t["enqueue_us"] + t["transfer_us"] + t["decode_us"]
        t["outside_us"] = t["request_us"] + t["return_us"]
        assert abs(t["outside_us"]+t["score_us"]+t["instrument_us"]-t["total_us"]) < .001
        groups[row["load"], row["compute"]].append(t)
    output = []
    for (label, compute), times in groups.items():
        assert len(times) == 80
        for k in times[0]:
            values = [t[k] for t in times]
            output.append(dict(load=label, compute=compute, phase=k, median_us=round(median(values), 3),
                               p90_us=round(np.percentile(values, 90), 3), mean_us=round(np.mean(values), 3)))
    with open("ipc_diagnosis_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def compare(path, labels, rounds):
    rows = read(path)
    pairs = defaultdict(dict)
    order = Counter()
    for r in rows:
        key = (r["load"], int(r["nodes"]), int(r["steps"]), int(r["trial"]))
        assert r["mode"] not in pairs[key]
        pairs[key][r["mode"]] = r
        order[key[:3], r["mode"], r["position"]] += 1
        assert len(set(r["assigned"].split())) == int(r["count"])
        if key[1] == 128:
            assert r["reason"] == "light" and r["count"] == "1"
    assert len(rows) == len(labels)*rounds*len(CASES)*2
    for label in labels:
        for n, d in CASES:
            for i in range(1, rounds+1):
                pair = pairs[label, n, d, i]
                assert pair["process"]["position"] != pair["local"]["position"]
            for mode in ("process", "local"):
                for pos in ("1", "2"):
                    assert order[(label, n, d), mode, pos] == rounds//2
    output = []
    for label in ["all", *labels]:
        group = [p for key, p in pairs.items() if label == "all" or key[0] == label]
        light = [p for p in group if p["local"]["reason"] == "light"]
        same = [p for p in light if p["process"]["assigned"] == p["local"]["assigned"]]
        for scope, data in [("mixed", group), ("light", light), ("light_same_cpu", same),
                            ("heavy", [p for p in group if p["local"]["reason"] != "light"])]:
            if data:
                output.append(summary(data, label, scope, "process", "local"))
    print(path, max(float(r["max_error"]) for r in rows))
    save(path, output)


if __name__ == "__main__":
    diagnostics()
    compare("ipc_matrix", ["cpu"+"".join(map(str, p)) if p else "idle" for p in PATTERNS], 8)
    compare("ipc013", ["cpu013"], 40)
