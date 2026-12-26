"""Audit each arm against the original controller with masked observations."""
from collections import Counter, defaultdict
from itertools import product

from chunk_feedback import ChunkFeedback
from overhead_summary import read, summary
from signal_bench import CASES, PATTERNS, SIGNALS, orders
from three_summary import audit, write


def verify(rows):
    controllers = {mode: ChunkFeedback() for mode in SIGNALS}
    groups = defaultdict(dict)
    histogram = Counter()
    schedules = defaultdict(list)
    for row in rows:
        mode = row["mode"]
        case = int(row["nodes"]), int(row["steps"])
        label, trial = row["load"], int(row["trial"])
        group = groups[label, case, trial]
        assert mode in SIGNALS and mode not in group
        assert int(row["position"]) == len(group)+1
        group[mode] = row
        assert 0 <= float(row["max_error"]) <= 1e-6
        audit(dict(row, mode="feedback"), histogram)
        if case == (128, 1):
            assert not any(row[k] for k in ("selected", "decision", "dispatch_ms", "limited"))
            continue
        controller = controllers[mode]
        initial = "three" if case == (2048, 1) else "fixed"
        assert controller.choose(case, initial) == (row["selected"], row["decision"])
        ms, gap = float(row["dispatch_ms"]), float(row["gap_ms"])
        assert 0 <= gap <= ms <= float(row["ms"])
        assert row["limited"] in ("", "0", "1")
        limited = bool(int(row["limited"])) if row["limited"] else None
        assert not limited or int(row["hits"]) > 0
        controller.observe(case, row["selected"], ms, gap if mode in ("full", "gap") else 0,
                           limited if mode in ("full", "quota") else None)

    labels = ["cpu"+"".join(map(str, cpus)) if cpus else "idle" for cpus in PATTERNS]
    assert set(groups) == set(product(labels, CASES, range(1, 5)))
    for (label, case, trial), group in groups.items():
        schedules[label, case].append(tuple(group))
    assert all(Counter(seq) == Counter(orders()) for seq in schedules.values())
    return groups, labels


def analyze(path="signal_matrix"):
    rows = read(path)
    groups, labels = verify(rows)
    output = []
    for label in ["all", *labels]:
        subset = [(case, g) for (load, case, _), g in groups.items()
                  if label == "all" or load == label]
        scopes = {f"{n}x{d}": [g for case, g in subset if case == (n, d)] for n, d in CASES}
        scopes["heavy"] = [g for case, g in subset if case != (128, 1)]
        for scope, pairs in scopes.items():
            for old, new in (("time", "gap"), ("time", "quota"), ("time", "full"),
                             ("gap", "full"), ("quota", "full")):
                output.append(dict(old=old, new=new, **summary(pairs, label, scope, old, new)))
    write(path+"_summary", output)
    print(len(rows), "max error", max(float(r["max_error"]) for r in rows))
    return groups


if __name__ == "__main__":
    analyze()
