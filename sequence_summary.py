"""Check exact schedules, replay decisions and compare paired load blocks."""
from collections import defaultdict

from overhead_summary import np, read
from sequence_bench import SEED, plan
from signal_bench import SIGNALS
from signal_summary import analyze
from workshare_summary import write


def check_schedule(rows, blocks):
    expected = (("cpu"+"".join(map(str, cpus)) if cpus else "idle",
                 trial, n, d, pos, mode)
                for cpus, trials in blocks
                for trial, n, d, names in trials
                for pos, mode in enumerate(names, 1))
    for row, key in zip(rows, expected, strict=True):
        actual = (row["load"], int(row["trial"]), int(row["nodes"]),
                  int(row["steps"]), int(row["position"]), row["mode"])
        if actual != key:
            raise ValueError(f"Unexpected trial {actual}, expected {key}")


def savings(times):
    # Last axis holds time-only and candidate totals, in that order.
    return 100 * (1 - times[..., 1] / times[..., 0])


def compare(forward, reverse):
    if forward.keys() != reverse.keys():
        raise ValueError("Unpaired trials")
    output = []
    for mode in SIGNALS:
        if mode == "time":
            continue
        totals = defaultdict(lambda: np.zeros((2, 2)))
        changed = trials = 0
        for key, group in forward.items():
            load, case, _ = key
            if case == (128, 1):
                continue
            trials += 1
            changed += group[mode]["selected"] != reverse[key][mode]["selected"]
            for i, arm in enumerate((group, reverse[key])):
                totals[load][i] += [float(arm["time"]["ms"]), float(arm[mode]["ms"])]
        data = np.array(list(totals.values()))
        idx = np.random.default_rng(SEED).integers(len(data), size=(10000, len(data)))
        samples = savings(data[idx].sum(axis=1))
        low, high = np.percentile(samples[:, 1]-samples[:, 0], [2.5, 97.5])
        a, b = savings(data.sum(axis=0))
        output.append(dict(mode=mode, pairs=trials, selection_changes=changed,
                           forward_pct=round(a, 2), reverse_pct=round(b, 2),
                           delta_pp=round(b-a, 2), low_pp=round(low, 2), high_pp=round(high, 2)))
    return output


if __name__ == "__main__":
    blocks = plan(SEED)
    groups = []
    for path, schedule in [("sequence_forward", blocks), ("sequence_reverse", reversed(blocks))]:
        rows = read(path)
        check_schedule(rows, schedule)
        groups.append(analyze(path))
    write("sequence_summary", compare(*groups))
