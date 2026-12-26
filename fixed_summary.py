"""Report latency and two-sided paired sign tests with Holm correction."""
import csv
from itertools import combinations
from math import comb
from statistics import median

from fixed import CONFIGS, RETEST, SCREEN, SIZES, choices_for_retest, read_times
import numpy as np


def write_csv(path, rows):
    with open(path, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sign_test(diffs):
    n = sum(x != 0 for x in diffs)
    wins = sum(x > 0 for x in diffs)
    tail = sum(comb(n, k) for k in range(min(wins, n - wins) + 1))
    return min(1., 2 * tail / 2**n)


def compare(groups):
    pairs = []
    for size, group in groups.items():
        for a, b in combinations(group, 2):
            diff = [y - x for x, y in zip(group[a], group[b], strict=True)]
            pairs.append(dict(nodes=size, a=a, b=b, a_wins=sum(d > 0 for d in diff),
                              b_wins=sum(d < 0 for d in diff),
                              median_b_minus_a_ms=round(median(diff), 4), p=sign_test(diff)))
    adjusted = 0.
    for i, pair in enumerate(sorted(pairs, key=lambda row: row["p"])):
        adjusted = max(adjusted, min(1., (len(pairs) - i) * pair["p"]))
        pair["holm_p"] = adjusted
    return pairs


def main():
    screen = read_times("fixed_screen.csv", dict.fromkeys(SIZES, CONFIGS), SCREEN)
    choices = choices_for_retest(screen)
    retest = read_times("fixed_retest.csv", choices, RETEST)
    summary = []
    for phase, groups in [("screen", screen), ("retest", retest)]:
        for size, group in groups.items():
            for name in sorted(group, key=lambda k: median(group[k])):
                times = group[name]
                summary.append(dict(phase=phase, nodes=size, config=name,
                                    networks=CONFIGS[name][0], trials=len(times),
                                    median_ms=round(median(times), 4),
                                    p90_ms=round(np.percentile(times, 90), 4)))
    write_csv("fixed_summary.csv", summary)
    write_csv("fixed_pairs.csv", compare(retest))


if __name__ == "__main__":
    main()
