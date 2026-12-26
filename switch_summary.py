"""Validate routing and compare each baseline on matching CPU assignments."""
from collections import defaultdict

from overhead_summary import read, summary
from three_summary import CASES, MODES, PATTERNS, analyze
from workshare_summary import write


def matched(path, target="auto", baselines=MODES):
    groups = defaultdict(dict)
    for row in read(path):
        if row["reason"] != "light":
            key = row["load"], row["nodes"], row["steps"], row["trial"]
            groups[key][row["mode"]] = row
    output = []
    for old in baselines:
        pairs = [g for g in groups.values() if g[old]["assigned"] == g[target]["assigned"]]
        for case in [None, *CASES[1:]]:
            label = "heavy" if case is None else f"{case[0]}x{case[1]}"
            subset = [g for g in pairs if case is None or
                      (int(g[old]["nodes"]), int(g[old]["steps"])) == case]
            if subset:
                output.append(dict(baseline=old, **summary(subset, "all", label, old, target)))
    write(path+"_matched", output)


if __name__ == "__main__":
    analyze("switch_matrix", PATTERNS, 12, include_auto=True)
    matched("switch_matrix")
