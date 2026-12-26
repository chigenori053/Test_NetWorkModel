"""Replay online decisions in file order, before ingesting each outcome."""
from collections import Counter, defaultdict

from chunk_feedback import ChunkFeedback
from overhead_summary import read
from switch_summary import matched
from three_summary import MODES, PATTERNS, analyze, write


def replay(path):
    full, no_gap, no_quota = ChunkFeedback(), ChunkFeedback(), ChunkFeedback()
    counts = defaultdict(Counter)
    for row in read(path):
        if row["mode"] != "feedback":
            continue
        if row["reason"] == "light":
            assert not any(row[k] for k in ("selected", "decision", "dispatch_ms", "limited"))
            continue
        key = int(row["nodes"]), int(row["steps"])
        initial = "three" if key == (2048, 1) else "fixed"
        chosen, decision = full.choose(key, initial)
        assert (chosen, decision) == (row["selected"], row["decision"])
        ms, gap = float(row["dispatch_ms"]), float(row["gap_ms"])
        assert 0 <= gap <= ms <= float(row["ms"])
        assert row["limited"] in ("", "0", "1")
        limited = None if not row["limited"] else bool(int(row["limited"]))
        assert not limited or int(row["hits"]) > 0
        stats = counts[key]
        stats[chosen] += 1
        stats[decision] += 1
        stats["limited"] += int(bool(limited))
        stats["unknown"] += int(limited is None)
        # One-step counterfactuals on the same observed actions, not new timings.
        stats["changed_without_gap"] += no_gap.choose(key, initial)[0] != chosen
        stats["changed_without_quota"] += no_quota.choose(key, initial)[0] != chosen
        full.observe(key, chosen, ms, gap, limited)
        no_gap.observe(key, chosen, ms, 0, limited)
        no_quota.observe(key, chosen, ms, gap, None)
    fields = (*MODES, "initial", "probe", "refresh", "switch", "keep",
              "limited", "unknown", "changed_without_gap", "changed_without_quota")
    write(path+"_decisions", [dict(nodes=n, steps=d, **{k: c[k] for k in fields})
                              for (n, d), c in sorted(counts.items())])


if __name__ == "__main__":
    path = "online_matrix"
    analyze(path, PATTERNS, 10, include_feedback=True)
    replay(path)
    matched(path, "feedback", (*MODES, "auto"))
