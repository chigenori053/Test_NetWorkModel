import csv
from statistics import median

from load_summary import PATTERNS, summarize


def main():
    with open("diagnose013.csv") as f:
        rows = list(csv.DictReader(f))
    for size in ("2048", "8192"):
        for name in ("cpu024", "cpu243", "cpu24", "cpu24weighted"):
            group = [r for r in rows if r["nodes"] == size and r["config"] == name]
            assert len(group) == 20
            print(size, name, median(float(r["ms"]) for r in group),
                  "throttled", sum(int(r["throttled"]) > 0 for r in group))
    methods = ("auto", "balanced", "gated")
    labels = ["cpu"+"".join(map(str, p)) if p else "idle" for p in PATTERNS]
    summarize("gated_matrix", labels, 6, methods)
    summarize("gated013", ["idle", "cpu013"], 30, methods)


if __name__ == "__main__":
    main()
