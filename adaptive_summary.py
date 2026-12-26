import csv
from statistics import median


def report():
    with open("adaptive_results.csv") as f:
        rows = list(csv.DictReader(f))
    print("nodes steps workers auto_ms fixed3_ms auto_wins")
    for size, depth in sorted({(int(r["nodes"]), int(r["steps"])) for r in rows}):
        group = [r for r in rows if (int(r["nodes"]), int(r["steps"])) == (size, depth)]
        auto, fixed = [[float(r["ms"]) for r in group if r["mode"] == mode]
                       for mode in ("auto", "fixed")]
        workers, = {r["workers"] for r in group if r["mode"] == "auto"}
        print(size, depth, workers, f"{median(auto):.3f}", f"{median(fixed):.3f}",
              sum(a < b for a, b in zip(auto, fixed, strict=True)))
    for mode in ("auto", "fixed"):
        print(mode, "total ms", round(sum(float(r["ms"]) for r in rows if r["mode"] == mode), 2))


if __name__ == "__main__":
    report()
