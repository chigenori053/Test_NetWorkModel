"""Screen all CPU subsets and retest independent finalists by frontier size."""
import csv
import os
from itertools import combinations
from statistics import median

from scaling import run

SIZES = (2047, 2048, 8192, 32768)
CPUS = tuple(range(5))
CONFIGS = {"cpu" + "".join(map(str, ids)): (n, ids)
           for n in range(1, 6) for ids in combinations(CPUS, n)}
SCREEN = 10
RETEST = 40


def read_times(path, choices, repeats):
    times = {size: {name: [] for name in names} for size, names in choices.items()}
    with open(path) as f:
        for row in csv.DictReader(f):
            series = times[int(row["nodes"])][row["config"]]
            if int(row["trial"]) != len(series) + 1:
                raise ValueError("Unexpected trial order")
            series.append(float(row["ms"]))
    if any(len(series) != repeats for group in times.values() for series in group.values()):
        raise ValueError("Incomplete experiment")
    return times


def finalists(group):
    return [min((name for name in group if CONFIGS[name][0] == n),
                key=lambda name: median(group[name])) for n in range(1, 6)]


def choices_for_retest(screen):
    return {size: list(dict.fromkeys(finalists(group) + ["cpu024"]))
            for size, group in screen.items()}


def experiment(path, choices, repeats, seed):
    configs = {name: cfg for name, cfg in CONFIGS.items()
               if any(name in names for names in choices.values())}
    run(path, configs, list(SIZES), repeats, by_size=choices, seed=seed)
    return read_times(path, choices, repeats)


if __name__ == "__main__":
    if not set(CPUS) <= os.sched_getaffinity(0):
        raise RuntimeError("Requires logical CPUs 0 through 4")
    screen = experiment("fixed_screen.csv", dict.fromkeys(SIZES, list(CONFIGS)), SCREEN, 71)
    choices = choices_for_retest(screen)
    print(choices, flush=True)
    experiment("fixed_retest.csv", choices, RETEST, 72)
