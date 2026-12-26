"""Control placement by running a light-only stream without a previous CPU sample."""
import csv
import random
from time import perf_counter_ns

from ipc_bench import GatedInference, Policy, PATTERNS, load, frontier, np
from overhead_summary import summary, save


def main():
    policy = Policy.load("calibration.csv")
    rng = random.Random(815)
    ids = frontier(7)
    output, all_pairs = [], []
    with GatedInference(policy, reuse_ms=1000) as process, open(
            "ipc_fixed.csv", "w", newline="") as out:
        local = GatedInference(policy, reuse_ms=1000, local_light=True)
        local.pools = process.pools
        engines = {"process": process, "local": local}
        ref, _ = process.run(ids, workers=1)
        writer = csv.DictWriter(out, "load trial position mode ms".split(), lineterminator="\n")
        writer.writeheader()
        for cpus in rng.sample(PATTERNS, len(PATTERNS)):
            label = "cpu"+"".join(map(str, cpus)) if cpus else "idle"
            pairs = []
            with load(cpus):
                for i, reverse in enumerate(rng.sample([0, 1]*12, 24), 1):
                    pair = {}
                    for pos, name in enumerate(sorted(engines, reverse=bool(reverse)), 1):
                        engine = engines[name]
                        start = perf_counter_ns()
                        scores, count = engine.run(ids)
                        ms = (perf_counter_ns()-start)/1e6
                        assert count == 1 and engine.last["assigned"] == "0"
                        np.testing.assert_array_equal(scores, ref)
                        pair[name] = dict(load=label, trial=i, position=pos, mode=name, ms=ms)
                        writer.writerow(pair[name])
                    pairs.append(pair)
            out.flush()
            all_pairs.extend(pairs)
            output.append(summary(pairs, label, "fixed", "process", "local"))
    output.insert(0, summary(all_pairs, "all", "fixed", "process", "local"))
    save("ipc_fixed", output)


if __name__ == "__main__":
    main()
