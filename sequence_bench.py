"""V18. Reverse only the order of CPU load blocks, starting with fresh histories."""
from signal_bench import plan, run

SEED = 1801

if __name__ == "__main__":
    blocks = plan(SEED)
    run("sequence_forward.csv", blocks)
    run("sequence_reverse.csv", reversed(blocks))
