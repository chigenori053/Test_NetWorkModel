"""Fresh four-way comparison with the switching rule fixed before measurement."""
from chunk_bench import PATTERNS, run


if __name__ == "__main__":
    run("switch_matrix.csv", PATTERNS, 12, 257, include_auto=True)
