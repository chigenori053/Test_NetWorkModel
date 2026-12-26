"""Compare the online controller with all four previous schedulers."""
from chunk_bench import PATTERNS, run


if __name__ == "__main__":
    run("online_matrix.csv", PATTERNS, 10, 532, include_feedback=True)
