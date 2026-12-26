"""Compare fixed-128, five-level and three-level guided scheduling."""
from chunk_bench import PATTERNS, run


if __name__ == "__main__":
    run("three_matrix.csv", PATTERNS, 12, 142, three_way=True)
    run("three013.csv", [(0, 1, 3)], 36, 918, three_way=True)
