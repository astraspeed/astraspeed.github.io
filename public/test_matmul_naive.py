import random
from matmul_naive import costs, naive_kernel, naive_thread


def reference(N, A, B):
    """Textbook matmul with nested lists, written independently of the kernel."""
    rows = [A[i * N:(i + 1) * N] for i in range(N)]
    cols = [B[j::N] for j in range(N)]
    return [sum(a * b for a, b in zip(r, c)) for r in rows for c in cols]


def test_video_example():
    C, loads = naive_kernel(2, [1, 2, 3, 4], [5, 6, 7, 8])
    assert C == [19, 22, 43, 50]
    assert loads == 16
    assert naive_thread(2, [1, 2, 3, 4], [5, 6, 7, 8], 0, 0) == (19, 4)


def test_edges():
    assert naive_kernel(0, [], []) == ([], 0)
    assert naive_kernel(1, [3], [-4]) == ([-12], 2)
    I = [1, 0, 0, 1]
    assert naive_kernel(2, I, [9, 8, 7, 6])[0] == [9, 8, 7, 6]


def test_random_against_reference():
    rng = random.Random(7)
    for _ in range(200):
        N = rng.randint(1, 7)
        A = [rng.randint(-9, 9) for _ in range(N * N)]
        B = [rng.randint(-9, 9) for _ in range(N * N)]
        C, loads = naive_kernel(N, A, B)
        assert C == reference(N, A, B)
        assert loads == 2 * N**3


def test_costs_match_the_series():
    c = costs(4092)
    assert round(c["operations"] / 1e9) == 137
    assert round(c["bytes_without_cache"] / 1e9) == 548
    assert round(c["bytes_minimum"] / 1e6) == 201
    assert round(c["math_limit_ms"], 2) == 4.57
    assert round(c["memory_limit_ms"], 2) == 0.26


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all tests passed")
