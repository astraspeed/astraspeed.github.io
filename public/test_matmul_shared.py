import random
from matmul_shared import global_loads_per_block, tiled_matmul


def reference(N, A, B):
    return [sum(A[i * N + k] * B[k * N + j] for k in range(N)) for i in range(N) for j in range(N)]


def raises(error, f, *args, **kw):
    try:
        f(*args, **kw)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def test_small_example():
    A, B = [1, 2, 3, 4], [5, 6, 7, 8]
    assert tiled_matmul(2, A, B, T=1)[0] == [19, 22, 43, 50]
    assert tiled_matmul(2, A, B, T=2)[0] == [19, 22, 43, 50]


def test_random_against_reference():
    rng = random.Random(11)
    for N, T in [(1, 1), (4, 2), (6, 3), (8, 4), (8, 8), (12, 4), (32, 32)]:
        A = [rng.randint(-9, 9) for _ in range(N * N)]
        B = [rng.randint(-9, 9) for _ in range(N * N)]
        C, loads = tiled_matmul(N, A, B, T)
        assert C == reference(N, A, B)
        assert loads == 2 * N * N * (N // T)  # every thread loads 2 numbers per tile pair


def test_tile_size_must_divide_n():
    raises(ValueError, tiled_matmul, 6, [0] * 36, [0] * 36, T=4)
    raises(ValueError, tiled_matmul, 4, [0] * 16, [0] * 16, T=0)


def test_load_counts_from_the_video():
    assert global_loads_per_block(32) == {"kernel 2": 65536, "kernel 3": 2048}
    for N in (64, 4096):
        loads = global_loads_per_block(N)
        assert loads["kernel 2"] == 32 * loads["kernel 3"]


def test_second_wait_matters():
    # With no second barrier, a thread that finishes early overwrites the shelf
    # while its neighbours are still reading the old tile.
    rng = random.Random(5)
    for N, T in [(4, 2), (8, 4)]:
        A = [rng.randint(1, 9) for _ in range(N * N)]
        B = [rng.randint(1, 9) for _ in range(N * N)]
        assert tiled_matmul(N, A, B, T, second_sync=False)[0] != reference(N, A, B)
    # With one tile pair there is no next tile to overwrite, so it happens to work.
    assert tiled_matmul(2, [1, 2, 3, 4], [5, 6, 7, 8], T=2, second_sync=False)[0] == [19, 22, 43, 50]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all tests passed")
