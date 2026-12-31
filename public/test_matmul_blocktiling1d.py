import random
from matmul_blocktiling1d import blocktiled_matmul, global_loads_per_tile_pair, shelf_reads_per_multiply_add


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
    # 2 x 2 tile, 2 answers per thread, 1-wide shelf tiles: 2 threads.
    assert blocktiled_matmul(2, A, B, BM=2, BN=2, BK=1, TM=2)[0] == [19, 22, 43, 50]


def test_random_against_reference():
    rng = random.Random(4)
    for N, BM, BK, TM in [(4, 4, 1, 4), (8, 4, 1, 4), (8, 8, 2, 4), (16, 8, 2, 4), (16, 8, 4, 2), (64, 64, 8, 8)]:
        A = [rng.randint(-9, 9) for _ in range(N * N)]
        B = [rng.randint(-9, 9) for _ in range(N * N)]
        C, count = blocktiled_matmul(N, A, B, BM, BM, BK, TM)
        assert C == reference(N, A, B)
        assert count["fma"] == N ** 3
        threads = N * N // TM
        assert count["global"] == threads * 2 * (N // BK)       # 1 + 1 per tile pair
        assert count["shelf"] == N ** 3 * (TM + 1) // TM        # TM + 1 reads per TM multiply-adds


def test_real_kernel_numbers():
    N = 64
    C, count = blocktiled_matmul(N, [1] * N * N, [1] * N * N)   # BM = BN = 64, BK = 8, TM = 8
    assert set(C) == {N}
    assert count["shelf"] / count["fma"] == 9 / 8 == shelf_reads_per_multiply_add(8)
    # per answer: N / 32 loads from global memory (kernel 3: N / 16), 9N / 8 shelf reads (kernel 3: 2N)
    assert count["global"] / (N * N) == N / 32
    assert count["shelf"] / (N * N) == 9 * N / 8
    assert global_loads_per_tile_pair() == {"kernel 3": 2048, "kernel 4": 1024, "multiply-adds": 32768}


def test_bad_shapes():
    raises(ValueError, blocktiled_matmul, 8, [0] * 64, [0] * 64, BM=8, BN=8, BK=4, TM=4)  # 8 / 4 != 4
    raises(ValueError, blocktiled_matmul, 12, [0] * 144, [0] * 144, BM=8, BN=8, BK=2, TM=4)
    raises(ValueError, blocktiled_matmul, 8, [0] * 64, [0] * 64, BM=8, BN=8, BK=2, TM=0)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all tests passed")
