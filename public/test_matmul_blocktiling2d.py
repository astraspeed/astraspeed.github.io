import random
from matmul_blocktiling2d import blocktiled_matmul, global_loads_per_tile_pair, shelf_reads_per_multiply_add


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
    # One thread owns the whole 2 x 2 answer.
    assert blocktiled_matmul(2, A, B, BM=2, BN=2, BK=1, TM=2, TN=2)[0] == [19, 22, 43, 50]


def test_random_against_reference():
    rng = random.Random(5)
    for N, BM, BN, BK, TM, TN in [(4, 4, 4, 1, 2, 2), (8, 8, 8, 2, 4, 4), (8, 4, 8, 4, 2, 4),
                                  (16, 8, 8, 2, 4, 4), (16, 16, 8, 4, 4, 2), (12, 4, 4, 3, 4, 4)]:
        A = [rng.randint(-9, 9) for _ in range(N * N)]
        B = [rng.randint(-9, 9) for _ in range(N * N)]
        C, count = blocktiled_matmul(N, A, B, BM, BN, BK, TM, TN)
        assert C == reference(N, A, B)
        assert count["fma"] == N ** 3
        assert count["shelf"] * TM * TN == N ** 3 * (TM + TN)   # TM + TN reads per TM * TN multiply-adds
        blocks = (N // BM) * (N // BN)
        assert count["global"] == blocks * (N // BK) * (BM * BK + BK * BN)


def test_real_kernel_numbers():
    N = 128
    C, count = blocktiled_matmul(N, [1] * N * N, [1] * N * N)   # BM = BN = 128, BK = 8, TM = TN = 8
    assert set(C) == {N}
    assert count["shelf"] / count["fma"] == 16 / 64 == shelf_reads_per_multiply_add(8, 8)
    assert shelf_reads_per_multiply_add(8, 1) == 9 / 8          # kernel 4
    # per answer: N / 64 loads from global memory (kernel 4: N / 32), N / 4 shelf reads (kernel 4: 9N / 8)
    assert count["global"] / (N * N) == N / 64
    assert count["shelf"] / (N * N) == N / 4
    assert global_loads_per_tile_pair() == {"kernel 4": (1024, 32768), "kernel 5": (2048, 131072)}


def test_each_thread_loads_4_plus_4():
    N = 128
    _, count = blocktiled_matmul(N, [0] * N * N, [0] * N * N)
    assert count["global"] / 256 / (N // 8) == 8               # 256 threads, 4 of A + 4 of B per tile pair


def test_bad_shapes():
    raises(ValueError, blocktiled_matmul, 8, [0] * 64, [0] * 64, BM=8, BN=8, BK=2, TM=3, TN=4)
    raises(ValueError, blocktiled_matmul, 12, [0] * 144, [0] * 144, BM=8, BN=8, BK=2, TM=4, TN=4)
    raises(ValueError, blocktiled_matmul, 8, [0] * 64, [0] * 64, BM=8, BN=8, BK=2, TM=0, TN=4)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all tests passed")
