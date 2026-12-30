import random
from matmul_coalescing import chunks, kernel1_cell, kernel2_cell, run_block, warp_chunks


def reference(N, A, B):
    return [sum(A[i * N + k] * B[k * N + j] for k in range(N)) for i in range(N) for j in range(N)]


def test_each_thread_gets_one_cell():
    for cell in (kernel1_cell, kernel2_cell):
        assert sorted(cell(t) for t in range(1024)) == [(x, y) for x in range(32) for y in range(32)]
    assert kernel2_cell(37) == (1, 5)
    assert kernel1_cell(2) == (2, 0)


def test_chunk_counting():
    assert chunks([]) == 0
    assert chunks([0, 4, 28]) == 1
    assert chunks([28, 32]) == 2
    assert chunks([64] * 32) == 1  # everyone wants the same number
    assert chunks(range(0, 128, 4)) == 4


def test_video_counts():
    N = 4096  # rows start on a chunk boundary
    for k in range(0, 64, 7):
        for warp in (0, 5, 31):
            assert warp_chunks(kernel1_cell, N, warp, k) == {"A": 32, "B": 1, "C": 32}
            assert warp_chunks(kernel2_cell, N, warp, k) == {"A": 1, "B": 4, "C": 4}


def test_unaligned_rows():
    # 4092 floats per row is not a multiple of 8, so odd rows start mid-chunk.
    assert warp_chunks(kernel2_cell, 4092, 0, 0)["B"] == 4
    assert warp_chunks(kernel2_cell, 4092, 0, 1)["B"] == 5
    assert warp_chunks(kernel1_cell, 4092, 0, 1)["A"] == 32


def test_both_mappings_give_the_same_answer():
    rng = random.Random(3)
    for N in (0, 1, 2, 5, 8, 17, 32):
        A = [rng.randint(-5, 5) for _ in range(N * N)]
        B = [rng.randint(-5, 5) for _ in range(N * N)]
        want = reference(N, A, B)
        assert run_block(kernel1_cell, N, A, B) == want
        assert run_block(kernel2_cell, N, A, B) == want


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("all tests passed")
