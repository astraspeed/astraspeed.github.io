"""2D blocktiling (Simon Boehm's CUDA matmul kernel 5), simulated in Python.

Each block computes a BM x BN tile of C. Each thread computes a TM x TN square of
answers. Per tile pair, the threads share the loading of one BM x BK tile of A and
one BK x BN tile of B onto the shelf (shared memory). Then, at each of the BK steps,
a thread picks up TM numbers of A and TN numbers of B into registers and combines
every one with every other: TM * TN multiply-adds, an outer product.
Each thread is a Python generator; `yield` marks a __syncthreads() barrier.
Based on https://siboehm.com/articles/22/CUDA-MMM (code: github.com/siboehm/SGEMM_CUDA, MIT).
"""


def thread(N, BM, BN, BK, TM, TN, A, B, C, shelf, bx, by, tid, threads, count):
    As, Bs = shelf
    r, c = tid // (BN // TN), tid % (BN // TN)   # my square starts at (TM * r, TN * c)
    x, y = bx * BM, by * BN
    sums = [[0] * TN for _ in range(TM)]          # TM * TN running totals, in registers
    for t in range(0, N, BK):
        for i in range(tid, BM * BK, threads):    # I load my share of A ...
            As[i // BK][i % BK] = A[(x + i // BK) * N + t + i % BK]
            count["global"] += 1
        for i in range(tid, BK * BN, threads):    # ... and of B
            Bs[i // BN][i % BN] = B[(t + i // BN) * N + y + i % BN]
            count["global"] += 1
        yield                                     # __syncthreads(): the shelf is full
        for k in range(BK):
            a = [As[TM * r + i][k] for i in range(TM)]   # pick up TM numbers of A
            b = [Bs[k][TN * c + j] for j in range(TN)]   # and TN numbers of B
            count["shelf"] += TM + TN
            for i in range(TM):
                for j in range(TN):
                    sums[i][j] += a[i] * b[j]     # every one with every other
                    count["fma"] += 1
        yield                                     # __syncthreads(): everyone is done
    for i in range(TM):
        for j in range(TN):
            C[(x + TM * r + i) * N + y + TN * c + j] = sums[i][j]


def run_block(threads):
    """Run threads one after another; each runs until it reaches the next barrier."""
    alive = list(threads)
    while alive:
        alive = [th for th in alive if next(th, StopIteration) is not StopIteration]


def blocktiled_matmul(N, A, B, BM=128, BN=128, BK=8, TM=8, TN=8):
    """C = A * B. Returns C and the counts of global loads, shelf reads and multiply-adds.

    The block has BM * BN / (TM * TN) threads, and N is a multiple of BM, BN and BK.
    """
    if min(BM, BN, BK, TM, TN) < 1 or BM % TM or BN % TN:
        raise ValueError("each thread's TM x TN square must tile the BM x BN block tile")
    if N % BM or N % BN or N % BK:
        raise ValueError("N must be a multiple of the tile sizes")
    threads = BM * BN // (TM * TN)
    C, count = [0] * (N * N), {"global": 0, "shelf": 0, "fma": 0}
    for bx in range(N // BM):
        for by in range(N // BN):
            shelf = ([[0] * BK for _ in range(BM)], [[0] * BN for _ in range(BK)])
            run_block(thread(N, BM, BN, BK, TM, TN, A, B, C, shelf, bx, by, tid, threads, count)
                      for tid in range(threads))
    return C, count


def shelf_reads_per_multiply_add(TM, TN):
    """Pick up TM of A and TN of B, do TM * TN multiply-adds. Kernel 4 (a column of 8): 9 / 8."""
    return (TM + TN) / (TM * TN)


def global_loads_per_tile_pair():
    """One block, one pair of tiles. Kernel 4: 64 x 64 block tile; kernel 5: 128 x 128."""
    return {"kernel 4": (1024, 64 * 64 * 8), "kernel 5": (128 * 8 + 8 * 128, 128 * 128 * 8)}


if __name__ == "__main__":
    A, B = list(range(64)), list(range(64, 128))
    C, count = blocktiled_matmul(8, A, B, BM=8, BN=8, BK=2, TM=4, TN=4)
    print("8 x 8, 4 threads of 4 x 4 answers:", C[:4], "...", count)
    print("shelf reads per multiply-add: kernel 4 =", shelf_reads_per_multiply_add(8, 1),
          "kernel 5 =", shelf_reads_per_multiply_add(8, 8))
    print("one tile pair (loads, multiply-adds):", global_loads_per_tile_pair())
