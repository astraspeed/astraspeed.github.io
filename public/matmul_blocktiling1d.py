"""1D blocktiling (Simon Boehm's CUDA matmul kernel 4), simulated in Python.

Each block computes a BM x BN tile of C. Each thread computes TM answers stacked
in one column. Per tile pair, every thread loads one number of A and one of B onto
the shelf (shared memory). Then, at each of the BK steps, it picks up one number of
B into a register and uses it for all TM answers.
Each thread is a Python generator; `yield` marks a __syncthreads() barrier.
Based on https://siboehm.com/articles/22/CUDA-MMM (code: github.com/siboehm/SGEMM_CUDA, MIT).
"""


def thread(N, BM, BN, BK, TM, A, B, C, shelf, bx, by, tid, count):
    As, Bs = shelf
    r, c = tid // BN, tid % BN        # my TM rows start at TM * r; my column is c
    ar, ac = tid // BK, tid % BK      # my spot in the A tile, for loading
    x, y = bx * BM, by * BN + c
    sums = [0] * TM                   # TM running totals, in registers
    for t in range(0, N, BK):
        As[ar][ac] = A[(x + ar) * N + t + ac]    # load 1 number of A
        Bs[r][c] = B[(t + r) * N + y]            # and 1 number of B
        count["global"] += 2
        yield                                    # __syncthreads(): the shelf is full
        for k in range(BK):
            b = Bs[k][c]                         # pick up 1 number of B
            count["shelf"] += 1
            for i in range(TM):
                sums[i] += As[TM * r + i][k] * b  # use it for TM answers
                count["shelf"] += 1
                count["fma"] += 1
        yield                                    # __syncthreads(): everyone is done
    for i in range(TM):
        C[(x + TM * r + i) * N + y] = sums[i]


def run_block(threads):
    """Run threads one after another; each runs until it reaches the next barrier."""
    alive = list(threads)
    while alive:
        alive = [th for th in alive if next(th, StopIteration) is not StopIteration]


def blocktiled_matmul(N, A, B, BM=64, BN=64, BK=8, TM=8):
    """C = A * B. Returns C and the counts of global loads, shelf reads and multiply-adds.

    Like the kernel, each thread loads exactly one number of each tile, so the
    block has BM * BK = BK * BN = BM * BN / TM threads, and N is a multiple of BM, BN and BK.
    """
    if min(BM, BN, BK, TM) < 1 or BM % TM or BM // TM != BK or BM != BN:
        raise ValueError("need BM == BN and BM / TM == BK (one load of each tile per thread)")
    if N % BM or N % BK:
        raise ValueError("N must be a multiple of the tile sizes")
    C, count = [0] * (N * N), {"global": 0, "shelf": 0, "fma": 0}
    for bx in range(N // BM):
        for by in range(N // BN):
            shelf = ([[0] * BK for _ in range(BM)], [[0] * BN for _ in range(BK)])
            run_block(thread(N, BM, BN, BK, TM, A, B, C, shelf, bx, by, tid, count)
                      for tid in range(BM * BN // TM))
    return C, count


def shelf_reads_per_multiply_add(TM):
    """Kernel 3 reads 2 numbers per multiply-add. Kernel 4 reads 1 of B plus TM of A for TM of them."""
    return (1 + TM) / TM


def global_loads_per_tile_pair():
    """One block, one pair of tiles, the same 32,768 multiply-adds."""
    return {"kernel 3": 2 * 32 * 32, "kernel 4": 64 * 8 + 8 * 64, "multiply-adds": 32 * 32 * 32}


if __name__ == "__main__":
    A, B = list(range(64)), list(range(64, 128))
    C, count = blocktiled_matmul(8, A, B, BM=8, BN=8, BK=2, TM=4)
    print("8 x 8, 16 threads of 4 answers:", C[:4], "...", count)
    print("shelf reads per multiply-add: kernel 3 = 2, kernel 4 =", shelf_reads_per_multiply_add(8))
    print("one tile pair:", global_loads_per_tile_pair())
