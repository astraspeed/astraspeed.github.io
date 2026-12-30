"""Shared memory tiling (Simon Boehm's CUDA matmul kernel 3), simulated in Python.

Each block loads a T x T tile of A and of B onto its shelf (shared memory),
waits, multiplies from the shelf, waits again, and slides to the next tiles.
Each thread is a Python generator; `yield` marks a __syncthreads() barrier.
Based on https://siboehm.com/articles/22/CUDA-MMM (code: github.com/siboehm/SGEMM_CUDA, MIT).
"""


def thread(N, T, A, B, C, shelf, bx, by, r, c, counter, second_sync=True):
    """One thread of block (bx, by), owning cell (r, c) of the block's tile."""
    As, Bs = shelf
    x, y = bx * T + r, by * T + c
    total = 0
    for t in range(0, N, T):              # slide along, tile by tile
        As[r][c] = A[x * N + t + c]       # load 1 number of A
        Bs[r][c] = B[(t + r) * N + y]     # and 1 number of B
        counter[0] += 2
        yield                             # __syncthreads(): the shelf is full
        for k in range(T):
            total += As[r][k] * Bs[k][c]
        if second_sync:
            yield                         # __syncthreads(): everyone is done
    C[x * N + y] = total


def run_block(threads):
    """Run threads one after another; each runs until it reaches the next barrier."""
    alive = list(threads)
    while alive:
        alive = [th for th in alive if next(th, StopIteration) is not StopIteration]


def tiled_matmul(N, A, B, T=32, second_sync=True):
    """C = A * B with shared-memory tiles. N must be a multiple of T, like the kernel."""
    if T < 1 or N % T:
        raise ValueError("N must be a multiple of the tile size T")
    C, counter = [0] * (N * N), [0]
    for bx in range(N // T):
        for by in range(N // T):
            shelf = ([[0] * T for _ in range(T)], [[0] * T for _ in range(T)])
            run_block(thread(N, T, A, B, C, shelf, bx, by, r, c, counter, second_sync)
                      for r in range(T) for c in range(T))
    return C, counter[0]


def global_loads_per_block(N, T=32):
    """Loads from global memory by one T x T block: kernel 2 versus kernel 3."""
    return {"kernel 2": T * T * 2 * N, "kernel 3": T * T * 2 * (N // T)}


if __name__ == "__main__":
    A, B = list(range(16)), list(range(16, 32))
    C, loads = tiled_matmul(4, A, B, T=2)
    print("4 x 4 with 2 x 2 tiles:", C[:4], "...", loads, "global loads")
    per_step = global_loads_per_block(32)  # one tile pair = 32 steps of k
    print("one tile pair:", per_step)      # {'kernel 2': 65536, 'kernel 3': 2048}
    bad, _ = tiled_matmul(4, A, B, T=2, second_sync=False)
    print("without the second wait, the answer is", "right" if bad == C else "wrong")
