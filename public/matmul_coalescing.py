"""Memory coalescing (Simon Boehm's CUDA matmul kernel 2), simulated in Python.

Memory ships data in 32-byte chunks, and the 32 threads of a warp ask together.
We list the addresses one warp asks for and count the distinct chunks.
Based on https://siboehm.com/articles/22/CUDA-MMM (code: github.com/siboehm/SGEMM_CUDA, MIT).
"""

CHUNK = 32   # bytes per memory chunk
FLOAT = 4    # bytes per float32
WARP = 32    # threads per warp


def kernel1_cell(t):
    """Kernel 1, one 32 x 32 block: thread t = threadIdx.x + 32 * threadIdx.y. x = row, y = column."""
    return t % 32, t // 32


def kernel2_cell(t):
    """Kernel 2, one flat block of 1,024 threads: the warp shares a row."""
    return t // 32, t % 32


def chunks(addresses):
    """How many 32-byte chunks cover these byte addresses."""
    return len({a // CHUNK for a in addresses})


def warp_chunks(cell, N, warp=0, k=0):
    """Chunks one warp touches: loads of A and B at step k, then its write to C."""
    cells = [cell(warp * WARP + lane) for lane in range(WARP)]
    a = [(x * N + k) * FLOAT for x, y in cells]
    b = [(k * N + y) * FLOAT for x, y in cells]
    c = [(x * N + y) * FLOAT for x, y in cells]
    return {"A": chunks(a), "B": chunks(b), "C": chunks(c)}


def run_block(cell, N, A, B):
    """Run one block of 1,024 threads (N <= 32). Each thread computes its own cell."""
    C = [0] * (N * N)
    for t in range(32 * 32):
        x, y = cell(t)
        if x < N and y < N:  # the bounds check in the kernel
            C[x * N + y] = sum(A[x * N + k] * B[k * N + y] for k in range(N))
    return C


if __name__ == "__main__":
    N = 4092  # Simon's matrix size
    for name, cell in [("kernel 1", kernel1_cell), ("kernel 2", kernel2_cell)]:
        print(name, warp_chunks(cell, N))
    # kernel 1 {'A': 32, 'B': 1, 'C': 32}
    # kernel 2 {'A': 1, 'B': 4, 'C': 4}
    print("thread 37 in kernel 2 owns row, column", kernel2_cell(37))  # (1, 5)
