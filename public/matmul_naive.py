"""Simon Boehm's naive CUDA matmul kernel (kernel 1), simulated in Python.

On the GPU, every answer cell (x, y) gets its own thread. Here we run those
threads one after another, and count how many numbers they load.
Based on https://siboehm.com/articles/22/CUDA-MMM (code: github.com/siboehm/SGEMM_CUDA, MIT).
"""


def naive_thread(N, A, B, x, y):
    """What one GPU thread does. A and B are N*N lists, stored row by row."""
    total, loads = 0, 0
    for k in range(N):
        total += A[x * N + k] * B[k * N + y]  # one number from row x of A, one from column y of B
        loads += 2
    return total, loads


def naive_kernel(N, A, B):
    """Launch one 'thread' per answer cell. Returns C and the total number of loads."""
    C, loads = [0] * (N * N), 0
    for x in range(N):
        for y in range(N):
            C[x * N + y], n = naive_thread(N, A, B, x, y)
            loads += n
    return C, loads


def costs(N, flops_per_s=30e12, bytes_per_s=768e9):
    """Work, memory traffic and the two speed limits for an N x N float32 matmul."""
    work = 2 * N**3                  # one multiply and one add per k, per cell
    no_cache = 4 * 2 * N**3          # every thread loads 2N floats of 4 bytes each
    minimum = 4 * 3 * N**2           # read A and B once, write C once
    return {
        "operations": work,
        "bytes_without_cache": no_cache,
        "bytes_minimum": minimum,
        "math_limit_ms": work / flops_per_s * 1e3,
        "memory_limit_ms": minimum / bytes_per_s * 1e3,
    }


if __name__ == "__main__":
    A, B = [1, 2, 3, 4], [5, 6, 7, 8]        # the 2 x 2 example from the video
    C, loads = naive_kernel(2, A, B)
    print("C =", C, "using", loads, "loads")  # C = [19, 22, 43, 50] using 16 loads
    c = costs(4092)                           # Simon's matrix size; speeds are his A6000 figures
    print(f"{c['operations'] / 1e9:.0f} billion operations")
    print(f"{c['bytes_without_cache'] / 1e9:.0f} GB loaded without caching")
    print(f"{c['bytes_minimum'] / 1e6:.0f} MB if each number moved once")
    print(f"limits: {c['math_limit_ms']:.2f} ms for math, {c['memory_limit_ms']:.2f} ms for memory")
