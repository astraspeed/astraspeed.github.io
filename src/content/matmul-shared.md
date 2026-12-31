---
title: Shared memory
slug: matmul-shared
tag: CUDA matmul · Part 3
duration: "5:20"
video: Gk-wof3rduM
file: matmul_shared
cuda: matmul_shared
series: CUDA matmul
part: 3
keywords: CUDA GPU matrix multiplication matmul Simon Boehm SGEMM shared memory tiling syncthreads cache blocking
cuda_note: "Simplified from Simon's kernel 3: square matrices whose size is a multiple of 32, and no alpha or beta. Simon notes that his version doesn't handle arbitrary sizes either."
summary: Every number a block needs gets loaded from far-away memory 32 times. Load it once into a shelf on the chip, share it, and the kernel runs 1.5 times faster.
---

## Recap of Part 2

Memory ships data in 32-byte chunks, and the 32 threads of a warp ask together. In [kernel 1](/lessons/matmul-naive/) a warp covered a column of the answer and touched 32 chunks. [Kernel 2](/lessons/matmul-coalescing/) swapped the roles so a warp covers a row: just 4 chunks. That took the kernel from 309 to 1,987 billion operations per second, 6.4 times faster, but still only 8.5% of cuBLAS. It fixed the first waste, over-delivery. This step fixes the second: loading the same numbers again and again.

## Where the repeats come from

A block computes a 32 × 32 tile of the answer. Every cell in one row of that tile needs the same row of A, and every cell in one column needs the same column of B. So each number the block needs is loaded from global memory by 32 different threads.

## Global memory and shared memory

**Global memory** is the GPU's big main memory: gigabytes, but off the chip, so far away and slow to reach. **Shared memory** is a small scratchpad inside each processor on the chip, and every thread of a block running there can use it. On Simon's A6000 a block gets at most 48 KB. In benchmarks Simon cites from an older GPU (Volta), it delivered about 16 times the bandwidth of global memory.

Think of a classroom of 1,024 students with the library far down the road. In kernel 2, every student walks to the library for every number, even when 31 classmates need the same one. A smarter class puts a shelf in the room. Each student fetches one item and places it on the shelf, and everyone reads from the shelf.

## Tiles and a running total

The shelf is small. The block needs 32 full rows of A and 32 full columns of B, about a megabyte at 4092 × 4092, and the shelf holds at most 48 KB. So the kernel cuts them into 32 × 32 tiles and works through one tile pair at a time, keeping a running total. A pair of tiles takes 2 × 32 × 32 × 4 bytes = 8 KB. Simon's 4092 isn't a multiple of 32, so the last tiles hang over the edge. The simplified kernel here assumes a size that is a multiple of 32.

For each tile pair:

1. **Load together.** A tile holds 1,024 numbers and the block has 1,024 threads, so each thread loads exactly one number of A and one of B. Neighbouring threads load neighbouring numbers, so the loads stay coalesced.
2. **Wait.** `__syncthreads()`: nobody reads the shelf until it is full.
3. **Multiply from the shelf.** Each thread does 32 multiply-adds, reading only shared memory.
4. **Wait again.** Otherwise a fast thread could load the next tile while a slower one is still reading this one. The Python tests show the wrong answer you get without this second wait.

## Count the loads

Over one tile pair, 32 steps of the loop, a block of kernel 2 makes 1,024 threads × 32 steps × 2 = **65,536 loads** from global memory. Kernel 3 makes 1,024 × 2 = **2,048**, which is **32 times fewer**.

## The result, and why only 1.5×

Simon measured kernel 3 on the same A6000: from **1,987 to 2,980 billion operations per second, 1.5 times faster**, now 12.8% of cuBLAS. Why not 32 times faster? Kernel 2 already had good L1 cache hit rates, so coalescing and the GPU's automatic cache were absorbing many of those repeated loads. And there is a new bottleneck: for every multiply-add, a thread makes two reads from shared memory, so most of its instructions are loads, not math. [Part 4](/lessons/matmul-blocktiling1d/) lets each thread compute 8 answers and reuse what it reads.

## Run the tests

Save both Python downloads in one folder and run `python3 test_matmul_shared.py`. The simulation runs every thread as a Python generator that pauses at each `__syncthreads()`. The tests compare it with a reference product, check the load counts, and show that deleting the second wait breaks the answer.
