---
title: 2D blocktiling
slug: matmul-blocktiling2d
tag: CUDA matmul · Part 5
duration: "5:59"
video: UgvpCHrNhCM
file: matmul_blocktiling2d
cuda: matmul_blocktiling2d
series: CUDA matmul
part: 5
keywords: CUDA GPU matrix multiplication matmul Simon Boehm SGEMM 2D blocktiling register blocking outer product registers arithmetic intensity shared memory
cuda_note: "Simplified from Simon's kernel 5: 128 × 128 block tiles, BK = 8 and an 8 × 8 square of answers per thread, square matrices whose size is a multiple of 128, and no alpha or beta."
summary: Hold 8 numbers of A and 8 of B, and a thread can make 64 answers from them, like a multiplication table. Shelf reads per multiply-add drop from 1.125 to 0.25, and the kernel runs 1.9 times faster.
---

## Recap of Part 4

[Kernel 4](/lessons/matmul-blocktiling1d/) gave each thread 8 answers stacked in a column of C. At every step the thread picked up one number of B into a register, its own hands, and used it for all 8 answers. That cut the reads from the shelf (the block's shared memory) from 2 per multiply-add to 9 reads for 8 multiply-adds, and took the kernel from 2,980 to 8,475 billion operations per second. But 9 reads for 8 multiply-adds is still more than one read each. Can we get far below one?

## The multiplication table trick

Think of a multiplication table. Write 8 numbers down the side and 8 across the top, and you can fill in all 64 products. **16 numbers in, 64 answers out.** Every number you wrote down gets used 8 times.

A column of answers, like kernel 4's, doesn't get that deal: each of its 8 answers needs its own number of A, so only the number of B is shared. A square shares both.

## An 8 × 8 square per thread

In kernel 5 each thread computes an **8 × 8 square of C: 64 answers**. At each step it picks up 8 numbers of A (one for each row of its square) and 8 numbers of B (one for each column) into registers, then multiplies every number of A with every number of B: 64 multiply-adds, one for each answer. Combining a column with a row like this is called an **outer product**.

Why a square, and not some other shape with 64 answers? A 4 × 16 rectangle needs 4 + 16 = 20 reads. An 8 × 8 square needs only 8 + 8 = 16. For a fixed number of answers, the square needs the fewest numbers.

## Count the shelf reads

| | Shelf reads | Multiply-adds | Reads per multiply-add |
|---|---|---|---|
| Kernel 3 | 2 | 1 | 2 |
| Kernel 4 | 9 | 8 | 1.125 |
| Kernel 5 | 16 | 64 | 0.25 |

## Bigger tiles, more registers

A 64 × 64 block tile would leave each block with just 64 threads. So Simon makes each block cover a bigger tile: **128 × 128**, which is 16 squares across and 16 down, so **256 threads**. The shelf holds a 128 × 8 tile of A and an 8 × 128 tile of B. That is 1,024 numbers each, but only 256 threads, so each thread loads **4 numbers of A and 4 of B**: it starts at its own number, then jumps 256 places ahead, four times.

All of this lives in registers: 64 running totals plus the 16 numbers in the thread's hands, 80 values. A thread can have at most 255 registers, which is one reason the square stops at 8 × 8.

## Fewer global loads too

For one pair of tiles, a kernel 4 block loaded 1,024 numbers for 32,768 multiply-adds. A kernel 5 block loads 2,048 numbers, twice as many, but does 131,072 multiply-adds, four times the math. It is the square trick again, one level up: a tile twice as wide and twice as tall has edges twice as long (the loads) and four times the area (the answers). Per answer, using Simon's counts for size K:

| | Global loads | Shelf reads |
|---|---|---|
| Kernel 4 | K/32 | 9K/8 |
| Kernel 5 | K/64 | K/4 |

Every number fetched from global memory now feeds 64 multiply-adds instead of 32: the **arithmetic intensity** doubles again.

## The result

Simon measured kernel 5 on his A6000: from **8,475 to 15,972 billion operations per second, 1.9 times faster**, now 68.7% of cuBLAS and more than 50 times faster than the naive kernel from Part 1. His profiler still shows warps, groups of 32 threads, stalling because the memory pipeline is congested. One reason: the 8 numbers of A a thread picks up are spread down a column of the shelf, so it takes 8 separate reads. Part 6 turns the tile of A on its side so a thread can load 4 numbers with one instruction, a crate of four: 18,237 billion operations per second.

## Run the tests

Save both Python downloads in one folder and run `python3 test_matmul_blocktiling2d.py`. The simulation runs every thread as a Python generator that pauses at each `__syncthreads()`. The tests compare it with a reference product, and check the counts on a 128 × 128 run with the real tile sizes: 16 shelf reads per 64 multiply-adds, N/64 global loads per answer, and 4 + 4 loads per thread per tile pair.
