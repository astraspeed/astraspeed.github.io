---
title: 1D blocktiling
slug: matmul-blocktiling1d
tag: CUDA matmul · Part 4
duration: "5:36"
video: 8upcJJhKOog
file: matmul_blocktiling1d
cuda: matmul_blocktiling1d
series: CUDA matmul
part: 4
keywords: CUDA GPU matrix multiplication matmul Simon Boehm SGEMM blocktiling register blocking registers arithmetic intensity shared memory
cuda_note: "Simplified from Simon's kernel 4: 64 × 64 block tiles and 8 answers per thread, square matrices whose size is a multiple of 64, and no alpha or beta."
summary: Each multiply-add still costs two reads from the shelf. Give each thread 8 answers, hold one number of B in a register and use it 8 times, and the kernel runs 2.8 times faster.
---

## Recap of Part 3

In [kernel 2](/lessons/matmul-coalescing/), every number a block needed came from far-away global memory 32 times. [Kernel 3](/lessons/matmul-shared/) gave each block a shelf on the chip, called shared memory: load a tile once, wait with `__syncthreads()`, then everyone reads from the shelf. That took the kernel from 1,987 to 2,980 billion operations per second. But it left a new bottleneck: for every multiply-add, a thread reads two numbers from the shelf, so most of its instructions are loads, not math.

## Registers: the thread's own hands

The shelf is close, but each read is still an instruction. Even closer are **registers**: a small set of slots private to each thread, the fastest memory on the GPU. If the shelf is a shelf in the classroom, registers are the thread's own hands.

Hands make reuse cheap. To compute 7 × 3, 7 × 5 and 7 × 2, you don't fetch the 7 three times. You pick it up once and use it three times.

## 8 answers per thread, in a column

In kernel 4 a block computes a 64 × 64 tile of C with 512 threads, so each thread computes **8 answers**, stacked in one column. Every cell of that column needs the same column of B. So at each step the thread picks up one number of B, holds it in a register, and uses it for all 8 answers.

A row would work too, holding a number of A instead. Simon picked a column. Why might that be? The pinned comment on the video asks you.

## Count the shelf reads

Kernel 3 did 1 multiply-add with 2 shelf reads. Kernel 4 reads 1 number of B and 8 numbers of A, 9 reads, and does 8 multiply-adds with them. That is from **2 reads per multiply-add down to 1.125**.

## New tiles, same teamwork

The tile of A is tall and thin: 64 rows, 8 columns. The tile of B is flat and wide: 8 rows, 64 columns. Each tile holds 512 numbers and the block has 512 threads, so each thread still loads exactly one number of A and one of B per tile pair, then waits, multiplies, and waits again. The 8 running totals stay in registers the whole time. Only at the very end does each thread write its 8 answers to C.

## Fewer global loads too

For one pair of tiles, a kernel 3 block loaded 2,048 numbers to do 32,768 multiply-adds. A kernel 4 block loads 1,024 for the same amount of math: **half as many global loads**. Per answer, using Simon's counts for size K:

| | Global loads | Shelf reads |
|---|---|---|
| Kernel 3 | K/16 | 2K |
| Kernel 4 | K/32 | 9K/8 |

Doing more math for each number moved is called raising the **arithmetic intensity**. Every step after this one raises it further.

## The result

Simon measured kernel 4 on his A6000: from **2,980 to 8,475 billion operations per second, 2.8 times faster**, now 36.5% of cuBLAS. The profiler shows fewer stalls waiting on memory, but the kernel is still memory-bound: 9 reads for 8 multiply-adds is still more than one read each. [Part 5](/lessons/matmul-blocktiling2d/) gives each thread an 8 × 8 square of answers: 16 reads for 64 multiply-adds, a quarter of a read each.

## Run the tests

Save both Python downloads in one folder and run `python3 test_matmul_blocktiling1d.py`. The simulation runs every thread as a Python generator that pauses at each `__syncthreads()`. The tests compare it with a reference product, and check the counts on a 64 × 64 run with the real tile sizes: 9 shelf reads per 8 multiply-adds, and N/32 global loads per answer.
