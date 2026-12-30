---
title: Memory coalescing
slug: matmul-coalescing
tag: CUDA matmul · Part 2
duration: "4:33"
video: Je3Co2t4uEM
file: matmul_coalescing
cuda: matmul_coalescing
series: CUDA matmul
part: 2
keywords: CUDA GPU matrix multiplication matmul Simon Boehm SGEMM coalescing warp memory chunks sectors
cuda_note: "Simplified from Simon's kernel 2: square matrices and no alpha or beta. Only the two lines that compute x and y changed from Part 1, plus the launch with one flat block of 1,024 threads."
summary: Change two lines and the kernel runs 6.4 times faster. Same GPU, same math, same answer. The secret is in how a warp asks memory for data.
---

## Recap of Part 1

The [naive kernel](/lessons/matmul-naive/) gives every answer cell its own thread. It is correct but reaches only 1.3% of cuBLAS, because of wasted memory traffic. There are two kinds of waste. Each fetch brings in more data than it needs, and threads fetch the same numbers again and again. This step, step 2 of Simon Boehm's worklog, fixes the first one.

## Memory ships in chunks

Memory is one long line of numbers, so a matrix is stored row by row. Neighbours in a row are neighbours in memory. Going down a column jumps a whole row ahead each time, 4,092 numbers for our big matrices.

Memory never delivers just one number. It sends a **32-byte chunk**, 8 floats, even if you wanted only one. And the 32 threads of a warp run each instruction together, so their requests go out together. When their addresses sit side by side, the GPU merges them into a few chunks. That is **coalescing**.

## Which cells does a warp own?

Threads in a block are numbered 0, 1, 2 and so on, and each run of 32 forms a warp.

- **Kernel 1** uses a 32 × 32 block where threadIdx.x counts up fastest. Thread 0 gets row 0, thread 1 gets row 1. One warp covers **a column** of the answer: 32 rows, one column.
- **Kernel 2** uses one flat block of 1,024 threads. The row is the thread number divided by 32, and the column is the remainder. Thread 37 gets row 1, column 5. One warp covers **a row**: 32 neighbouring columns.

## Count the chunks

At every step of the loop, each thread loads one number of A and one of B. At the end, it writes one cell of C.

| One warp, one step | Kernel 1 (a column) | Kernel 2 (a row) |
| --- | --- | --- |
| Load from A | 32 chunks, rows a whole row apart | 1 chunk, everyone wants the same number |
| Load from B | 1 chunk, everyone wants the same number | 4 chunks, 32 neighbours = 128 bytes |
| Write to C, once | 32 chunks | 4 chunks |

In kernel 1, every chunk of A carries 8 numbers and only one is used, so 7/8 of each delivery is wasted. Kernel 2 uses everything it fetches.

One honest detail: 4092 is not a multiple of 8, so some rows don't start on a chunk boundary. Then the 32 neighbours of B span 5 chunks instead of 4. The Python tests check both cases.

## The result

Simon measured kernel 2 on the same A6000: from **309 to 1,987 billion operations per second, 6.4 times faster**, from two changed lines. That is still only 8.5% of cuBLAS, because the second waste remains: every thread still loads its whole row and column from far-away memory. [Part 3](/lessons/matmul-shared/) gives each block a small, fast scratchpad on the chip, called shared memory.

## Run the tests

Save both Python downloads in one folder and run `python3 test_matmul_coalescing.py`. The tests check that both mappings give every thread exactly one cell, count the chunks for aligned and unaligned rows, and compare both kernels with a reference product.
