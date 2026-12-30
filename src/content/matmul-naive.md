---
title: The naive CUDA matmul kernel
slug: matmul-naive
tag: CUDA matmul · Part 1
duration: "3:15"
video: uZhy5xtZ8NQ
file: matmul_naive
cuda: matmul_naive
series: CUDA matmul
part: 1
keywords: CUDA GPU matrix multiplication matmul Simon Boehm SGEMM kernel threads warps blocks memory traffic
cuda_note: "Simplified from Simon's kernel 1: square matrices and no alpha or beta. Following Simon, x is the row and y is the column, and threadIdx.x counts up fastest inside a warp. That detail matters in Part 2."
summary: The simplest CUDA kernel gives every answer cell its own thread. It gets the right answer, yet reaches only 1.3% of cuBLAS. Where does the time go?
---

## How one answer cell is made

To get the number in row x, column y of the answer, take row x of the first matrix and column y of the second. Multiply them pair by pair, then add everything up. For the 2 × 2 example above, row 1 2 and column 5 7 give 1 × 5 + 2 × 7 = **19**.

Each pair costs two loads from memory, one number from A and one from B. So a cell of an N × N answer needs **2N loads** and 2N operations: N multiplications and N additions.

## One thread per answer cell

A GPU has thousands of workers called threads. They run in teams of 32, called **warps**, and warps are grouped into **blocks**. The simplest plan gives every answer cell its own thread. Each thread works out which cell it owns from its block number and its position in the block, walks along its row and down its column, and writes one sum.

The Python solution below does the same work one thread at a time, so you can check the answer and count the loads.

## Two speed limits

Simon Boehm measured this kernel on an Nvidia A6000 with 4092 × 4092 matrices.

| What | Value |
| --- | --- |
| Operations, 2N³ | about 137 billion |
| Math limit at about 30 trillion operations per second | at least 4.57 ms |
| Data, if each number moved once (A, B and C) | about 201 MB |
| Memory limit at 768 GB per second | at least 0.26 ms |
| Naive kernel, measured | 309 billion operations per second, about 0.44 s |
| Nvidia cuBLAS, measured | 23,250 billion operations per second |

The kernel is about **100 times slower than the math limit**, so the math isn't the problem. Every thread loads a whole row and a whole column, and its neighbours load the same numbers again and again. Without any caching that adds up to **2N³ loads of 4 bytes, about 548 GB**, more than 2,000 times the data itself. The GPU's caches absorb part of it, but memory traffic is still what holds this kernel back.

## Check your understanding

- With N = 3, how many loads does one thread make? (6.) How many does the whole kernel make? (54.)
- Doubling N makes the work 8 times bigger. Why only 4 times more data? (Work grows like N³, data like N².)

## Run the tests

Save both Python downloads in one folder and run `python3 test_matmul_naive.py`. The tests compare the kernel with a textbook matrix product on random inputs and check the numbers in the table.
