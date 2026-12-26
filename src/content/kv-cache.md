---
title: KV cache eviction
slug: kv-cache
tag: Cache design
duration: "3:47"
video: uS8y2Kg5TkU
file: kv_cache
keywords: LLM inference LRU reference counting hash map doubly linked list
summary: A new block needs space. The least recently used block is still busy. Which block can you safely evict?
---

## Why plain LRU can fail

A language model can reuse cached keys and values from earlier tokens. In this exercise, each cache block is independent and takes one slot. Multiple requests can read the same block. Evicting a block while a request still needs it would invalidate that request’s data.

Tracking the last access alone misses two facts. A block can still be busy long after its last access, and requests can finish in a different order than they started. We need to track **when the last user releases each block**.

## Keep only idle blocks in the list

A hash map finds any resident block by key. Each block stores its user count and two links. A doubly linked list holds exactly the blocks with zero users, ordered by their last release. The oldest idle block sits at the front.

- **Acquire a cached block.** Remove it from the idle list if necessary, increment its count and return a hit.
- **Acquire a missing block.** If the cache is full, remove the first idle block from both structures. Insert the new block with one user and return a miss.
- **Release a block.** Decrement its count. Append it to the back of the idle list only when the count reaches zero.

The Python implementation uses a sentinel, a dummy node that connects the two ends. When the sentinel points to itself, the list is empty. A full cache with an empty idle list has no safe victim.

## Dry run with three slots

| Operation | Resident blocks | Idle, oldest first |
| --- | --- | --- |
| Acquire and release A | A | A |
| Acquire B | A, B | A |
| Acquire and release C | A, B, C | A → C |
| Acquire A again | A, B, C | C |
| Release A | A, B, C | C → A |
| Acquire D | A, B, D | A |

**C is evicted.** B was touched longest ago, but its user is still active. C became idle before A.

## What happens with one slot?

Acquire A twice and release it once. One user remains, so acquiring B raises `MemoryError` and leaves A untouched. Release A again and retry B. Now A is idle and B can replace it.

With zero capacity every acquire fails. Releasing an unknown key raises `KeyError`, and releasing an already idle block raises `ValueError`.

## Cost and assumptions

The Python solution takes **O(1) average time** per operation and **O(capacity) space**. The hash map gives direct access to the node, so unlinking it takes a fixed number of pointer updates.

This exercise assumes sequential operations. Real prefix caches can have dependencies between blocks. A server may queue a request when every block is busy.

## Run the tests

Save both Python downloads in one folder and run `python3 test_kv_cache.py`. The tests compare the cache with a simpler implementation that scans all idle candidates.
