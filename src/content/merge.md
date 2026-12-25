---
title: Merge intervals
slug: merge
tag: Intervals
duration: "1:40"
video: 3DjPnfXBt7E
file: merge
summary: Combine overlapping ranges without losing a longer interval around a shorter one.
---
## The problem

Given closed intervals in any order, return the smallest sorted set of disjoint intervals covering the same points. Both ends count, so [1, 4] and [4, 6] merge.

## Why sorting works

Sort by start time. If the next start comes after the current end, every later start will also be too far right to close that gap. You can safely finish the current group. Otherwise, keep its start and take the larger end.

## Dry run

1. Start with **[1, 5]**.
2. **[3, 7]** starts before 5, so extend the first group to **[1, 7]**.
3. **[8, 9]** starts after 7. The answer is **[1, 7], [8, 9]**.

## Edge cases

Try [1, 7], [2, 4], [6, 9]. Replacing 7 with 4 would create a false gap. Taking the maximum preserves 7 and gives [1, 9]. Duplicate ranges merge, a single point [3, 3] is valid, and an empty list stays empty.

Sorting takes **O(n log n)** time. The scan takes O(n), with O(n) space for the sorted copy and result.
