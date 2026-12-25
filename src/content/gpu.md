---
title: GPU communication overlap
slug: gpu
tag: Sweep line
duration: "2:30"
video: UrBoo_xMgtQ
file: exposed
summary: Find how long transfers run without compute, even when multiple transfers run together.
---
## The problem

Given communication and compute intervals on a shared clock, count milliseconds with at least one transfer and no compute. Each interval includes its start and excludes its end. For this exercise any concurrent compute hides communication. This measures overlap alone, so it cannot predict how much faster a workload would run without transfers.

**Interview context** · The channel creator encountered this problem in an AWS Annapurna Labs coding round. This is a worked example in our own words.

## Why sweep the timestamps?

Record +1 at each start and −1 at each end, separately for transfers and compute. Group changes at the same time. Between consecutive event times nothing starts or stops, so the active counts are constant. Measure that gap with the old counts **before** applying the next changes.

## Dry run

1. From **1 to 2**, one transfer runs alone. Add 1 ms.
2. From **2 to 4**, compute is active. Skip it.
3. From **4 to 6**, two transfers share one gap. Add 2 ms once.
4. From **6 to 8**, compute hides the remaining transfer.
5. From **8 to 9**, add 1 ms. The total is **4 ms**.

## Edge cases

Nested compute needs a count. When the inner operation ends, the outer one may still hide transfers. Simultaneous changes cancel naturally, including zero-length intervals. With no compute, count the union of transfers. With no transfers or complete coverage, return zero.

For n total intervals, sorting at most 2n event times takes **O(n log n)** time. The event table uses O(n) space.
