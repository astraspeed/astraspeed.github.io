from collections import defaultdict

def exposed_ms(comms, compute):
    changes = defaultdict(lambda: [0, 0])
    for k, spans in enumerate((comms, compute)):
        for start, end in spans:
            if end < start:
                raise ValueError("Reversed interval")
            changes[start][k] += 1
            changes[end][k] -= 1

    comm = comp = total = 0
    prev = None
    for t in sorted(changes):
        if prev is not None and comm > 0 and comp == 0:
            total += t - prev
        dc, dp = changes[t]
        comm += dc
        comp += dp
        prev = t
    return total


if __name__ == "__main__":
    print(exposed_ms([(1, 6), (4, 9)], [(2, 4), (6, 8)]))
