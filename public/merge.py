def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Reversed interval")
        if not out or start > out[-1][1]:
            out.append([start, end])
        else:
            out[-1][1] = max(out[-1][1], end)
    return out


if __name__ == "__main__":
    print(merge([(1, 5), (3, 7), (8, 9)]))
