class Block:
    def __init__(self, key=None):
        self.key = key
        self.users = 0
        self.prev = self.next = self


class KVCache:
    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("Capacity cannot be negative")
        self.capacity = capacity
        self.blocks = {}
        self.idle = Block()  # Sentinel. idle.next is the oldest.

    def _remove(self, b):
        b.prev.next = b.next
        b.next.prev = b.prev

    def _append(self, b):
        b.prev, b.next = self.idle.prev, self.idle
        b.prev.next = b
        self.idle.prev = b

    def acquire(self, key):
        b = self.blocks.get(key)
        hit = b is not None
        if not hit:
            if len(self.blocks) == self.capacity:
                self._evict()
            b = self.blocks[key] = Block(key)
        elif b.users == 0:
            self._remove(b)
        b.users += 1
        return hit

    def _evict(self):
        old = self.idle.next
        if old is self.idle:
            raise MemoryError("Every block is in use")
        self._remove(old)
        del self.blocks[old.key]

    def release(self, key):
        b = self.blocks[key]
        if b.users == 0:
            raise ValueError("Block is not in use")
        b.users -= 1
        if b.users == 0:
            self._append(b)


if __name__ == "__main__":
    cache = KVCache(3)
    cache.acquire("A"); cache.release("A")
    cache.acquire("B")  # Still in use
    cache.acquire("C"); cache.release("C")
    cache.acquire("A"); cache.release("A")
    cache.acquire("D")
    print(sorted(cache.blocks))  # ['A', 'B', 'D']
