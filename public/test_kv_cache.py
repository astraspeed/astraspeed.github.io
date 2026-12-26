import random
from kv_cache import KVCache


def idle(c):
    out, b = [], c.idle.next
    while b is not c.idle:
        assert b.next.prev is b and b.prev.next is b
        out.append(b.key)
        b = b.next
    return out


def raises(error, f, *args):
    try:
        f(*args)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def use(c, k):
    hit = c.acquire(k)
    c.release(k)
    return hit


class Reference:
    """Scan every block for the idle one released longest ago."""
    def __init__(self, capacity):
        self.capacity, self.clock, self.users, self.at = capacity, 0, {}, {}

    def acquire(self, k):
        hit = k in self.users
        if not hit:
            if len(self.users) == self.capacity:
                free = [x for x in self.users if self.users[x] == 0]
                if not free:
                    raise MemoryError
                old = min(free, key=self.at.get)
                del self.users[old]
            self.users[k] = 0
        self.users[k] += 1
        return hit

    def release(self, k):
        if self.users[k] == 0:
            raise ValueError
        self.users[k] -= 1
        self.clock += 1
        self.at[k] = self.clock


# Nothing in use: plain LRU evicts B.
c = KVCache(3)
assert [use(c, k) for k in "ABCA"] == [False, False, False, True]
c.acquire("D")
assert set(c.blocks) == set("ACD")

# B in use: evict C.
c = KVCache(3)
use(c, "A"); c.acquire("B"); use(c, "C"); use(c, "A")
assert idle(c) == ["C", "A"]
c.acquire("D")
assert set(c.blocks) == set("ABD") and idle(c) == ["A"]

# A shared block stays busy until its last user leaves.
c = KVCache(1)
c.acquire("A"); c.acquire("A"); c.release("A")
raises(MemoryError, c.acquire, "B")
assert set(c.blocks) == {"A"} and c.blocks["A"].users == 1
c.release("A")
assert c.acquire("B") is False and set(c.blocks) == {"B"}

raises(MemoryError, KVCache(0).acquire, "A")
raises(ValueError, KVCache, -1)
raises(KeyError, KVCache(1).release, "A")
c = KVCache(1); use(c, "A")
raises(ValueError, c.release, "A")


def run(obj, op, k):
    try:
        return getattr(obj, op)(k)
    except (MemoryError, ValueError, KeyError) as e:
        return type(e)


rng = random.Random(0)
full = 0
for _ in range(3000):
    n = rng.randrange(6)
    c, r = KVCache(n), Reference(n)
    for _ in range(60):
        op, k = rng.choice(["acquire", "release"]), rng.randrange(8)
        got, want = run(c, op, k), run(r, op, k)
        assert got == want, (op, k, got, want)
        full += got is MemoryError
        assert {x: b.users for x, b in c.blocks.items()} == r.users
        assert idle(c) == sorted((x for x in r.users if not r.users[x]), key=r.at.get)
assert full
print("All tests passed, including 180,000 random operations")
