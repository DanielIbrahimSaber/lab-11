"""Original tests for Practice 11 (in addition to test_student.py).

    python labs/lab11/practice/test_extra.py

The five tests required by STUDENT_TASK.md: an LRU eviction order in SharedStore, a loader that
fails and then succeeds, a stale fill started on a different instance from the one that
invalidates, a learned-index edge case, and a put on one server read from another server.
"""

import random
import threading
import time
import unittest

from student import MISSING, LearnedIndex, SharedStore, TieredCache


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class GatedDB:
    """Loader over a dict that counts its calls. `block_first` makes only the first call wait on
    `gate` (so a slow load can overlap later, fast ones); `fail_first` makes the first n calls raise."""

    def __init__(self, data, block_first=False, fail_first=0):
        self.data = dict(data)
        self.calls = 0
        self.gate = threading.Event()
        self.block_first = block_first
        self.fail_first = fail_first
        self.lock = threading.Lock()

    def __call__(self, key):
        with self.lock:
            self.calls += 1
            n = self.calls
        value = self.data.get(key)                 # read first, then (maybe) stall
        if self.block_first and n == 1:
            self.gate.wait(5)
        if n <= self.fail_first:
            raise ConnectionError("database unavailable")
        return value


class ExtraTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = SharedStore(self.clock)

    def server(self, db):
        return TieredCache(db, self.store, self.clock, l1_size=8, l1_ttl=5, l2_ttl=60, negative_ttl=10)

    def test_lru_eviction_order(self):
        s = SharedStore(max_keys=3)
        s.set("a", 1)
        s.set("b", 2)
        s.set("c", 3)
        s.get("a")                   # use order (oldest first): b, c, a
        s.set("b", 20)               # replacing a value is a use too: c, a, b
        s.set("d", 4)                # full: evicts c
        self.assertIs(s.get("c"), MISSING)
        s.set("e", 5)                # order was a, b, d (the failed get of c changes nothing): evicts a
        self.assertEqual([s.get(k) for k in "abde"], [MISSING, 20, 4, 5])

    def test_loader_fails_then_succeeds(self):
        db = GatedDB({"p1": {"price": 10}}, fail_first=1)
        a, b = self.server(db), self.server(db)
        with self.assertRaises(ConnectionError):
            a.get("p1")
        self.assertIs(self.store.get("p1"), MISSING)          # the failure was not cached
        self.assertEqual(b.get("p1"), {"price": 10})          # the next get retries the loader
        self.assertEqual(b.last_tier, "loader")
        self.assertEqual(a.get("p1"), {"price": 10})          # and the success is cached
        self.assertEqual(a.last_tier, "L2")
        self.assertEqual((db.calls, a.stats["loads"], b.stats["loads"]), (2, 1, 1))

    def test_stale_fill_started_on_another_instance(self):
        db = GatedDB({"p7": {"price": 17}}, block_first=True)
        a, b, c = self.server(db), self.server(db), self.server(db)
        got = []
        reader = threading.Thread(target=lambda: got.append(a.get("p7")))
        reader.start()
        time.sleep(0.1)                                       # a's load has read price 17
        db.data["p7"] = {"price": 777}
        b.invalidate("p7")                                    # invalidated on a different server
        db.gate.set()
        reader.join()
        self.assertEqual(got, [{"price": 17}])                # a's caller gets what its load read ...
        self.assertIs(self.store.get("p7"), MISSING)          # ... but nothing stale reached L2
        self.assertEqual(c.get("p7"), {"price": 777})         # a third server loads the new row
        self.assertEqual(c.last_tier, "loader")
        self.assertEqual(a.get("p7"), {"price": 777})         # a's L1 was not filled with 17
        self.assertEqual(a.last_tier, "L2")
        self.assertEqual(db.calls, 2)

    def test_learned_index_eps0_single_key_negative_and_huge_keys(self):
        one = LearnedIndex([42], eps=0)
        self.assertEqual((one.lookup(42), one.lookup(41), len(one.segments)), (0, None, 1))

        rng = random.Random(9)
        keys = sorted({rng.randrange(-10**15, 10**15) for _ in range(2_000)} | {0, -1, 10**15})
        index = LearnedIndex(keys, eps=0)
        for i, k in enumerate(keys):
            self.assertEqual(index.predict(k), i)             # eps = 0: every prediction is exact
            self.assertEqual(index.lookup(k), i)
            self.assertEqual(index.last_probes, 1)
        self.assertIsNone(index.lookup(10**15 + 1))
        self.assertIsNone(index.lookup(-10**16))

    def test_put_on_one_server_is_read_on_another(self):
        db = GatedDB({"p2": {"price": 12}})
        a, b, c = self.server(db), self.server(db), self.server(db)
        self.assertEqual(b.get("p2"), {"price": 12})          # b now holds the old price in L1
        a.put("p2", {"price": 1})
        self.assertEqual(b.get("p2"), {"price": 1})           # b's L1 copy was dropped
        self.assertEqual(b.last_tier, "L2")
        self.assertEqual(c.get("p2"), {"price": 1})           # a server that never saw p2
        self.assertEqual(c.last_tier, "L2")
        self.assertEqual(a.get("p2"), {"price": 1})
        self.assertEqual(a.last_tier, "L1")
        self.assertEqual(db.calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
