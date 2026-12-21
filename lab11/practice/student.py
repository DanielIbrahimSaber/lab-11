"""Starter API for Practice 11. Complete the classes without changing their signatures."""

import bisect
import heapq
import math
import threading
import time
from collections import OrderedDict

MISSING = object()          # "no entry" marker returned by SharedStore.get


# ===================================================== Part A: the two-tier cache
class SharedStore:
    """The L2 tier (like Redis), shared by every TieredCache. Must be thread-safe."""

    def __init__(self, clock=time.monotonic, max_keys=None):
        self.clock = clock
        self.max_keys = max_keys
        self._data = OrderedDict()      # key -> (value, expires_at or None, seq)
        self._expiry = []               # heap of (expires_at, seq, key); stale items are skipped
        self._seq = 0
        self._versions = {}             # key -> number of invalidations/puts seen so far
        self._subscribers = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------ helpers (lock held)
    def _live(self, key, now):
        entry = self._data.get(key)
        if entry is None:
            return None
        if entry[1] is not None and now >= entry[1]:
            del self._data[key]          # expired: drop it lazily
            return None
        return entry

    def _purge_expired(self, now):
        heap = self._expiry
        while heap and heap[0][0] <= now:
            _expires, seq, key = heapq.heappop(heap)
            entry = self._data.get(key)
            if entry is not None and entry[2] == seq:
                del self._data[key]

    def _set_locked(self, key, value, ttl, now):
        if self.max_keys is not None and self.max_keys <= 0:
            return
        expires = None if ttl is None else now + ttl
        self._seq += 1
        if key in self._data:
            self._data.move_to_end(key)
        elif self.max_keys is not None and len(self._data) >= self.max_keys:
            self._purge_expired(now)                     # expired keys never count
            while len(self._data) >= self.max_keys:
                self._data.popitem(last=False)           # evict the least recently used key
        self._data[key] = (value, expires, self._seq)
        if expires is not None:
            heapq.heappush(self._expiry, (expires, self._seq, key))
            if len(self._expiry) > 2 * len(self._data) + 64:      # drop stale heap items
                self._expiry = [(e[1], e[2], k) for k, e in self._data.items() if e[1] is not None]
                heapq.heapify(self._expiry)

    # ------------------------------------------------------------------ public API
    def get(self, key):
        with self._lock:
            entry = self._live(key, self.clock())
            if entry is None:
                return MISSING
            self._data.move_to_end(key)                  # a get counts as a use
            return entry[0]

    def set(self, key, value, ttl=None) -> None:
        with self._lock:
            self._set_locked(key, value, ttl, self.clock())

    def delete(self, key) -> bool:
        with self._lock:
            return self._live(key, self.clock()) is not None and self._data.pop(key, None) is not None

    def subscribe(self, callback) -> None:
        with self._lock:
            self._subscribers.append(callback)

    def publish(self, message) -> None:
        with self._lock:
            callbacks = list(self._subscribers)
        for callback in callbacks:                       # called outside the lock, in order
            callback(message)

    # ------------------------------------------------- used by TieredCache (rule 5)
    def _version(self, key):
        with self._lock:
            return self._versions.get(key, 0)

    def _invalidate(self, key):
        """Count an invalidation and delete the key, atomically."""
        with self._lock:
            self._versions[key] = self._versions.get(key, 0) + 1
            self._data.pop(key, None)

    def _put(self, key, value, ttl):
        """Count an invalidation and store the new value, atomically. Returns the new version."""
        with self._lock:
            version = self._versions.get(key, 0) + 1
            self._versions[key] = version
            self._set_locked(key, value, ttl, self.clock())
            return version

    def _set_if_version(self, key, value, ttl, version):
        """Store the value only if no invalidation happened since `version` was read."""
        with self._lock:
            if self._versions.get(key, 0) != version:
                return False
            self._set_locked(key, value, ttl, self.clock())
            return True


class _Flight:
    """One in-progress load of a key; other callers wait on `done` and share its outcome."""

    __slots__ = ("done", "value", "error", "token")

    def __init__(self, token):
        self.done = threading.Event()
        self.value = None
        self.error = None
        self.token = token


class TieredCache:
    """One application server's cache: L1 (in process) -> L2 (SharedStore) -> loader."""

    def __init__(self, loader, store, clock=time.monotonic, l1_size=128, l1_ttl=5.0, l2_ttl=60.0,
                 negative_ttl=10.0):
        self.stats = {"l1_hits": 0, "l2_hits": 0, "loads": 0, "negative_hits": 0}
        self.last_tier = None
        self.loader = loader
        self.store = store
        self.clock = clock
        self.l1_size = l1_size
        self.l1_ttl = l1_ttl
        self.l2_ttl = l2_ttl
        self.negative_ttl = negative_ttl
        self._l1 = OrderedDict()        # key -> (value, expires_at)
        self._gen = {}                  # key -> invalidations this server has heard about
        self._flights = {}              # key -> _Flight for loads in progress
        self._lock = threading.Lock()
        store.subscribe(self._on_invalidate)

    # ------------------------------------------------------------ helpers (lock held)
    def _token(self, key):
        return (self._gen.get(key, 0), self.store._version(key))

    def _l1_put(self, key, value):
        ttl = self.l1_ttl if value is not None else min(self.l1_ttl, self.negative_ttl)
        if self.l1_size <= 0 or ttl <= 0:
            self._l1.pop(key, None)
            return
        if key in self._l1:
            self._l1.move_to_end(key)
        elif len(self._l1) >= self.l1_size:
            self._l1.popitem(last=False)                 # evict the least recently used entry
        self._l1[key] = (value, self.clock() + ttl)

    def _hit(self, tier, value):
        self.stats["l1_hits" if tier == "L1" else "l2_hits"] += 1
        if value is None:
            self.stats["negative_hits"] += 1
        self.last_tier = tier

    def _on_invalidate(self, key):
        """Subscriber callback: another server (or this one) invalidated or wrote `key`."""
        try:
            hash(key)
        except TypeError:
            return
        with self._lock:
            self._l1.pop(key, None)
            self._gen[key] = self._gen.get(key, 0) + 1
            self._flights.pop(key, None)     # new readers must not join a load that started earlier

    # ------------------------------------------------------------------ public API
    def get(self, key):
        now = self.clock()
        with self._lock:
            entry = self._l1.get(key)
            if entry is not None:
                if now < entry[1]:
                    self._l1.move_to_end(key)
                    self._hit("L1", entry[0])
                    return entry[0]
                del self._l1[key]
            token = self._token(key)
        value = self.store.get(key)
        if value is not MISSING:
            with self._lock:
                self._hit("L2", value)
                if self._token(key) == token:            # not invalidated while we read L2
                    self._l1_put(key, value)
            return value
        return self._load(key)

    def _load(self, key):
        with self._lock:
            flight = self._flights.get(key)
            leader = flight is None
            if leader:
                flight = self._flights[key] = _Flight(self._token(key))
                self.stats["loads"] += 1
        if not leader:                                    # single flight: wait for the leader
            flight.done.wait()
            with self._lock:
                self.last_tier = "loader"
            if flight.error is not None:
                raise flight.error
            return flight.value
        try:
            value = self.loader(key)
        except BaseException as exc:                      # share the error, cache nothing
            flight.error = exc
            with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]
            flight.done.set()
            raise
        flight.value = value
        try:
            self._install(key, value, flight.token)
        finally:
            with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]
                self.last_tier = "loader"
            flight.done.set()
        return value

    def _install(self, key, value, token):
        """Write a loaded value (or a negative entry) to L2 and L1, unless it became stale."""
        ttl = self.negative_ttl if value is None else self.l2_ttl
        self.store._set_if_version(key, value, ttl, token[1])       # atomic check-and-set
        with self._lock:
            if self._token(key) == token:
                self._l1_put(key, value)

    def put(self, key, value) -> None:
        ttl = self.negative_ttl if value is None else self.l2_ttl
        version = self.store._put(key, value, ttl)       # counts as an invalidation (rule 5)
        self.store.publish(key)                           # every L1 copy is dropped
        with self._lock:
            if self.store._version(key) == version:
                self._l1_put(key, value)

    def invalidate(self, key) -> None:
        with self._lock:
            self._l1.pop(key, None)
            self._gen[key] = self._gen.get(key, 0) + 1
            self._flights.pop(key, None)
        self.store._invalidate(key)                       # count the invalidation + delete from L2
        self.store.publish(key)                           # every other server drops its L1 copy


# ========================================== Part B: an error-bounded learned index
class LearnedIndex:

    def __init__(self, keys, eps=32, buffer_limit=256):
        self.segments = []
        self.last_probes = 0
        self.retrains = 0
        if eps < 0:
            raise ValueError("eps must be >= 0")
        self.eps = int(eps)
        self.buffer_limit = max(1, int(buffer_limit))
        self._keys = sorted(set(keys))
        self._buffer = []
        self._starts = []
        self._build()

    def _build(self):
        """Greedy cone: grow each segment while one slope keeps every key within eps."""
        keys, eps = self._keys, self.eps
        segments, starts = [], []
        n, i = len(keys), 0
        while i < n:
            k0 = keys[i]
            lo_slope, hi_slope = 0.0, math.inf
            j = i + 1
            while j < n:
                dx = keys[j] - k0
                dy = j - i
                new_lo = max(lo_slope, (dy - eps) / dx)
                new_hi = min(hi_slope, (dy + eps) / dx)
                if new_lo > new_hi:
                    break
                lo_slope, hi_slope = new_lo, new_hi
                j += 1
            slope = 0.0 if j == i + 1 else (lo_slope + hi_slope) / 2
            segments.append((k0, i, slope))
            starts.append(k0)
            i = j
        self.segments, self._starts = segments, starts

    def predict(self, key) -> int:
        n = len(self._keys)
        if n == 0:
            return 0
        s = max(0, bisect.bisect_right(self._starts, key) - 1)
        k0, p0, slope = self.segments[s]
        p = p0 + round(slope * (key - k0))
        return min(n - 1, max(0, p))

    def lookup(self, key):
        keys = self._keys
        n = len(keys)
        if n == 0:
            self.last_probes = 0
            return None
        p = self.predict(key)
        lo, end = max(0, p - self.eps), min(n, p + self.eps + 1)
        if end - lo == 1:                                 # eps = 0: one comparison is enough
            self.last_probes = 1
            return lo if keys[lo] == key else None
        probes, hi = 0, end
        while lo < hi:                                    # lower bound inside the window only
            mid = (lo + hi) // 2
            probes += 1
            if keys[mid] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < end:
            probes += 1
            found = keys[lo] == key
        else:
            found = False
        self.last_probes = probes
        return lo if found else None

    def contains(self, key) -> bool:
        for arr in (self._keys, self._buffer):
            i = bisect.bisect_left(arr, key)
            if i < len(arr) and arr[i] == key:
                return True
        return False

    def insert(self, key) -> None:
        if self.contains(key):                            # duplicates are ignored
            return
        bisect.insort(self._buffer, key)
        if len(self._buffer) >= self.buffer_limit:
            self._keys = list(heapq.merge(self._keys, self._buffer))
            self._buffer = []
            self._build()
            self.retrains += 1

    def range(self, lo, hi) -> list:
        parts = []
        for arr in (self._keys, self._buffer):
            parts.append(arr[bisect.bisect_left(arr, lo):bisect.bisect_left(arr, hi)])
        return list(heapq.merge(*parts))

    def __len__(self) -> int:
        return len(self._keys) + len(self._buffer)


# ======================================================== Part C: a simple recommender
def item_similarity(interactions, a, b) -> float:
    """Cosine similarity of the sets of users who bought a and b."""
    buyers_a, buyers_b = set(), set()
    for user, item in interactions:
        if item == a:
            buyers_a.add(user)
        if item == b:
            buyers_b.add(user)
    if not buyers_a or not buyers_b:
        return 0.0
    return len(buyers_a & buyers_b) / math.sqrt(len(buyers_a) * len(buyers_b))


def recommend(interactions, user, n=5) -> list:
    """Items the user has not bought, by summed similarity, then filled with popular items."""
    if n <= 0:
        return []
    buyers = {}                                           # item -> set of users (duplicates count once)
    for u, item in interactions:
        buyers.setdefault(item, set()).add(u)
    bought = {item for item, users in buyers.items() if user in users}

    scores = {}
    for j, buyers_j in buyers.items():
        if j in bought:
            continue
        total = 0.0
        for i in bought:                                  # same formula as item_similarity(i, j)
            buyers_i = buyers[i]
            common = len(buyers_i & buyers_j)
            if common:
                total += common / math.sqrt(len(buyers_i) * len(buyers_j))
        if total > 0:
            scores[j] = total
    # round so that equal sums reached in a different order still tie and sort by name
    result = sorted(scores, key=lambda j: (-round(scores[j], 12), j))[:n]

    if len(result) < n:                                   # fill with the most popular items
        chosen = set(result)
        popular = sorted((j for j in buyers if j not in bought and j not in chosen),
                         key=lambda j: (-len(buyers[j]), j))
        result.extend(popular[:n - len(result)])
    return result
