# Practice 11 — A cached catalogue service: two-tier cache, learned index, recommendations

## Scenario

An online shop runs several application servers. Each one keeps a small in-process cache (L1)
in front of a shared cache server (L2, like Redis), and both sit in front of a slow catalogue
database. Product ids are looked up through an index, and the product page shows "customers who
bought this also bought" suggestions. You will build these pieces yourself:

- **Part A**: the two-tier cache, correct under concurrency, invalidation, and missing keys.
- **Part B**: an error-bounded learned index that also accepts inserts.
- **Part C**: a simple item-to-item recommender, plus short questions about it.

A provided benchmark (`benchmark.py`) runs your code on fixed workloads and writes a dashboard of
the results, which you submit with your report.

This is an in-memory teaching implementation. Use only the Python standard library. You may
read the Lab 11 files for ideas, but write your own code in `student.py`; do not import the lab
modules.

## Files and API

Implement the following in `student.py`:

```python
MISSING = object()                       # "no entry" marker returned by SharedStore.get

class SharedStore:                       # the L2 tier, shared by all app servers
    def __init__(self, clock=time.monotonic, max_keys: int | None = None): ...
    def get(self, key): ...              # value, or MISSING
    def set(self, key, value, ttl: float | None = None) -> None: ...
    def delete(self, key) -> bool: ...
    def subscribe(self, callback) -> None: ...
    def publish(self, message) -> None: ...

class TieredCache:                       # one per app server
    stats: dict                          # {"l1_hits", "l2_hits", "loads", "negative_hits"}
    last_tier: str | None                # "L1", "L2", or "loader" for the last get()
    def __init__(self, loader, store: SharedStore, clock=time.monotonic, l1_size=128,
                 l1_ttl=5.0, l2_ttl=60.0, negative_ttl=10.0): ...
    def get(self, key): ...
    def put(self, key, value) -> None: ...
    def invalidate(self, key) -> None: ...

class LearnedIndex:
    segments: list                       # one entry per linear segment, any representation
    last_probes: int                     # keys compared by the last lookup's final search
    retrains: int
    def __init__(self, keys, eps: int = 32, buffer_limit: int = 256): ...
    def predict(self, key) -> int: ...
    def lookup(self, key) -> int | None: ...
    def contains(self, key) -> bool: ...
    def insert(self, key) -> None: ...
    def range(self, lo, hi) -> list: ...
    def __len__(self) -> int: ...

def item_similarity(interactions, a, b) -> float: ...
def recommend(interactions, user, n: int = 5) -> list[str]: ...
```

Keep these names and signatures. Explain any representation choices in your `results.md`.

## Part A — The two-tier cache

### `SharedStore`

- `set(key, value, ttl)` stores a value; with a `ttl` in seconds the entry expires `ttl` seconds
  after the call, measured with the injected `clock()`. `set` without a TTL never expires.
  Setting an existing key replaces its value and TTL.
- `get(key)` returns the value, or `MISSING` if the key is absent or expired. A stored `None` is
  a real value and must come back as `None`.
- With `max_keys`, inserting a new key into a full store evicts the **least recently used** key
  (both `get` and `set` count as a use). Expired keys never count against the limit.
- `delete(key)` returns whether a live entry was removed.
- `subscribe(callback)` registers a function; `publish(message)` calls every registered
  callback with the message, in registration order.
- All methods must be safe to call from several threads at once.

### `TieredCache`

`loader(key)` reads the database. It returns the value, or `None` when the key does not exist
in the database; it may also raise an exception. The cache must:

1. **Read path.** `get(key)` checks L1 (this instance's LRU dictionary of at most `l1_size`
   entries, each valid for `l1_ttl` seconds), then L2 (the `store`), then calls `loader`. A
   value found in L2 is copied into L1. A loaded value is written to L2 with `l2_ttl` and to L1.
   Set `last_tier` and count `l1_hits`, `l2_hits`, and `loads` (calls to `loader`).
2. **Negative caching.** When `loader` returns `None`, cache that fact for `negative_ttl`
   seconds in both tiers, so repeated lookups of a missing product do not reach the database.
   Return `None` and count a hit on a cached negative result as `negative_hits` (in addition to
   the hit of the tier that answered).
3. **Single flight.** If several threads call `get(key)` for the same missing key at the same
   time, `loader(key)` runs **once**; the other threads wait for it and return the same value.
   Different keys load in parallel. If `loader` raises, every waiting caller gets the same
   exception, nothing is cached, and the next `get` tries the loader again.
4. **Invalidation across servers.** `invalidate(key)` removes the key from this instance's L1
   and from L2, and publishes the key through `store` so that every other `TieredCache` on the
   same store drops it from its L1.
5. **No stale fills.** A load that started **before** an `invalidate(key)` (on any instance)
   must not put its result into L1 or L2 when it finishes, because the database changed while
   it was reading. The callers of that load still receive the value it read. The next `get`
   loads again.
6. **Write-through.** `put(key, value)` writes the value to L2 (with `l2_ttl`) and to this
   instance's L1, and invalidates the key in every other instance's L1. It also counts as an
   invalidation for rule 5.

## Part B — An error-bounded learned index

`LearnedIndex(keys, eps)` receives distinct integer keys (in any order) and builds a piecewise
linear model of their positions in sorted order:

- `segments` must guarantee that `predict(key)` is within `eps` of the true position of
  **every** key in the trained array. Use the greedy shrinking-cone method from the lab or any
  other method with the same guarantee. Fewer segments is better: 200,000 sequential ids
  (`range(200_000)`) must give exactly 1 segment, and the public tests check that lognormal keys
  give far fewer segments than a B+tree has leaves.
- `lookup(key)` returns the key's position in the sorted list of **trained** keys, or `None`
  for a key that is not there (including keys that are only in the insert buffer). Its final
  search compares only keys inside `[predict(key) - eps, predict(key) + eps]`; set
  `last_probes` to the number of keys it compared there (at most `ceil(log2(2*eps + 1)) + 1`).
  Finding the segment does not count as probes.
- `insert(key)` adds a new key to a sorted insert buffer (a duplicate of a stored key is
  ignored). When the buffer reaches `buffer_limit` keys, merge it into the trained keys and
  rebuild the segments (`retrains` += 1).
- `contains(key)` searches both the trained keys and the buffer. `range(lo, hi)` returns all
  stored keys `k` with `lo <= k < hi` in ascending order, from both. `len()` counts both.
- An empty key list is allowed: every lookup misses until keys are inserted.

## Part C — A simple recommender

`interactions` is a list of `(user, item)` pairs: the user bought the item. A pair that appears
twice counts once. Use only these two functions; no classes are needed.

- `item_similarity(interactions, a, b)` returns the cosine similarity of the two items' sets of
  buyers: `|buyers(a) & buyers(b)| / sqrt(|buyers(a)| * |buyers(b)|)`. It is `0.0` if either item
  has no buyers, and `1.0` for an item with itself.
- `recommend(interactions, user, n)` returns at most `n` items the user has **not** bought:
  1. Score every other item `j` as the sum of `item_similarity(i, j)` over the items `i` the user
     bought. Keep the items with a score above 0, highest score first; break ties by item name.
  2. If that gives fewer than `n` items, fill the list with the most popular items the user has
     not bought and that are not already in it (most buyers first, ties by item name). A user
     with no purchases therefore gets the most popular items.

### Part C questions

Answer these in a section of `results.md` titled "Part C questions". Two to five sentences each.

1. Using the example in `test_student.py`, compute `item_similarity` for `laptop` and `mouse` by
   hand, showing the buyer sets, and check that your code gives the same number.
2. Your recommender never suggests an item the user already bought. Name a kind of shop where
   that rule is wrong, and say how you would change the code for it.
3. What does your code recommend to a brand-new user, and can it ever recommend a brand-new item
   that nobody has bought yet? Why?
4. The product page reads recommendations on every visit. Where would you cache them using your
   Part A cache, which key would you use, and when must a cached list be invalidated?
5. The popular-items fallback shows everyone the same few products. What is this effect called,
   and what is one way to reduce it?

## Required cases to reason about

1. A cold `get` that misses both tiers, then the same key from a second app server: which tier
   answers each time, and why the second server never calls the loader.
2. 32 threads asking for the same missing key while the loader takes 0.2 s: number of loader
   calls, with and without single flight. Then the same with a loader that raises.
3. The stale-fill race: a load starts, another server calls `invalidate`, the load finishes.
   Show the order of events and the cache contents afterwards, with and without rule 5.
4. A product that does not exist, looked up 1,000 times: loader calls with and without negative
   caching, and what happens when the product is created during the `negative_ttl`.
5. Your learned index on sequential, uniform, and lognormal keys for two values of `eps`:
   segments, average `last_probes`, and how both compare with `log2(n)` for binary search.

## Tests, benchmark, and submission

Run the public tests from the repository root:

```powershell
.\.venv\Scripts\python.exe labs\lab11\practice\test_student.py
```

Then run the benchmark. It needs your finished `student.py`, takes under a minute, and writes
`labs\lab11\practice\out\practice_dashboard.html`:

```powershell
.\.venv\Scripts\python.exe labs\lab11\practice\benchmark.py
```

Add at least five original tests in `test_extra.py`: one for an LRU eviction order in
`SharedStore`, one with a loader that fails and then succeeds, one for a stale fill started on a
different instance from the one that invalidates, one for a learned-index edge case of your
choice, and one where a `put` on one server is read from another server. Do not
modify `test_student.py`.

Submit these files:

- Your implementation in `student.py`.
- Your original tests in `test_extra.py`.
- `practice_dashboard.html` produced by the benchmark.
- `results.md`: a table of the five required cases with observed outcomes; the answers to the
  Part C questions; the benchmark's numbers with a short interpretation of each table; the
  invariants your cache keeps (what can never be stale, and for how long something can be); a
  comparison of your learned index with the lab's B+tree; known simplifications; and brief
  evidence from your test runs.
