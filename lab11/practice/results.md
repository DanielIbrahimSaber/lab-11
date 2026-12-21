# Practice 11: results

Two-tier cache (Part A), error-bounded learned index (Part B), and item-to-item recommender
(Part C), all in `student.py`. They use only the Python standard library and do not import the
lab modules. Only `student.py` was edited. `test_extra.py` and this report are new files, and
`test_student.py`, `benchmark.py` and the lab modules are unchanged.

Commands (run from the repository root; the numbers below come from Python 3.13):

```
python labs/lab11/practice/test_student.py    -> Ran 19 tests ... OK
python labs/lab11/practice/test_extra.py      -> Ran 5 tests ... OK
python labs/lab11/practice/benchmark.py       -> writes labs/lab11/practice/out/practice_dashboard.html
```

## 1. Representation choices

**SharedStore**
- Entries are kept in an `OrderedDict` in LRU order: `key -> (value, expires_at or None, seq)`.
  `get` and `set` move a key to the most-recently-used end. A full store evicts from the other
  end.
- A min-heap of `(expires_at, seq, key)` lets a full store drop every expired key before it
  evicts anything, so expired keys never count against `max_keys`. Heap items left over from a
  replaced value are skipped by comparing `seq`.
- One lock guards everything. `publish` copies the subscriber list under the lock, then calls
  the callbacks outside it, in registration order, so a callback can use other locks without
  deadlocking.
- The store also counts invalidations per key in `_versions`. The private helpers
  `_invalidate`, `_put` and `_set_if_version` do "count + delete", "count + set" and
  "set only if no invalidation since version v" atomically under the store lock. This is how
  rule 5 holds across servers.

**TieredCache**
- L1 is an `OrderedDict` of `key -> (value, expires_at)` with at most `l1_size` entries.
- A cached `None` is a negative entry ("product does not exist"), because `None` is exactly what
  the loader returns for a missing product. It is kept for `negative_ttl` in L2 and for
  `min(l1_ttl, negative_ttl)` in L1. Every L1 entry is limited by `l1_ttl`, so a server with L1
  turned off (`l1_ttl = 0`, as in the benchmark) caches nothing in L1, negative entries
  included.
- Single flight uses `_flights`, a dict of `key -> _Flight`. A `_Flight` holds a
  `threading.Event`, the loaded value or the exception, and a token. Only the first caller
  (the leader) runs the loader; the other callers wait on the event and return the same value
  or raise the same exception. A failed flight is removed without caching anything.
- Each load and each L2 read takes a token: (invalidations this server has heard about, the
  store's version of the key). A loaded value goes into L2 only through
  `_set_if_version(token)`, and into L1 or from L2 into L1 only if the token is unchanged.
- `invalidate` and `put` publish the key. Every server, this one included, then drops the key
  from L1, bumps its own counter, and detaches any load in progress for that key. A request
  that arrives after the invalidation therefore starts a new load instead of joining one that
  read the old row.

**LearnedIndex**
- `segments` is a list of `(first_key, first_position, slope)`, and `_starts` holds the first
  keys so the segment can be found by binary search.
- Segments are built with the greedy shrinking cone from the lab. A segment grows while some
  slope keeps every key inside `±eps`, and the middle of the remaining slope range is used.
- `predict` rounds and clamps to `[0, n-1]`. This never moves a prediction away from a true
  position.
- `lookup` runs a lower-bound binary search only inside `[p-eps, p+eps]`, then does one
  equality check. For eps = 0 the window has one key, so it does a single comparison. The probe
  count is therefore at most `ceil(log2(2*eps+1)) + 1`.
- Inserts go into a sorted buffer, skipping duplicates. A full buffer is merged into the
  trained keys with `heapq.merge`, and the segments are rebuilt (`retrains += 1`).

**Recommender**
- Each call builds `item -> set(buyers)`, so repeated pairs count once. It uses the same cosine
  formula as `item_similarity`.
- Scores are sorted by `(-round(score, 12), item)`. Equal sums that were added up in a
  different order therefore still tie and are ordered by name.

## 2. Required cases

| # | Case | Observed with my cache | Without the protection (expected) | Why |
|---|---|---|---|---|
| 1 | Cold `get("p1")` on server A, then the same key on server B (twice) | A: `loader` (1 call, value written to L2 and A's L1). B: `L2`, then `L1`. Loader calls in total: **1**. B's stats: `l1_hits 1, l2_hits 1, loads 0`. | Without a shared L2, B would call the loader too. | A's load filled the shared L2, B found it there and copied it into its own L1, so B never reached the loader. |
| 2 | 32 threads ask for one missing key, loader takes 0.2 s | **1** loader call; 205 ms wall time; all 32 get `"v"`. | Plain cache-aside would make **32** loader calls in the same ~0.2 s, so 32x the database load for one key. | Single flight: the first caller loads, the other 31 wait on its event. |
| 2b | Same, but the loader raises | **1** loader call; all **32** callers get the same `TimeoutError`; nothing cached; the next `get` calls the loader again (call 2) and succeeds. | 32 calls, each failing on its own, all at the same moment. | The error is stored in the flight and re-raised to every waiter. The flight is then removed, and no negative entry is written. |
| 3 | Stale-fill race: A's load reads price 17, B changes the row to 777 and calls `invalidate`, then A's load finishes | Order: A misses both tiers and starts a load (token version 0) → the load reads 17 → B: version 0→1, L2 delete, publish (A drops L1 and detaches the flight) → the load returns 17 → `_set_if_version(0)` is refused, and the L1 check fails too. Afterwards L2 = `MISSING` and A's and B's L1 are empty. A's caller still gets 17, and the next `A.get` loads 777. | The late `set` would write 17 back into L2 after the delete. L2 would hold **17 for up to `l2_ttl` (60 s)**, and every server would copy it into L1. | The install is a check-and-set against the store's invalidation count, which every `invalidate` or `put` increments atomically with its delete or write. |
| 4 | Product "ghost" does not exist; 1,000 lookups | **1** loader call, **999** negative hits. | **1,000** loader calls, since a `None` result would never be cached. | `None` is cached for `negative_ttl` (10 s) in L2 and `min(l1_ttl, negative_ttl)` in L1. |
| 4b | "ghost" is created at t = 3 s (inside `negative_ttl`) | Without an invalidation, reads keep returning `None` until the negative entry expires (t = 10 s), then the loader returns "created". If the writer calls `invalidate` (or `put`) when it creates the product, the next read loads it immediately (2 loader calls in total). | Same staleness window, but 1,000 DB calls. | Negative entries follow the same rules as values: they expire by TTL, or are removed by `invalidate`/`put`. |
| 5 | Learned index, 200,000 keys | See below. | Binary search over all keys: `log2(n) = 17.6` comparisons. | Segments and probes depend on how linear the key distribution is and on eps. |

Case 5 (from `benchmark.py`; probes are the final search only):

| keys | eps | segments | avg probes | probe bound | log2(n) |
|---|---|---|---|---|---|
| sequential | 8 | 1 | 5.0 | 6 | 17.6 |
| sequential | 64 | 1 | 8.0 | 9 | 17.6 |
| uniform | 8 | 1,035 | 5.2 | 6 | 17.6 |
| uniform | 64 | 17 | 8.0 | 9 | 17.6 |
| lognormal | 8 | 1,037 | 5.2 | 6 | 17.6 |
| lognormal | 64 | 60 | 8.0 | 9 | 17.6 |

- Sequential ids fit one line for every eps.
- For random keys, a small eps needs many segments (about 1,000 at eps = 8) but each lookup
  searches only 17 keys. A large eps needs few segments (17 to 60 at eps = 64) and searches 129
  keys.
- The final search is always well under `log2(n)`. Finding the segment costs about
  `log2(segments)` more comparisons, which section 5 includes.

## 3. Benchmark results

```
== Cache, 40,000 requests on 4 servers
  L1 | L1 hits | L2 hits | loader calls | negative hits | stale reads
  off | 0.0% | 71.7% | 11,218 | 74 | 0
  50 entries | 27.5% | 44.2% | 11,217 | 74 | 0
  500 entries | 30.9% | 40.8% | 11,214 | 74 | 0

== Single flight
  case | loader calls | wall time
  32 threads, one cold key, 0.2 s loader | 1 | 205 ms

== Learned index
  keys | eps | segments | B+tree leaves | avg probes | log2(n) | build
  sequential | 8 | 1 | 3,125 | 5.0 | 17.6 | 0.04 s
  sequential | 64 | 1 | 3,125 | 8.0 | 17.6 | 0.04 s
  uniform | 8 | 1,035 | 3,125 | 5.2 | 17.6 | 0.12 s
  uniform | 64 | 17 | 3,125 | 8.0 | 17.6 | 0.12 s
  lognormal | 8 | 1,037 | 3,125 | 5.2 | 17.6 | 0.11 s
  lognormal | 64 | 60 | 3,125 | 8.0 | 17.6 | 0.12 s
  uniform + 5,000 inserts | 32 | 20 |  |  |  | 5 retrains
```

**Cache table.**
- **Stale reads are 0 for every configuration**, even though 1% of requests change a product
  and invalidate it. Each invalidation reaches every server's L1 and L2 before the next read.
- With L1 off, L2 answers 71.7% of reads. A 50-entry L1 takes 27.5% of reads off the shared L2
  (L2 drops to 44.2%), but the loader calls barely change (11,218 → 11,217). Database loads are
  decided by L2: it holds 2,000 of the 10,000 Zipf products, invalidations empty it, and its
  TTL is 120 s. L1 only saves L2 round trips.
- Going from 50 to 500 L1 entries adds only 3.4 points. The clock advances 0.01 s per request,
  so one 5 s L1 TTL covers only about 125 requests per server. An L1 larger than that cannot
  hold many live entries.
- The 74 negative hits are low because the 2% of reads for missing ids are spread over 500 ids
  across 400 simulated seconds. Only about 10% of repeats fall inside the 30 s
  `negative_ttl`.

**Single flight table.** 32 concurrent requests for a cold key caused one loader call, and the
whole burst took about one loader duration (205 ms for a 0.2 s loader).

**Chart (loader calls per 100 reads, L1 = 50).**
- The first window is cold: 52 loads per 100 reads. This falls to about 25–30 by t ≈ 60 s as
  the hot keys settle into L2.
- A bump to about 32 at t ≈ 131 s comes from the first L2 entries reaching `l2_ttl` = 120 s and
  being reloaded.
- The steady state (about 24–29 per 100 reads) is set by the L2 size limit and by the 1% of
  writes.

**Learned index table.**
- Sequential ids give exactly 1 segment.
- Uniform and lognormal keys need 1,035 and 1,037 segments at eps = 8 and only 17 and 60 at
  eps = 64. Every count is far below the 3,125 leaves of a 64-key B+tree.
- Average probes (5.0–5.2 at eps = 8, 8.0 at eps = 64) stay within the bound
  `ceil(log2(2eps+1)) + 1` and well below `log2(n) = 17.6`.
- A build takes 0.04–0.12 s for 200,000 keys.
- 5,000 inserts with a 1,000-key buffer caused 5 retrains and left 20 segments.

## 4. Invariants the cache keeps

1. **L2 never receives a value read before the latest invalidation or `put` of its key.**
   Installs are check-and-set against a per-key invalidation count that each
   `invalidate`/`put` increments atomically with its delete or write (case 3).
2. **After `invalidate(k)` or `put(k, v)` returns, no L1 on that store holds the old value.**
   Publishing is synchronous, and each subscriber drops `k` under its own lock. A load that
   started earlier can no longer install into any L1, because its token changed.
3. **A `get` that starts after an invalidation never returns data older than the
   invalidation.** It reads from a fresh load or from a value installed after the
   invalidation, and it never joins an older load.
4. **A failed load caches nothing**, and every caller waiting on it sees the error.

What can be stale, and for how long:

- **Callers of a load that raced an invalidation** get the value that load read, as rule 5
  allows. It is never cached.
- **A change made directly in the database without calling `invalidate`/`put`:**
  - L2 can serve the old value for up to `l2_ttl` (60 s).
  - An L1 copy taken from L2 just before L2 expires can live `l1_ttl` longer, so the worst case
    is `l2_ttl + l1_ttl` (65 s with the defaults).
  - A product created this way stays "missing" for up to `negative_ttl` (+ `min(l1_ttl,
    negative_ttl)` through an L1 copy).
- **Between the store-side delete and the delivery of the published message** (one function
  call in this in-process setup), another server's L1 can still answer from its old copy.

## 5. Learned index versus the lab's B+tree

These numbers use the lab's own key sets (`make_keys`, 200,000 keys) and its `BPlusTree` with 64
keys per leaf, over 5,000 random lookups. Comparisons count every key comparison:
segment search plus final search for my index, and all levels plus the leaf for the B+tree. I
ran this with a separate measurement script and did not change the lab files.

| keys | eps | segments | model size | comparisons per lookup | B+tree comparisons | B+tree size |
|---|---|---|---|---|---|---|
| sequential (5% ids deleted) | 32 | 4 | 0.1 KB | 9.1 | 18.8 | 49.5 KB, height 3 |
| uniform | 32 | 75 | 1.8 KB | 13.4 | 18.8 | 49.6 KB |
| lognormal | 32 | 105 | 2.5 KB | 13.8 | 18.8 | 49.6 KB |
| clustered | 32 | 383 | 9.0 KB | 15.7 | 18.8 | 49.6 KB |
| lognormal | 8 | 1,062 | 24.9 KB | 15.3 | 18.8 | 49.6 KB |
| lognormal | 64 | 61 | 1.4 KB | 14.0 | 18.8 | 49.6 KB |

**Read-only lookups.**
- The learned index does about 15–50% fewer comparisons than the B+tree and is 2 to 500 times
  smaller (at 24 bytes per segment).
- The gain is largest when the keys follow a line: sequential ids need 4 segments even with 5%
  of them deleted. It is smallest on clustered keys.
- Raising eps shrinks the model but moves work into the final search, so total comparisons
  level off at about 13–16 for random data.

**Updates are where the B+tree wins.** It absorbs an insert in place with a local split. The
learned index needs the insert buffer (which `lookup` cannot see) and an O(n) rebuild every
`buffer_limit` inserts: 5 rebuilds of 100,000+ keys (each well under 0.1 s here) for 5,000
inserts in the benchmark.

**Range scans** are similar for both structures: predict or descend to the start, then read
consecutive keys. A B+tree also gives guaranteed worst-case costs that do not depend on the data
distribution.

## Part C questions

**1. `item_similarity(laptop, mouse)` by hand.**
- buyers(laptop) = {u1, u2, u3}.
- buyers(mouse) = {u1, u2, u6}. u2 bought a mouse twice, but a repeated pair counts once.
- The intersection is {u1, u2}, so it has 2 users. The similarity is
  2 / sqrt(3 × 3) = 2/3 ≈ 0.6667.
- My code returns `0.6666666666666666`, the same value (`test_similarity` checks it with
  `assertAlmostEqual`).

**2. Where "never recommend a bought item" is wrong.** In a supermarket or grocery shop, and
for any consumables such as coffee, pet food, printer ink or contact lenses, the item a customer
bought last month is often exactly the one they want again. I would stop excluding bought items
that are marked as repeatable. Instead I would give them a re-purchase score that grows as the
time since the last purchase approaches that item's usual re-buy interval. Durable goods like
laptops would still be filtered out.

**3. New users and new items.**
- A brand-new user has no purchases, so every similarity score is 0. The code falls back to the
  most popular items, for example `["laptop", "mouse", "case"]` for `n = 3` in the test data.
- A brand-new item that nobody has bought can never be recommended. It does not appear in
  `interactions`, so it has no buyer set, no similarity to anything and no popularity count.
- This is the cold-start problem of collaborative filtering. Fixing it needs content
  information (category, description) or deliberate exploration slots for new items.

**4. Caching recommendations with the Part A cache.**
- Use a `TieredCache` whose loader computes the list, under the key `f"recs:{user}:{n}"`.
  Including a model version, such as `f"recs:v{model}:{user}:{n}"`, lets a nightly rebuild of
  the similarities switch every user to new lists at once.
- When the user buys something, their history changes, so call `invalidate` for that user's
  key at checkout (`put` could write the new list directly).
- Purchases by other users change the similarities only slowly. For those, rely on `l2_ttl`
  (for example an hour) or the version bump rather than invalidating everyone.
- An item that is deleted or out of stock should either be filtered out when the list is read,
  or cause the affected keys to be invalidated.

**5. Popular-items fallback.**
- This is **popularity bias**. It feeds on itself ("the rich get richer" or Matthew effect):
  popular items are shown more, so they are bought more and rank even higher, while long-tail
  items are never seen.
- One way to reduce it is to divide each candidate's score by a power of its popularity, so
  niche items can compete.
- Another is to reserve some slots for exploration: random or new items, or items from the
  user's categories, instead of the same global top-N for everyone.

## 6. Known simplifications

- **Everything runs in one process.** Publish/subscribe is synchronous and never loses a
  message. With real Redis pub/sub, messages can be lost while a server is disconnected, and
  `l1_ttl` would be the only backstop.
- **The rule 5 check-and-set relies on a version counter inside `SharedStore`.** On Redis this
  would be a Lua script or `WATCH`/`MULTI`, or a separate version key.
  - The counters are never evicted, so they grow with the number of distinct keys ever
    invalidated.
  - `TieredCache` relies on these helpers, so it needs this module's `SharedStore`.
- **L1 TTLs start when the value is copied into L1.** L1 does not know how much of the L2 TTL
  was left.
- **LRU is exact.** Redis approximates it by sampling.
- **One exception object is re-raised in every waiting thread**, so its traceback is not
  meaningful per thread.
- **LearnedIndex:**
  - The segment is found by a plain binary search over segment start keys; a real PGM index
    recurses. As the task says, this search is not counted as probes.
  - A retrain rebuilds everything in O(n).
  - Buffered keys have no position for `lookup` until the next retrain.
- **The recommender recomputes everything from the raw purchase list on every call.** That
  costs O(|interactions| + items × items bought) per call, with no precomputed similarity matrix
  and no top-k neighbour pruning. That is fine for a teaching data set but not for a real shop.

## 7. Evidence from test runs

```
$ python labs/lab11/practice/test_student.py
... 19 tests, all "ok" ...
Ran 19 tests in 0.922s
OK

$ python labs/lab11/practice/test_extra.py
test_learned_index_eps0_single_key_negative_and_huge_keys ... ok
test_loader_fails_then_succeeds ... ok
test_lru_eviction_order ... ok
test_put_on_one_server_is_read_on_another ... ok
test_stale_fill_started_on_another_instance ... ok
Ran 5 tests in 0.107s
OK
```
