"""A multi-tier read path: in-process cache -> Redis-like cache -> database buffer pool -> disk.

Everything runs on a simulated clock with a fixed latency model, so every number is
reproducible. `redis_demo.py` repeats the important experiments on a real Redis and PostgreSQL.

* MiniRedis: a key-value cache with TTLs, lazy and active expiry, an eviction policy
  (allkeys-lru, volatile-ttl, or noeviction), SET NX for locks, INCR, and publish/subscribe.
* BufferPool + ProductDB: a database whose every query reads index and heap pages through an
  LRU buffer pool; a page miss costs a disk read.
* Caching patterns: cache-aside, write-through, write-behind, and the invalidation problems
  each one has (stale L1 copies, the delete/set race, lost write-behind updates).
* Stampede protection: a hot key expires and 200 requests arrive together.
* A Zipf benchmark that compares DB-only, DB + Redis, and L1 + Redis + DB.

    python labs/lab11/caching.py
"""

from __future__ import annotations

import bisect
import math
import random
from collections import OrderedDict

# --------------------------------------------------------------------- latency model (ms)
L1_HIT_MS = 0.001          # a dictionary lookup inside the application process
REDIS_RTT_MS = 0.25        # one network round trip to the cache server
DB_RTT_MS = 0.30           # one network round trip to the database server
DB_CPU_MS = 1.00           # parse, plan, and run the product-page query (join + aggregate)
PAGE_HIT_MS = 0.002        # read a page that is already in the buffer pool
DISK_READ_MS = 1.0         # read a page from storage (network block storage, cold SSD)


class Clock:
    """Simulated time in milliseconds."""

    def __init__(self) -> None:
        self.now = 0.0

    def advance(self, ms: float) -> None:
        self.now += ms


def percentile(values, p: float) -> float:
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


class ZipfSampler:
    """Draws keys 0..n-1 where key k has weight 1/(k+1)^s. Small keys are the hot ones."""

    def __init__(self, n: int, s: float = 1.0, seed: int = 11) -> None:
        self.rng = random.Random(seed)
        total, self.cumulative = 0.0, []
        for k in range(n):
            total += 1.0 / (k + 1) ** s
            self.cumulative.append(total)
        self.total = total

    def sample(self) -> int:
        return bisect.bisect_left(self.cumulative, self.rng.random() * self.total)


# =========================================================================== MiniRedis
class OutOfMemory(Exception):
    """Raised by a noeviction cache that is full, as Redis answers OOM."""


class MiniRedis:
    """The parts of Redis that matter for caching.

    Redis evicts with an *approximate* LRU (it samples a few keys and evicts the oldest of the
    sample); this class uses an exact LRU so that results are easy to predict.
    """

    POLICIES = ("allkeys-lru", "volatile-ttl", "noeviction")

    def __init__(self, clock: Clock | None = None, max_keys: int | None = None,
                 policy: str = "allkeys-lru") -> None:
        if policy not in self.POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        self.clock = clock or Clock()
        self.max_keys = max_keys
        self.policy = policy
        self.data: OrderedDict[str, object] = OrderedDict()   # least recently used first
        self.expires: dict[str, float] = {}                   # key -> absolute expiry time (ms)
        self.channels: dict[str, list] = {}
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "expired": 0}

    # ---- expiry
    def _expired(self, key: str) -> bool:
        deadline = self.expires.get(key)
        if deadline is not None and self.clock.now >= deadline:
            self._remove(key)
            self.stats["expired"] += 1
            return True
        return False

    def _remove(self, key: str) -> None:
        self.data.pop(key, None)
        self.expires.pop(key, None)

    def active_expire_cycle(self, sample: int = 20) -> int:
        """Like Redis's background cycle: test keys that have a TTL and delete expired ones."""
        removed = 0
        for key in list(self.expires)[:sample]:
            removed += self._expired(key)
        return removed

    # ---- eviction
    def _make_room(self) -> None:
        while self.max_keys is not None and len(self.data) >= self.max_keys:
            if self.policy == "noeviction":
                raise OutOfMemory("OOM command not allowed when used memory > 'maxmemory'")
            if self.policy == "allkeys-lru":
                victim = next(iter(self.data))
            else:  # volatile-ttl: evict the key that would expire soonest; keys without TTL stay
                if not self.expires:
                    raise OutOfMemory("no volatile keys to evict")
                victim = min(self.expires, key=self.expires.get)
            self._remove(victim)
            self.stats["evictions"] += 1

    # ---- commands
    def get(self, key: str):
        if key not in self.data or self._expired(key):
            self.stats["misses"] += 1
            return None
        self.data.move_to_end(key)
        self.stats["hits"] += 1
        return self.data[key]

    def set(self, key: str, value, px: float | None = None, nx: bool = False) -> bool:
        """SET key value [PX ms] [NX]. Returns False when NX finds the key already present."""
        exists = key in self.data and not self._expired(key)
        if nx and exists:
            return False
        if not exists:
            self._make_room()
        self.data[key] = value
        self.data.move_to_end(key)
        if px is None:
            self.expires.pop(key, None)
        else:
            self.expires[key] = self.clock.now + px
        return True

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.data and not self._expired(key):
                removed += 1
            self._remove(key)
        return removed

    def incr(self, key: str, by: int = 1) -> int:
        value = self.get(key)
        if value is None:
            value = 0
        if not isinstance(value, int):
            raise TypeError("ERR value is not an integer")
        ttl = self.expires.get(key)
        self.set(key, value + by, px=None if ttl is None else ttl - self.clock.now)
        return value + by

    def pttl(self, key: str) -> float:
        """Milliseconds to live, -1 for no TTL, -2 for a missing key (Redis's PTTL)."""
        if key not in self.data or self._expired(key):
            return -2
        deadline = self.expires.get(key)
        return -1 if deadline is None else deadline - self.clock.now

    def subscribe(self, channel: str, callback) -> None:
        self.channels.setdefault(channel, []).append(callback)

    def publish(self, channel: str, message) -> int:
        for callback in self.channels.get(channel, []):
            callback(message)
        return len(self.channels.get(channel, []))

    def hit_ratio(self) -> float:
        total = self.stats["hits"] + self.stats["misses"]
        return self.stats["hits"] / total if total else 0.0


# ======================================================================= database tier
class BufferPool:
    """A fixed number of page frames with LRU replacement (Lab 4's buffer manager, simplified)."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.pages: OrderedDict[tuple, None] = OrderedDict()
        self.hits = self.reads = 0

    def access(self, page: tuple) -> float:
        """Touch one page and return its cost in ms."""
        if page in self.pages:
            self.pages.move_to_end(page)
            self.hits += 1
            return PAGE_HIT_MS
        self.reads += 1
        if len(self.pages) >= self.frames:
            self.pages.popitem(last=False)
        self.pages[page] = None
        return DISK_READ_MS

    def hit_ratio(self) -> float:
        total = self.hits + self.reads
        return self.hits / total if total else 0.0


class ProductDB:
    """A products table with a B-tree primary key. A lookup reads root, inner, leaf, heap page."""

    KEYS_PER_LEAF = 200
    ROWS_PER_PAGE = 40

    def __init__(self, n_rows: int, buffer_frames: int) -> None:
        self.rows = {k: {"id": k, "name": f"product-{k}", "price": 10 + k % 90, "version": 1}
                     for k in range(n_rows)}
        self.pool = BufferPool(buffer_frames)
        self.queries = 0

    def _pages(self, key: int) -> list[tuple]:
        leaf = key // self.KEYS_PER_LEAF
        return [("idx", "root"), ("idx", "inner", leaf // 100), ("idx", "leaf", leaf),
                ("heap", key // self.ROWS_PER_PAGE)]

    def select(self, key: int):
        """Return (row copy or None, cost in ms) including the network round trip."""
        self.queries += 1
        cost = DB_RTT_MS + DB_CPU_MS + sum(self.pool.access(p) for p in self._pages(key))
        row = self.rows.get(key)
        return (dict(row) if row else None), cost

    def update(self, key: int, **changes) -> float:
        self.queries += 1
        cost = DB_RTT_MS + DB_CPU_MS + sum(self.pool.access(p) for p in self._pages(key))
        row = self.rows[key]
        row.update(changes)
        row["version"] += 1
        return cost


# ===================================================================== the read path
class LocalCache:
    """Tier 1: a small LRU dictionary inside one application server, with an optional TTL."""

    def __init__(self, clock: Clock, capacity: int, ttl_ms: float | None = None) -> None:
        self.clock, self.capacity, self.ttl_ms = clock, capacity, ttl_ms
        self.items: OrderedDict = OrderedDict()   # key -> (value, expires_at)
        self.hits = self.misses = 0

    def get(self, key):
        item = self.items.get(key)
        if item is None or (item[1] is not None and self.clock.now >= item[1]):
            self.items.pop(key, None)
            self.misses += 1
            return None
        self.items.move_to_end(key)
        self.hits += 1
        return item[0]

    def put(self, key, value) -> None:
        if key not in self.items and len(self.items) >= self.capacity:
            self.items.popitem(last=False)
        expires = None if self.ttl_ms is None else self.clock.now + self.ttl_ms
        self.items[key] = (value, expires)
        self.items.move_to_end(key)

    def invalidate(self, key) -> None:
        self.items.pop(key, None)


class AppServer:
    """One application server: optional L1, optional shared Redis, and the shared database.

    Reads are cache-aside at every tier. `write_mode` chooses what happens on an update:
      * "invalidate"    update the database, then DEL the Redis key (cache-aside)
      * "write-through" update the database, then SET the new row in Redis
      * "write-behind"  SET Redis now and queue the database write; flush() applies the queue
    With `pubsub=True` every update is also published so that other servers drop their L1 copy.
    """

    def __init__(self, name: str, db: ProductDB, redis: MiniRedis | None = None,
                 l1: LocalCache | None = None, redis_ttl_ms: float | None = 60_000,
                 write_mode: str = "invalidate", pubsub: bool = False) -> None:
        self.name, self.db, self.redis, self.l1 = name, db, redis, l1
        self.redis_ttl_ms, self.write_mode, self.pubsub = redis_ttl_ms, write_mode, pubsub
        self.pending: list[tuple[int, dict]] = []   # write-behind queue (volatile)
        self.served = {"L1": 0, "Redis": 0, "DB": 0}
        if pubsub and redis is not None and l1 is not None:
            redis.subscribe("invalidate", lambda key: l1.invalidate(key))

    def get(self, key: int):
        """Return (row, latency in ms, tier that answered)."""
        if self.l1 is not None:
            row = self.l1.get(key)
            if row is not None:
                self.served["L1"] += 1
                return row, L1_HIT_MS, "L1"
        cost = L1_HIT_MS if self.l1 is not None else 0.0
        if self.redis is not None:
            cost += REDIS_RTT_MS
            row = self.redis.get(f"product:{key}")
            if row is not None:
                if self.l1 is not None:
                    self.l1.put(key, row)
                self.served["Redis"] += 1
                return row, cost, "Redis"
        row, db_cost = self.db.select(key)
        cost += db_cost
        if row is not None:
            if self.redis is not None:
                cost += REDIS_RTT_MS   # populate the cache (could be asynchronous)
                self.redis.set(f"product:{key}", row, px=self.redis_ttl_ms)
            if self.l1 is not None:
                self.l1.put(key, row)
        self.served["DB"] += 1
        return row, cost, "DB"

    def update(self, key: int, **changes) -> None:
        if self.write_mode == "write-behind":
            row = dict(self.redis.get(f"product:{key}") or self.db.select(key)[0])
            row.update(changes)
            row["version"] += 1
            self.redis.set(f"product:{key}", row, px=self.redis_ttl_ms)
            self.pending.append((key, changes))
        else:
            self.db.update(key, **changes)
            if self.redis is not None:
                if self.write_mode == "write-through":
                    self.redis.set(f"product:{key}", dict(self.db.rows[key]), px=self.redis_ttl_ms)
                else:
                    self.redis.delete(f"product:{key}")
        if self.l1 is not None:
            self.l1.invalidate(key)
        if self.pubsub and self.redis is not None:
            self.redis.publish("invalidate", key)

    def flush(self) -> int:
        """Apply queued write-behind updates to the database in one batch."""
        applied = 0
        for key, changes in self.pending:
            self.db.update(key, **changes)
            applied += 1
        self.pending.clear()
        return applied

    def crash(self) -> int:
        """The process dies: L1 and the write-behind queue are gone. Returns lost writes."""
        lost = len(self.pending)
        self.pending.clear()
        if self.l1 is not None:
            self.l1.items.clear()
        return lost


# ================================================================= the delete/set race
class LeaseCache:
    """Cache-aside with leases (Facebook memcache, NSDI 2013).

    A miss hands out a lease token. A delete cancels outstanding leases, so a reader that loaded
    the row *before* the write cannot install that old row *after* the delete.
    """

    def __init__(self, redis: MiniRedis) -> None:
        self.redis = redis
        self.next_token = 0

    def get_or_lease(self, key: str):
        value = self.redis.get(key)
        if value is not None:
            return value, None
        self.next_token += 1
        self.redis.set(f"lease:{key}", self.next_token)
        return None, self.next_token

    def set_with_lease(self, key: str, value, token: int) -> bool:
        if self.redis.get(f"lease:{key}") != token:
            return False
        self.redis.delete(f"lease:{key}")
        self.redis.set(key, value)
        return True

    def invalidate(self, key: str) -> None:
        self.redis.delete(key, f"lease:{key}")


def race_demo(use_leases: bool) -> str:
    """Reader misses and reads v1; writer writes v2 and deletes; reader then caches v1."""
    redis = MiniRedis()
    db = {"price": "v1"}
    leases = LeaseCache(redis)
    _, token = leases.get_or_lease("price")      # 1. reader: cache miss
    loaded = db["price"]                         # 2. reader: SELECT returns v1 (then pauses)
    db["price"] = "v2"                           # 3. writer: UPDATE to v2
    if use_leases:                               # 4. writer: invalidate
        leases.invalidate("price")
    else:
        redis.delete("price")
    if use_leases:                               # 5. reader resumes and fills the cache
        leases.set_with_lease("price", loaded, token)
    else:
        redis.set("price", loaded)
    return redis.get("price") or "(empty: next read loads v2)"


# ===================================================================== stampede
def simulate_stampede(n_requests: int = 200, spread_ms: float = 2.0, load_ms: float = 25.0,
                      protect: bool = False, poll_ms: float = 1.0) -> dict:
    """A hot key has just expired and n requests arrive within `spread_ms`.

    Unprotected, every request that arrives before the first reload finishes also misses and
    queries the database. Protected (single flight), the first request takes a lock with
    SET lock NX PX and reloads; the others poll the cache until the value appears.
    """
    clock = Clock()
    redis = MiniRedis(clock)
    arrivals = sorted(i * spread_ms / max(1, n_requests - 1) for i in range(n_requests))
    db_queries, latencies = 0, []
    fill_at = None          # time when the reloaded value lands in the cache
    for t in arrivals:
        cached = fill_at is not None and t >= fill_at
        if cached:
            latencies.append(REDIS_RTT_MS)
        elif not protect:
            db_queries += 1
            done = t + load_ms
            fill_at = done if fill_at is None else min(fill_at, done)
            latencies.append(load_ms + REDIS_RTT_MS)
        else:
            clock.now = t
            if redis.set("lock:hot", "me", px=load_ms * 4, nx=True):
                db_queries += 1
                fill_at = t + load_ms
                latencies.append(load_ms + 2 * REDIS_RTT_MS)
            else:   # poll until the value is there
                polls = math.ceil((fill_at - t) / poll_ms)
                latencies.append(polls * poll_ms + REDIS_RTT_MS)
    return {"db_queries": db_queries, "p50_ms": percentile(latencies, 50),
            "max_ms": max(latencies)}


def xfetch_should_refresh(now_ms: float, expiry_ms: float, recompute_ms: float, beta: float,
                          rng: random.Random) -> bool:
    """Probabilistic early refresh (Vattani et al., VLDB 2015).

    Refresh before the TTL ends with a probability that grows as expiry approaches and with the
    cost of recomputing, so one request (not all of them) refreshes a hot key early.
    """
    return now_ms - recompute_ms * beta * math.log(1.0 - rng.random()) >= expiry_ms


def jittered_ttl(base_ms: float, jitter: float, rng: random.Random) -> float:
    """Spread expiries so keys cached together do not all expire together."""
    return base_ms * (1 + rng.uniform(-jitter, jitter))


# ===================================================================== benchmark
def run_benchmark(config: str, n_keys: int = 20_000, n_requests: int = 60_000, write_every: int = 0,
                  buffer_frames: int = 120, redis_keys: int = 2_000, l1_keys: int = 200,
                  seed: int = 11) -> dict:
    """Replay one Zipf workload through one configuration of tiers."""
    clock = Clock()
    db = ProductDB(n_keys, buffer_frames)
    redis = MiniRedis(clock, max_keys=redis_keys) if config in ("redis", "l1+redis") else None
    l1 = LocalCache(clock, l1_keys, ttl_ms=5_000) if config == "l1+redis" else None
    app = AppServer("app1", db, redis, l1)
    sampler = ZipfSampler(n_keys, 1.0, seed)
    latencies = []
    for i in range(n_requests):
        key = sampler.sample()
        if write_every and i % write_every == 0:
            app.update(key, price=i % 100)
            continue
        _, cost, _ = app.get(key)
        latencies.append(cost)
        clock.advance(0.05)
    reads = len(latencies)
    return {
        "config": config,
        "mean_ms": sum(latencies) / reads,
        "p50_ms": percentile(latencies, 50),
        "p99_ms": percentile(latencies, 99),
        "L1": app.served["L1"] / reads,
        "Redis": app.served["Redis"] / reads,
        "DB": app.served["DB"] / reads,
        "buffer_hit": db.pool.hit_ratio(),
        "db_queries": db.queries,
        "evictions": redis.stats["evictions"] if redis else 0,
    }


def demo() -> None:
    print("== Zipf workload: 20,000 products, 60,000 reads (s = 1.0)")
    print(f"  {'tiers':<12}{'mean ms':>9}{'p50':>8}{'p99':>8}{'L1':>7}{'Redis':>7}{'DB':>7}"
          f"{'buf hit':>9}{'DB queries':>12}")
    for config, frames in (("db", 120), ("db", 4_000), ("redis", 120), ("l1+redis", 120)):
        r = run_benchmark(config, buffer_frames=frames)
        label = f"{config}/{frames}fr" if config == "db" else config
        print(f"  {label:<12}{r['mean_ms']:>9.3f}{r['p50_ms']:>8.3f}{r['p99_ms']:>8.3f}{r['L1']:>7.1%}"
              f"{r['Redis']:>7.1%}{r['DB']:>7.1%}{r['buffer_hit']:>9.1%}{r['db_queries']:>12,}")

    print("\n== Stale L1 copies: two app servers share Redis and the database")
    for pubsub in (False, True):
        clock = Clock()
        db, redis = ProductDB(100, 50), MiniRedis(clock)
        a = AppServer("a", db, redis, LocalCache(clock, 50, ttl_ms=10_000), pubsub=pubsub)
        b = AppServer("b", db, redis, LocalCache(clock, 50, ttl_ms=10_000), pubsub=pubsub)
        b.get(7)                       # b caches version 1 in its L1
        a.update(7, price=999)         # a writes; a's L1 and Redis are invalidated
        row, _, tier = b.get(7)
        print(f"  pubsub={pubsub!s:<5}  server b reads price={row['price']} from {tier}"
              f"{'  <- stale for up to the L1 TTL' if row['price'] != 999 else ''}")

    print("\n== Write-behind loses queued writes when the app server crashes")
    clock = Clock()
    db, redis = ProductDB(100, 50), MiniRedis(clock)
    app = AppServer("a", db, redis, write_mode="write-behind")
    for k in range(5):
        app.update(k, price=1)
    app.flush()
    for k in range(5, 8):
        app.update(k, price=1)
    print(f"  5 writes flushed, 3 queued; crash loses {app.crash()}; "
          f"DB has price=1 for {sum(db.rows[k]['price'] == 1 for k in range(8))} of 8 products")

    print("\n== The delete/set race in cache-aside")
    print(f"  plain delete : cache holds {race_demo(False)}  <- stale until the TTL ends")
    print(f"  with leases  : cache holds {race_demo(True)}")

    print("\n== Stampede: a hot key expires, 200 requests within 2 ms, reload takes 25 ms")
    for protect in (False, True):
        r = simulate_stampede(protect=protect)
        print(f"  single-flight={protect!s:<5}  DB queries={r['db_queries']:>3}  p50={r['p50_ms']:.2f} ms"
              f"  max={r['max_ms']:.2f} ms")
    rng = random.Random(1)
    shares = []
    for before in (200, 100, 50, 25, 5):
        early = sum(xfetch_should_refresh(60_000 - before, 60_000, 25, 1.0, rng) for _ in range(10_000))
        shares.append(f"{before} ms: {early / 100:.1f}%")
    print("  XFetch (recompute 25 ms, beta 1): share of requests that refresh early, by time left")
    print("    " + ", ".join(shares))

    print("\n== Eviction policies with room for 3 keys")
    for policy in MiniRedis.POLICIES:
        r = MiniRedis(max_keys=3, policy=policy)
        r.set("session", "s", px=1_000)
        r.set("config", "c")
        r.set("page", "p", px=60_000)
        r.get("session")
        try:
            r.set("new", "n")
            print(f"  {policy:<13} keeps {sorted(r.data)}")
        except OutOfMemory as exc:
            print(f"  {policy:<13} refuses the write: {exc}")


if __name__ == "__main__":
    demo()
