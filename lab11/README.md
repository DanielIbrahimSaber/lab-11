# Lab 11 - Multi-Tier Caching and Modern Database Systems

Week 11 is about the layers around and beside the database engine. Students build a read path
of three caches (in-process, Redis, and the database buffer pool), find out where each one
breaks, and put a CDN in front of static content. They then measure four newer kinds of
system against the classic ones: serverless against provisioned databases, time-series storage
against a row table, learned indexes against a B+tree, and an item-to-item recommender against
a popularity list. A monitoring dashboard ties it together by showing a cache failure as it
happens. A second part repeats the key experiments on a real Redis server in front of the
course PostgreSQL.

## Learning outcomes

By the end of the lab, students should be able to:

- Build cache-aside, write-through, and write-behind paths, and say what each risks: stale
  data, lost writes, or slower writes.
- Explain why a cache in front of the database lowers the database's own buffer hit ratio, and
  why that is expected.
- Name and fix the classic cache failures: stale L1 copies on other servers, the delete/set
  race, the stampede on a hot key, and synchronized expiry.
- Read HTTP caching headers (`max-age`, `s-maxage`, `no-cache`, `private`, `ETag`, `Vary`,
  `stale-while-revalidate`) and predict what a CDN edge will do with each.
- Benchmark serverless and provisioned databases on latency percentiles, cold starts, and
  cost, and explain why serverless applications need a connection pooler.
- Explain how time-series engines use chunks, columnar compression, continuous aggregates, and
  chunk-level retention.
- Compare a learned index with a B+tree on lookup work and size, and say when the model fails.
- Build and evaluate an item-to-item collaborative filter, and serve it through a cache.
- Instrument a service with counters and histograms, estimate percentiles from buckets, write
  alert rules, and read a dashboard during an incident.

## How this lab fits the course

Lab 4 built a buffer manager and compared index structures, so this lab treats the buffer pool
as the lowest cache tier and the B+tree as the baseline for learned indexes. Lab 8 made one
server durable; here a cache restart shows that data in a volatile tier must always be
rebuildable from the durable one. Lab 9's partitioning becomes the time chunks of a time-series
table, and its vector search returns as the retrieval half of a recommender. Lab 10 sharded a
document store; Redis is the key-value model of Lab 10 used as a cache.

After class, students complete the independent implementation practice.

## Part 1 - The multi-tier read path (`caching.py`)

Every request first tries the cheapest tier and falls through to the next one on a miss:

| Tier | Lab component | Latency in the model | Shared by |
|---|---|---|---|
| L1 | `LocalCache`: LRU dictionary inside the app process, short TTL | 0.001 ms | one app server |
| L2 | `MiniRedis`: TTLs, eviction policy, `SET NX`, `INCR`, publish/subscribe | 0.25 ms round trip | all app servers |
| L3 | `ProductDB` + `BufferPool`: index and heap pages through an LRU pool | 1.3 ms + pages | everyone |
| disk | a buffer pool miss | +1 ms per page | |

All latencies are a fixed model on a simulated clock, so every result can be reproduced exactly.

**Zipf benchmark** (20,000 products, 60,000 reads, a few products very popular):

| Tiers | mean ms | p99 ms | served by DB | buffer hit | DB queries |
|---|---|---|---|---|---|
| DB, 120 frames | 1.674 | 3.304 | 100% | 90.8% | 60,000 |
| DB, 4,000 frames | 1.318 | 1.308 | 100% | 99.7% | 60,000 |
| Redis + DB | 1.061 | 3.804 | 31.0% | 73.4% | 18,578 |
| L1 + Redis + DB | 0.954 | 3.805 | 31.0% | 73.4% | 18,585 |

Two results surprise people. First, a bigger buffer pool removes disk reads but not the query
cost, while Redis removes 69% of the queries. Second, with Redis in front, the **buffer hit
ratio drops** from 90.8% to 73.4%. The hot keys never reach the database any more, so it only
sees the cold tail. A lower tier's hit ratio has to be read together with the tiers above it.
p99 does not improve, because the slowest 1% are cold keys that miss every tier.

**Write paths.** `AppServer(write_mode=...)`:

- *Cache-aside (invalidate)*: update the database, then `DEL` the key. The next read reloads it.
- *Write-through*: update the database, then `SET` the new row. Reads never miss after a write,
  but every write pays two round trips.
- *Write-behind*: `SET` the cache now and queue the database write. Writes are fast, and
  `crash()` shows the cost: in the demo, 3 queued writes are lost.

**What goes wrong, and the fixes in the code:**

| Problem | Demo | Fix |
|---|---|---|
| Server b keeps an old row in its L1 after server a writes | b reads price 17 instead of 999 | publish the key on write; every server drops its L1 copy (`pubsub=True`); or keep L1 TTLs short |
| Delete/set race: a reader loads v1, a writer writes v2 and deletes, then the reader caches v1 | cache holds v1 until the TTL ends | leases (`LeaseCache`): the delete cancels the reader's lease, so its `SET` is refused |
| Stampede: a hot key expires and 200 requests miss at once | 200 database queries | single flight: `SET lock NX PX`, the others poll, 1 query; or refresh early with XFetch |
| Many keys cached together expire together | | `jittered_ttl()` spreads the expiry times |
| Cache full | | `allkeys-lru` evicts, `volatile-ttl` evicts the soonest-expiring key, `noeviction` refuses writes (OOM) |

XFetch refreshes a key *before* it expires, with a probability that grows as the expiry gets
closer (5 ms before expiry: 82.7% of requests; 100 ms before: 2.0%). The hot key is refreshed
by a few requests early, not by all of them at once when it expires.

## Part 2 - CDN-style caching for static content (`cdn.py`)

An edge cache decides from HTTP headers whether it may answer without asking the origin. The
demo sends requests one at a time and shows each decision:

| Request | Result | Why |
|---|---|---|
| `site.css`, then again | MISS, then HIT (12 ms instead of 160 ms) | `max-age=300` |
| `site.css` after 301 s | REVALIDATED | stale: the edge sends `If-None-Match`; a 304 has no body |
| `index.html` twice | MISS, REVALIDATED | `no-cache` means "store it, but check every time" |
| `/api/cart` | BYPASS | `private`: never in a shared cache |
| `app.js` with gzip, then br, then gzip | MISS, MISS, HIT | `Vary: Accept-Encoding` keeps one copy per encoding |
| `/feed.json` 61 s after caching | STALE (fast), then HIT | `stale-while-revalidate=30` answers at once and refreshes in the background |

**Deployments.** `site.css` has a fixed name, so after a deployment the edge keeps serving the
old file until `max-age` ends or someone purges it. `app.3f9a1c.js` has the hash of its
content in its name and is `immutable`: the new version is a new URL, and `index.html`
(revalidated on every visit) points to it. Put a fingerprint in the name of every static file;
then purging is only needed for mistakes.

**Origin shield.** Three regional edges in front of one shield: 6,000 requests cost the origin
60 requests (2.1 MB) instead of 693 (25.8 MB), and mean latency drops from 29.1 to 17.5 ms,
because an edge miss goes to the nearby shield instead of to the origin. It is the same
idea as Redis in front of the database: one shared tier between many small caches and the
expensive source.

## Part 3 - Serverless versus provisioned databases (`serverless.py`)

A discrete-event simulation of one hour of traffic. A provisioned database has fixed compute
(compute units, CU) that you pay for all the time. A serverless one scales between a minimum
and a maximum, can suspend to zero, and charges per CU-second at a higher price (round
teaching prices, $0.10 versus $0.16 per CU-hour).

| Workload | provisioned 1 CU | provisioned 4 CU | serverless 0-8 CU | serverless 1-8 CU |
|---|---|---|---|---|
| steady, 30 req/s | p99 27 ms, $0.10 | p99 20 ms, $0.40 | p99 27 ms, $0.16 | p99 27 ms, $0.16 |
| bursty, 2-minute bursts of 300 req/s | p50 **74 s** (overloaded), $0.10 | p99 23 ms, $0.40 | p95 25 ms, p99 5.7 s, $0.14 | p99 4.9 s, $0.22 |
| nightly, 5 requests | $0.10 | $0.40 | every request pays an 800 ms cold start, $0.05 | $0.16 |

How to read it:

- Size a provisioned database for the **peak**, not the average: 1 CU is cheap and fine on
  average, but it collapses during bursts.
- Serverless wins on cost when the load has idle gaps (bursty, nightly). The cost is cold
  starts (scale to zero) and a few seconds of queueing at the start of each burst, while
  added capacity comes online. That is why its p99 is in seconds even though its p95 is 25 ms.
- **Connections.** Serverless *applications* (one short-lived function per request) open a
  new connection per request: +30 ms each. During a burst they also exceed
  `max_connections`: 3,726 requests are refused. Look at the p99 too: refused requests do not
  appear in the latency figures, so errors can make a percentile look better than the service
  really is. A pooler solves both.

## Part 4 - Time-series storage (`timeseries.py`)

345,600 readings (40 devices, every 10 s, 24 hours) stored two ways:

| Layout | Size |
|---|---|
| row table + B-tree on ts | 24.88 MB |
| CSV text / CSV + zlib | 6.52 MB / 1.00 MB |
| hypertable: 22 compressed hourly chunks + 2 open ones | 0.37 MB + 2.07 MB |

A compressed chunk is 61 times smaller than the same rows uncompressed. Each chunk stores one
*segment* per device with its columns separate. Timestamps are stored as delta-of-delta with
run lengths, so 360 timestamps at a fixed 10 s interval take **7 bytes**. Values are stored as
fixed-point deltas in zigzag varints, about 1 byte each.

| Query | Row table reads | Hypertable reads |
|---|---|---|
| last 15 minutes, all devices | 3,600 rows, 0.19 MB | 3,600 rows, 0.19 MB (1 chunk scanned, 23 excluded) |
| one device, whole day | 345,600 rows, 17.97 MB | 36,720 rows, 1.51 MB (other devices' segments skipped) |
| all devices, hours 3-5 | 43,200 rows, 2.25 MB | 43,200 rows, 0.04 MB |

- **Continuous aggregate**: hourly averages materialized once; a second refresh processes
  0 chunks because nothing changed. The real-time query adds the newest hour from raw rows,
  and its result is identical to aggregating everything directly.
- **Retention**: `DELETE` visits and marks 259,200 dead rows (VACUUM must clean up later);
  `drop_chunks` removes 17 chunks without touching a row.

## Part 5 - Learned indexes versus a B+tree (`learned_index.py`)

Average comparisons per lookup and index size, 200,000 keys (the sorted data array, shared by
all of them, is not counted):

| Keys | B+tree (fanout 64) | one line | RMI, 1,000 leaves | PGM, eps 32 |
|---|---|---|---|---|
| sequential ids | 18.8 / 49.5 KB | 7.8 / 24 B (max error 52) | 3.4 / 31.3 KB | 9.1 / 0.1 KB (4 segments) |
| uniform | 18.8 / 49.6 KB | 9.7 (max error 193) | 5.2 / 31.3 KB | 13.4 / 1.8 KB |
| lognormal | 18.8 / 49.6 KB | 18.7 (max error 2.5 million) | 11.2 / 31.3 KB | 13.8 / 2.5 KB |
| clustered | 18.8 / 49.6 KB | 16.0 | 12.5 / 31.3 KB | 15.7 / 9.0 KB |

- A learned index models the *cumulative distribution* of the keys. When that is close to a
  line (ids, uniform keys), a tiny model replaces the whole tree. When it is not (lognormal,
  clusters), a single line is useless and the index needs more pieces.
- PGM's `eps` is a guarantee: every prediction is within `eps` positions. A smaller `eps` means
  more segments (85 KB at eps 4) and a shorter final search; a larger one means fewer segments
  (0.6 KB at eps 256). Total work is about log2(segments) + log2(2 eps), so it barely changes.
- The B+tree needs no assumptions and handles inserts. After 5,000 inserts (5%), the old PGM
  model is off by up to 4,996 positions. Learned indexes need a buffer and retraining, or
  gaps in the array (ALEX), to accept writes.

## Part 6 - A recommendation system prototype (`recommender.py`)

Item-to-item collaborative filtering on implicit feedback (12,060 interactions, 800 users,
300 items). Each user's most recent 20% of interactions are hidden for testing:

| Model | precision@10 | recall@10 | hit rate | coverage |
|---|---|---|---|---|
| popularity | 0.038 | 0.130 | 33.4% | 6.3% |
| item-kNN, k = 30 | 0.098 | 0.330 | 67.9% | 61.3% |
| item-kNN, k = 5 | 0.086 | 0.290 | 63.2% | 71.0% |

Popularity shows everyone the same 19 items. Item-kNN reaches 61% of the catalogue and finds
2.5 times as many hidden items. Users with no history fall back to the popularity list (cold
start). Serving 5,000 requests through Redis takes 830 model computations (83.4% hit ratio).
When a user buys something, their cached list is deleted, so the next request recomputes it
without the item they just bought.

## Part 7 - Performance monitoring dashboards (`monitoring.py`)

`monitoring.py` instruments a 300 request/s service with counters
(`app_requests_total{tier=...}`), a latency histogram, and gauges. It scrapes them every 10 s in
the Prometheus text format and turns differences between scrapes into rates. Percentiles are
estimated from histogram buckets the way `histogram_quantile()` does it. In steady state the
estimate says p99 = 0.49 ms while the exact value is 0.25 ms, because every value inside the
0.25-0.5 bucket is interpolated. Choose bucket bounds near the thresholds you alert on.

**The incident.** Redis restarts empty at minute 4:

| Time | Redis hit ratio | DB queries/s | p99 | Alert |
|---|---|---|---|---|
| minute 1-4 | 99.9% | 0 | 0.49 ms | |
| 4.2 | 21.1% | 106 | 3.88 ms | both pending |
| 4.5 | 65.1% | 46 | 3.79 ms | RedisHitRatioLow **firing** |
| 4.7 | 73.4% | 36 | 3.75 ms | ReadLatencyP99High **firing**, hit-ratio alert resolved |
| 7.0 | 95.7% | 6 | 1.85 ms | latency alert resolved |

The database buffer hit ratio falls at the same time (100% to about 80%): during the cold
start the database receives the whole key range, not just the hot keys. Rules have a `for`
duration, so a single bad scrape does not page anyone.

The script writes `labs/lab11/out/dashboard.html`: stat tiles, the four incident charts (move
the pointer over a chart to read every series at that moment, or open the table view), the
alert timeline, and summary tables of Parts 1, 3, 4, and 5. The page needs no network access.

## Part 8 - The same ideas on Redis and PostgreSQL (`live_demo.py`)

The *product page* query returns one product, its review summary, and the five best-rated
products in the same category. It aggregates 200,000 reviews, so it is worth caching. Results
on Docker Desktop for Windows:

| Mode | What it shows | Observed |
|---|---|---|
| `cache` | cache-aside over the product page, 600 Zipf reads | 32 ms per read without the cache, 16 ms with it (54% hit ratio when starting cold, 100% on a second pass); hit 0.95 ms, miss 32 ms |
| | invalidation | without `DEL` the cache shows the old price; with `DEL` on write it shows the new one |
| | a primary-key lookup | 0.94 ms, the same as one Redis round trip: caching it gains nothing |
| `stampede` | 40 threads, one expired hot key, a 0.2 s query | 40 database queries without a lock; 1 with `SET NX PX` |
| `tiers` | the same page from each tier | dict 0.3 µs, Redis 0.8-1.2 ms, PostgreSQL 30 ms; `EXPLAIN (BUFFERS)` shows every page as a shared_buffers hit |
| `connections` | 100 tiny queries | new connection each time 21 ms, reused connection 0.4 ms (53 times faster) |
| `timeseries` | plain table + B-tree versus daily partitions + BRIN | one hour: 3.4 ms versus 3.7 ms; the B-tree is 7.6 MB, a BRIN index 24 KB; dropping a day: `DELETE` 144 ms versus `DETACH` 1.3 ms |
| `recommend` | the co-occurrence query in SQL, cached | 9 ms from SQL, 0.6 ms from Redis |
| `metrics` | Redis `INFO` and `pg_stat_database` | the counters a dashboard scrapes |

Your numbers will differ. On Docker Desktop every round trip to a container costs about a
millisecond, which is why Redis and a primary-key lookup cost the same here. On Linux, or
inside the same network, both are faster, but the ratios hold. BRIN works only because the
readings were inserted in time order (`seed.sql` sorts them). Insert them device by device
and the index summarizes ranges that cover the whole day, so it cannot exclude anything.

## Files

| File | Purpose |
|---|---|
| `caching.py` | MiniRedis, buffer pool, L1, cache-aside / write-through / write-behind, leases, stampede, XFetch, Zipf benchmark |
| `cdn.py` | Origin, edge caches, origin shield, Cache-Control, ETag revalidation, Vary, stale-while-revalidate, purge |
| `serverless.py` | Discrete-event simulation of provisioned and serverless databases, cold starts, autoscaling, connections, cost |
| `timeseries.py` | Row table versus hourly chunks with columnar compression, continuous aggregates, retention |
| `learned_index.py` | B+tree, single linear model, two-stage RMI, PGM index, four key distributions |
| `recommender.py` | Item-to-item collaborative filtering, popularity baseline, precision/recall/coverage, cached serving |
| `monitoring.py` | Counters, gauges, histograms, Prometheus exposition, alert rules, the incident, the HTML dashboard |
| `test_lab11.py` | Offline checks for every module |
| `compose.lab11.yaml` | One Redis 7.4 server (port 6380), 64 MB, `allkeys-lru`, no persistence |
| `db/schema.sql`, `db/seed.sql`, `db/reset.sql` | The `lab11` schema: products, reviews, readings (plain and partitioned + BRIN), interactions |
| `live_demo.py` | The experiments on Redis and PostgreSQL |
| `requirements.txt` | redis-py, needed only for `live_demo.py` |
| `practice/` | After-class implementation assignment, public tests, and a benchmark that builds a dashboard |

## Run the offline examples

```powershell
.\.venv\Scripts\python.exe labs\lab11\caching.py
.\.venv\Scripts\python.exe labs\lab11\cdn.py
.\.venv\Scripts\python.exe labs\lab11\serverless.py
.\.venv\Scripts\python.exe labs\lab11\timeseries.py
.\.venv\Scripts\python.exe labs\lab11\learned_index.py
.\.venv\Scripts\python.exe labs\lab11\recommender.py
.\.venv\Scripts\python.exe labs\lab11\monitoring.py
.\.venv\Scripts\python.exe labs\lab11\test_lab11.py
```

`serverless.py` and `learned_index.py` take 10-15 seconds each. Open
`labs\lab11\out\dashboard.html` in a browser after `monitoring.py`.

## Run the Redis and PostgreSQL part

With the course PostgreSQL running, install redis-py once, start Redis, and create the Lab 11
schema:

```powershell
.\.venv\Scripts\python.exe -m pip install -r labs\lab11\requirements.txt
docker compose -f labs/lab11/compose.lab11.yaml up -d
Get-Content .\labs\lab11\db\schema.sql | docker compose --env-file .env -f infra/compose.yaml exec -T postgres psql -v ON_ERROR_STOP=1 -U csai302 -d csai302
Get-Content .\labs\lab11\db\seed.sql | docker compose --env-file .env -f infra/compose.yaml exec -T postgres psql -v ON_ERROR_STOP=1 -U csai302 -d csai302
```

Then run one mode at a time, or `--mode all` (about 45 seconds):

```powershell
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode cache
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode stampede
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode tiers
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode connections
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode timeseries
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode recommend
.\.venv\Scripts\python.exe labs\lab11\live_demo.py --mode metrics
```

To watch the cache from the server side, open a second terminal and run
`docker compose -f labs/lab11/compose.lab11.yaml exec redis redis-cli monitor` during `--mode cache`.
`db/reset.sql` drops only the `lab11` schema;
`docker compose -f labs/lab11/compose.lab11.yaml down` removes the Redis container.

## Home implementation practice

After class, complete [Practice 11](practice/README.md). Students build a two-tier cache with
single-flight loading, negative caching, and version-checked fills; an error-bounded learned
index that accepts inserts; and a small item-to-item recommender with short written questions. A
benchmark script runs their
code on fixed workloads and writes a dashboard of the results.

## Discussion

- Your product page is cached for 5 minutes. Marketing changes a price and asks why customers
  still see the old one. List three designs that fix it, and what each costs.
- Why does adding Redis make the database's buffer hit ratio *worse*, and why is that not a
  problem?
- When is write-behind acceptable? Name data you would and would not handle that way.
- A serverless database costs 60% more per CU-hour. At what average utilization of a provisioned
  instance does serverless become cheaper?
- Which of your own project's queries would benefit from a time-series layout, and which
  time-series feature (chunks, compression, aggregates, retention) matters most for them?
- A learned index beats the B+tree on your read-only data. What changes when the table starts
  receiving 1,000 inserts per second?
- Your dashboard's p99 is computed from buckets 0.5, 1, 2, 4, 8 ms, and the alert threshold is
  3 ms. What can go wrong?
