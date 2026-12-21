"""Lab 11 on real systems: Redis in front of the course PostgreSQL.

Modes (run from the repository root with the course .venv, after db/schema.sql and db/seed.sql):

    cache        cache-aside on the product-page query: latency with and without Redis, hit
                 ratio on a Zipf workload, invalidation on UPDATE, and TTL expiry
    stampede     40 threads ask for one expired hot key, without and with a SET NX lock
    tiers        the same read at each tier: Python dict, Redis, PostgreSQL shared buffers, and
                 the PostgreSQL buffer statistics (EXPLAIN BUFFERS, pg_statio, pg_stat_database)
    connections  a new connection per request (serverless functions) versus one reused connection
    timeseries   plain table + B-tree versus daily partitions + BRIN: sizes, pruning, retention
    recommend    item-to-item co-occurrence in SQL, top-10 lists cached in Redis
    metrics      Redis INFO and PostgreSQL statistics: the numbers a dashboard would plot
    all          every mode above
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path

try:
    import psycopg
except ModuleNotFoundError:
    psycopg = None
try:
    import redis
except ModuleNotFoundError:
    redis = None
try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")

from caching import ZipfSampler  # noqa: E402

CONNECTION = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": os.getenv("POSTGRES_PORT", "5432"),
    "dbname": os.getenv("POSTGRES_DB", "csai302"),
    "user": os.getenv("POSTGRES_USER", "csai302"),
    "password": os.getenv("POSTGRES_PASSWORD", ""),
}
REDIS_URL = os.getenv("LAB11_REDIS_URL", "redis://localhost:6380/0")

# Everything one product page needs: the product, its review summary, and the five best-rated
# products of the same category. The last part aggregates ~33,000 reviews, so the query costs
# tens of milliseconds: worth caching.
PRODUCT_PAGE = """
SELECT p.id, p.name, p.category, p.price::float AS price, s.reviews, s.rating, s.five_star,
       (SELECT json_agg(t) FROM (
            SELECT p2.id, round(avg(r2.rating), 2)::float AS rating
            FROM lab11.products p2 JOIN lab11.reviews r2 ON r2.product_id = p2.id
            WHERE p2.category = p.category AND p2.id <> p.id
            GROUP BY p2.id ORDER BY avg(r2.rating) DESC, count(*) DESC, p2.id LIMIT 5) t) AS top_in_category
FROM lab11.products p
CROSS JOIN LATERAL (SELECT count(*) AS reviews, round(avg(rating), 2)::float AS rating,
                           count(*) FILTER (WHERE rating = 5) AS five_star
                    FROM lab11.reviews WHERE product_id = p.id) s
WHERE p.id = %s
"""
PRICE_LOOKUP = "SELECT id, price::float FROM lab11.products WHERE id = %s"


def pg(autocommit: bool = True):
    if psycopg is None:
        raise RuntimeError("Psycopg 3 is missing; install the course requirements in the existing .venv")
    return psycopg.connect(**CONNECTION, autocommit=autocommit, connect_timeout=5)


def rds():
    if redis is None:
        raise RuntimeError("redis-py is missing: python -m pip install -r labs/lab11/requirements.txt")
    client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=5)
    client.ping()
    return client


def require_fixture(conn) -> None:
    if not conn.execute("SELECT to_regclass('lab11.products') IS NOT NULL").fetchone()[0]:
        raise RuntimeError("Lab 11 schema is missing; run db/schema.sql and db/seed.sql first")


def ms(seconds: float) -> str:
    if seconds < 1e-5:
        return f"{seconds * 1e6:7.2f} us"
    return f"{seconds * 1000:7.2f} ms"


def load_page(conn, product_id: int) -> dict | None:
    cur = conn.cursor(row_factory=psycopg.rows.dict_row)
    return cur.execute(PRODUCT_PAGE, (product_id,)).fetchone()


def cached_page(conn, r, product_id: int, ttl_s: int = 300) -> tuple[dict | None, bool]:
    """Cache-aside: GET; on a miss run the query and SET with a TTL. Returns (row, was_hit)."""
    key = f"lab11:page:{product_id}"
    raw = r.get(key)
    if raw is not None:
        return json.loads(raw), True
    row = load_page(conn, product_id)
    if row is not None:
        r.set(key, json.dumps(row), ex=ttl_s)
    return row, False


# ===================================================================== modes
def mode_cache() -> None:
    print("== Cache-aside on the product-page query (product, review summary, top 5 of its category)")
    r = rds()
    with pg() as conn:
        require_fixture(conn)
        for key in r.scan_iter("lab11:page:*"):
            r.delete(key)
        sampler, n = ZipfSampler(20_000, 1.1, 7), 600
        workload = [sampler.sample() for _ in range(n)]
        t0 = time.perf_counter()
        for pid in workload:
            load_page(conn, pid)
        db_only = time.perf_counter() - t0
        hits, lat_hit, lat_miss = 0, [], []
        t0 = time.perf_counter()
        for pid in workload:
            s = time.perf_counter()
            _, hit = cached_page(conn, r, pid)
            (lat_hit if hit else lat_miss).append(time.perf_counter() - s)
            hits += hit
        cached = time.perf_counter() - t0
        print(f"  {n:,} Zipf reads, database only : {db_only:6.2f} s  ({ms(db_only / n)} per read)")
        print(f"  {n:,} Zipf reads, cache-aside   : {cached:6.2f} s  ({ms(cached / n)} per read), "
              f"hit ratio {hits / n:.1%}")
        print(f"  median hit {ms(statistics.median(lat_hit))}, median miss {ms(statistics.median(lat_miss))}"
              f" (a miss pays the GET, the query, and the SET)")
        repeat = sum(cached_page(conn, r, pid)[1] for pid in workload)
        print(f"  the same {n:,} reads again with a warm cache: hit ratio {repeat / n:.1%}")
        t0 = time.perf_counter()
        for pid in workload[:300]:
            conn.execute(PRICE_LOOKUP, (pid,)).fetchone()
        pk = (time.perf_counter() - t0) / 300
        print(f"  for comparison, a primary-key lookup costs {ms(pk)}: about one Redis round trip, so caching")
        print("  it buys little here. Cache what is expensive to compute, not every query.")

        print("\n== Invalidation: UPDATE the price, then read through the cache")
        pid = workload[0]
        before, _ = cached_page(conn, r, pid)
        conn.execute("UPDATE lab11.products SET price = price + 1, updated_at = now() WHERE id = %s", (pid,))
        stale, hit = cached_page(conn, r, pid)
        print(f"  without invalidation: cache says {stale['price']} (hit={hit}), database says "
              f"{load_page(conn, pid)['price']}  <- stale until the TTL ends")
        r.delete(f"lab11:page:{pid}")                     # what the writer should do
        fresh, hit = cached_page(conn, r, pid)
        print(f"  after DEL on write  : cache says {fresh['price']} (hit={hit})")
        conn.execute("UPDATE lab11.products SET price = price - 1 WHERE id = %s", (pid,))
        r.delete(f"lab11:page:{pid}")

        print("\n== TTL expiry")
        r.set("lab11:short", "x", px=300)
        print(f"  PTTL right after SET PX 300: {r.pttl('lab11:short')} ms; after 0.4 s GET returns "
              f"{(time.sleep(0.4), r.get('lab11:short'))[1]}")


def mode_stampede(threads: int = 40) -> None:
    print(f"== Stampede: {threads} threads request one hot key that has just expired")
    r = rds()
    with pg() as conn:
        require_fixture(conn)
    # pg_sleep in a cross join runs once (in a WHERE clause it could run once per row)
    slow_query = f"SELECT q.* FROM ({PRODUCT_PAGE}) q CROSS JOIN pg_sleep(0.2)"
    for protect in (False, True):
        r.delete("lab11:hot", "lab11:hot:lock")
        queries = [0]
        lock = threading.Lock()
        barrier = threading.Barrier(threads)
        latencies = []

        def worker():
            with pg() as c:
                barrier.wait()
                start = time.perf_counter()
                while True:
                    raw = r.get("lab11:hot")
                    if raw is not None:
                        break
                    if not protect or r.set("lab11:hot:lock", "1", nx=True, px=2_000):
                        with lock:
                            queries[0] += 1
                        row = c.execute(slow_query, (1,)).fetchone()
                        r.set("lab11:hot", json.dumps(row, default=str), ex=60)
                        break
                    time.sleep(0.01)                   # someone else is loading: poll the cache
                with lock:
                    latencies.append(time.perf_counter() - start)

        pool = [threading.Thread(target=worker) for _ in range(threads)]
        for t in pool:
            t.start()
        for t in pool:
            t.join()
        print(f"  single-flight={protect!s:<5}  database queries: {queries[0]:>3}   "
              f"slowest request {ms(max(latencies))}")
    r.delete("lab11:hot", "lab11:hot:lock")


def mode_tiers() -> None:
    print("== One product page read at each tier (median of 200 reads)")
    r = rds()
    with pg() as conn:
        require_fixture(conn)
        row = load_page(conn, 42)
        local = {42: row}
        r.set("lab11:page:42", json.dumps(row))

        def timed(fn, n=200):
            out = []
            for _ in range(n):
                s = time.perf_counter()
                fn()
                out.append(time.perf_counter() - s)
            return statistics.median(out)

        print(f"  L1  Python dict           {ms(timed(lambda: local[42]))}")
        print(f"  L2  Redis GET + JSON      {ms(timed(lambda: json.loads(r.get('lab11:page:42'))))}")
        print(f"  DB  query, warm buffers   {ms(timed(lambda: load_page(conn, 42)))}")

        print("\n== Where PostgreSQL found the pages: EXPLAIN (ANALYZE, BUFFERS)")
        for line in conn.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) " + PRODUCT_PAGE, (42,)):
            text = line[0].strip().removeprefix("->  ")
            if "Scan on" in text or text.startswith("Execution"):
                print("   " + text)
        total = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + PRODUCT_PAGE, (42,)).fetchone()[0][0]["Plan"]
        print(f"   pages: shared hit={total['Shared Hit Blocks']}, read={total['Shared Read Blocks']}"
              " (hit = already in shared_buffers; read = asked the OS page cache or the disk)")
        print("   the category subquery scans all 200,000 reviews: that is the work the Redis copy saves")
        print(f"  shared_buffers = {conn.execute('SHOW shared_buffers').fetchone()[0]}")

        hit, read = conn.execute("""SELECT blks_hit, blks_read FROM pg_stat_database
                                    WHERE datname = current_database()""").fetchone()
        print(f"\n== pg_stat_database since the server started: {hit:,} blocks hit, {read:,} read "
              f"(buffer hit ratio {hit / max(1, hit + read):.2%})")
        print("  After a restart the ratio starts low and climbs as shared_buffers warms up, exactly like")
        print("  the Redis hit ratio after a Redis restart: every tier has a cold start.")


def mode_connections(n: int = 100) -> None:
    print(f"== {n} tiny queries: a new connection each time versus one reused connection")
    with pg() as conn:
        require_fixture(conn)
    t0 = time.perf_counter()
    for i in range(n):
        with pg() as c:
            c.execute("SELECT price FROM lab11.products WHERE id = %s", (i,)).fetchone()
    fresh = (time.perf_counter() - t0) / n
    with pg() as c:
        t0 = time.perf_counter()
        for i in range(n):
            c.execute("SELECT price FROM lab11.products WHERE id = %s", (i,)).fetchone()
        reused = (time.perf_counter() - t0) / n
        limit = c.execute("SHOW max_connections").fetchone()[0]
    print(f"  new connection per query : {ms(fresh)} per query")
    print(f"  one reused connection    : {ms(reused)} per query  ({fresh / reused:.0f}x faster)")
    print(f"  max_connections = {limit}: a burst of more concurrent functions than that fails with")
    print("  'sorry, too many clients already' unless a pooler (PgBouncer, RDS Proxy, a built-in one) sits in front.")


def mode_timeseries() -> None:
    print("== Two layouts of 1,036,800 readings (3 days, 40 devices, every 10 s)")
    with pg() as conn:
        require_fixture(conn)
        size = lambda rel: conn.execute("SELECT pg_total_relation_size(%s)", (rel,)).fetchone()[0]
        flat_idx = conn.execute("SELECT pg_relation_size('lab11.readings_flat_ts_idx')").fetchone()[0]
        brin = sum(conn.execute("""SELECT pg_relation_size(i.indexrelid) FROM pg_inherits h
                                   JOIN pg_index i ON i.indrelid = h.inhrelid
                                   WHERE h.inhparent = 'lab11.readings'::regclass""").fetchone() or [0])
        part_total = sum(size(f"lab11.readings_d{i}") for i in (1, 2, 3))
        print(f"  plain table + B-tree : {size('lab11.readings_flat') / 1e6:6.1f} MB (B-tree alone {flat_idx / 1e6:.1f} MB)")
        print(f"  3 partitions + BRIN  : {part_total / 1e6:6.1f} MB (BRIN on one partition {brin / 1024:.0f} KB)")

        q = ("SELECT device, avg(temperature) FROM lab11.{t} "
             "WHERE ts >= '2026-12-02 06:00+00' AND ts < '2026-12-02 07:00+00' GROUP BY device")
        for table in ("readings_flat", "readings"):
            plan = [row[0] for row in conn.execute("EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) " + q.format(t=table))]
            scans = [p.strip() for p in plan if "Scan" in p]
            took = next(p for p in plan if p.startswith("Execution"))
            print(f"\n  one hour, {table}:  {took}")
            for s in scans:
                print(f"    {s}")

        print("\n== Retention: remove the first day")
        with conn.transaction(force_rollback=True):      # keep the data for the next run
            t0 = time.perf_counter()
            deleted = conn.execute("DELETE FROM lab11.readings_flat WHERE ts < '2026-12-02+00'").rowcount
            delete_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            conn.execute("ALTER TABLE lab11.readings DETACH PARTITION lab11.readings_d1")
            detach_s = time.perf_counter() - t0
        print(f"  DELETE {deleted:,} rows from the plain table : {ms(delete_s)} (dead tuples left for VACUUM)")
        print(f"  DETACH the day-1 partition (then DROP it)  : {ms(detach_s)} (metadata only)")
        print("  both were rolled back so the demo can run again")


def mode_recommend() -> None:
    from recommender import generate, split_last
    print("== Item-to-item recommendations in SQL, served from Redis")
    r = rds()
    with pg() as conn:
        require_fixture(conn)
        if conn.execute("SELECT count(*) FROM lab11.interactions").fetchone()[0] == 0:
            events, _ = generate()
            train, _ = split_last(events)
            with conn.cursor() as cur, cur.copy("COPY lab11.interactions (user_id, item_id, ts) FROM STDIN") as cp:
                for e in train:
                    cp.write_row(e)
            conn.execute("ANALYZE lab11.interactions")
        sql = """
        WITH mine AS (SELECT item_id FROM lab11.interactions WHERE user_id = %(u)s),
             counts AS (SELECT item_id, count(*) AS n FROM lab11.interactions GROUP BY item_id),
             co AS (SELECT a.item_id AS i, b.item_id AS j, count(*) AS c
                    FROM lab11.interactions a JOIN lab11.interactions b
                      ON a.user_id = b.user_id AND a.item_id <> b.item_id
                    WHERE a.item_id IN (SELECT item_id FROM mine)
                    GROUP BY 1, 2)
        SELECT co.j, round(sum(co.c / sqrt(ci.n * cj.n))::numeric, 3) AS score
        FROM co JOIN counts ci ON ci.item_id = co.i JOIN counts cj ON cj.item_id = co.j
        WHERE co.j NOT IN (SELECT item_id FROM mine)
        GROUP BY co.j ORDER BY score DESC, co.j LIMIT 10
        """
        user = "u007"
        r.delete(f"lab11:recs:{user}")
        for attempt in (1, 2):
            t0 = time.perf_counter()
            raw = r.get(f"lab11:recs:{user}")
            if raw is None:
                recs = [row[0] for row in conn.execute(sql, {"u": user})]
                r.set(f"lab11:recs:{user}", json.dumps(recs), ex=600)
                where = "SQL (cache miss)"
            else:
                recs, where = json.loads(raw), "Redis (hit)"
            print(f"  request {attempt}: {ms(time.perf_counter() - t0)} from {where}")
        history = [row[0] for row in conn.execute("SELECT item_id FROM lab11.interactions WHERE user_id = %s "
                                                  "ORDER BY ts", (user,))]
        print(f"  {user} has {history[:6]}{' ...' if len(history) > 6 else ''}")
        print(f"  top 10: {recs}")


def mode_metrics() -> None:
    print("== Metrics a dashboard would scrape")
    r = rds()
    info = r.info()
    hits, misses = info["keyspace_hits"], info["keyspace_misses"]
    print(f"  Redis   used_memory {info['used_memory_human']}, keys {r.dbsize():,}, hits {hits:,}, misses {misses:,}, "
          f"hit ratio {hits / max(1, hits + misses):.1%}, evicted_keys {info['evicted_keys']:,}")
    with pg() as conn:
        row = conn.execute("""SELECT blks_hit, blks_read, xact_commit, numbackends, tup_returned
                              FROM pg_stat_database WHERE datname = current_database()""").fetchone()
        print(f"  Postgres buffer hit ratio {row[0] / max(1, row[0] + row[1]):.2%} (blks_hit {row[0]:,}, "
              f"blks_read {row[1]:,}), commits {row[2]:,}, connections {row[3]}")
    print("  A scraper reads these every few seconds and stores the differences as rates;")
    print("  monitoring.py turns the same kind of series into labs/lab11/out/dashboard.html.")


MODES = {"cache": mode_cache, "stampede": mode_stampede, "tiers": mode_tiers, "connections": mode_connections,
         "timeseries": mode_timeseries, "recommend": mode_recommend, "metrics": mode_metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 11: Redis and PostgreSQL")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    args = parser.parse_args()
    try:
        for name, fn in MODES.items():
            if args.mode in (name, "all"):
                fn()
                print()
    except (RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # connection problems from the drivers
        if type(exc).__module__.split(".")[0] in ("psycopg", "redis"):
            print(f"error: {exc}\nIs the course PostgreSQL running, and is Redis up "
                  "(docker compose -f labs/lab11/compose.lab11.yaml up -d)?", file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
