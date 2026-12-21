"""Offline checks for Lab 11: caching tiers, CDN rules, serverless simulation, time series,
learned indexes, the recommender, and monitoring.

`live_demo.py` repeats the important experiments on Redis and PostgreSQL.
"""

import random
import unittest

from caching import (AppServer, BufferPool, Clock, LeaseCache, LocalCache, MiniRedis, OutOfMemory, ProductDB,
                     ZipfSampler, percentile, race_demo, run_benchmark, simulate_stampede)
from cdn import EdgeCache, Origin, parse_cache_control
from learned_index import BPlusTree, PGMIndex, RMI, SingleLinear, evaluate, make_keys
from monitoring import AlertRule, Histogram, Registry, Counter, histogram_quantile, incident_run
from recommender import ItemKNN, Popularity, RecommendationService, evaluate as rec_evaluate, generate, split_last
from serverless import Platform, simulate, workload
from timeseries import (ChunkedStore, ContinuousAggregate, RowTable, decode_timestamps, decode_values,
                        encode_timestamps, encode_values, generate as ts_generate, load, time_bucket)


class MiniRedisTests(unittest.TestCase):
    def test_ttl_nx_incr_and_pttl(self):
        clock = Clock()
        r = MiniRedis(clock)
        self.assertTrue(r.set("lock", "a", px=100, nx=True))
        self.assertFalse(r.set("lock", "b", nx=True))
        self.assertEqual(r.incr("n"), 1)
        self.assertEqual(r.incr("n", 4), 5)
        self.assertEqual(r.pttl("n"), -1)
        self.assertEqual(r.pttl("missing"), -2)
        clock.advance(100)
        self.assertIsNone(r.get("lock"))
        self.assertTrue(r.set("lock", "c", nx=True))      # the lock is free again after its TTL

    def test_eviction_policies(self):
        lru = MiniRedis(max_keys=2)
        lru.set("a", 1)
        lru.set("b", 2)
        lru.get("a")
        lru.set("c", 3)
        self.assertEqual(sorted(lru.data), ["a", "c"])
        vt = MiniRedis(max_keys=2, policy="volatile-ttl")
        vt.set("forever", 1)
        vt.set("soon", 2, px=10)
        vt.set("new", 3)
        self.assertEqual(sorted(vt.data), ["forever", "new"])
        full = MiniRedis(max_keys=1, policy="noeviction")
        full.set("a", 1)
        with self.assertRaises(OutOfMemory):
            full.set("b", 2)
        full.set("a", 9)                                 # overwriting needs no room

    def test_active_expire_removes_untouched_keys(self):
        clock = Clock()
        r = MiniRedis(clock)
        for i in range(5):
            r.set(f"k{i}", i, px=10)
        clock.advance(10)
        self.assertEqual(r.active_expire_cycle(), 5)
        self.assertEqual(len(r.data), 0)


class TierTests(unittest.TestCase):
    def test_buffer_pool_lru(self):
        pool = BufferPool(2)
        for page in ("a", "b", "a", "c", "b"):
            pool.access(page)
        self.assertEqual((pool.hits, pool.reads), (1, 4))

    def test_read_path_fills_every_tier(self):
        clock = Clock()
        app = AppServer("a", ProductDB(100, 10), MiniRedis(clock), LocalCache(clock, 10))
        tiers = [app.get(5)[2] for _ in range(2)]
        self.assertEqual(tiers, ["DB", "L1"])
        app.l1.invalidate(5)
        self.assertEqual(app.get(5)[2], "Redis")

    def test_write_modes(self):
        clock = Clock()
        db, r = ProductDB(10, 10), MiniRedis(clock)
        AppServer("a", db, r, write_mode="write-through").update(1, price=7)
        self.assertEqual(r.get("product:1")["price"], 7)
        app = AppServer("b", db, r, write_mode="invalidate")
        app.get(2)
        app.update(2, price=8)
        self.assertIsNone(r.get("product:2"))
        wb = AppServer("c", db, r, write_mode="write-behind")
        wb.update(3, price=9)
        self.assertNotEqual(db.rows[3]["price"], 9)
        self.assertEqual(wb.flush(), 1)
        self.assertEqual(db.rows[3]["price"], 9)
        wb.update(4, price=9)
        self.assertEqual(wb.crash(), 1)
        self.assertNotEqual(db.rows[4]["price"], 9)

    def test_pubsub_invalidates_other_servers_l1(self):
        for pubsub, expected in ((False, "L1"), (True, "DB")):
            clock = Clock()
            db, r = ProductDB(10, 10), MiniRedis(clock)
            a = AppServer("a", db, r, LocalCache(clock, 5), pubsub=pubsub)
            b = AppServer("b", db, r, LocalCache(clock, 5), pubsub=pubsub)
            b.get(1)
            a.update(1, price=1)
            self.assertEqual(b.get(1)[2], expected)

    def test_race_and_leases(self):
        self.assertEqual(race_demo(False), "v1")
        self.assertNotEqual(race_demo(True), "v1")
        leases = LeaseCache(MiniRedis())
        _, token = leases.get_or_lease("k")
        self.assertTrue(leases.set_with_lease("k", "x", token))
        self.assertEqual(leases.get_or_lease("k"), ("x", None))

    def test_stampede_and_benchmark(self):
        self.assertEqual(simulate_stampede(protect=False)["db_queries"], 200)
        self.assertEqual(simulate_stampede(protect=True)["db_queries"], 1)
        db = run_benchmark("db", n_requests=5_000)
        cached = run_benchmark("l1+redis", n_requests=5_000)
        self.assertLess(cached["db_queries"], db["db_queries"] / 2)
        self.assertLess(cached["mean_ms"], db["mean_ms"])
        self.assertLess(cached["buffer_hit"], db["buffer_hit"])   # caches above take the locality

    def test_zipf_and_percentile(self):
        sample = [ZipfSampler(1_000, 1.0, 1).sample() for _ in range(1)]
        self.assertTrue(0 <= sample[0] < 1_000)
        s = ZipfSampler(1_000, 1.0, 1)
        draws = [s.sample() for _ in range(5_000)]
        self.assertGreater(draws.count(0), draws.count(500) * 20)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2)
        self.assertEqual(percentile([1, 2, 3, 4], 100), 4)


class CdnTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.origin = Clock(), Origin()
        self.edge = EdgeCache("e", self.origin, self.clock)

    def test_parse(self):
        self.assertEqual(parse_cache_control("public, max-age=60, s-maxage=300"),
                         {"public": True, "max-age": 60, "s-maxage": 300})

    def test_freshness_revalidation_and_bypass(self):
        self.origin.publish("/a.css", b"x" * 100, "public, max-age=10")
        self.origin.publish("/p", b"me", "private")
        self.origin.publish("/n", b"n", "no-cache")
        self.assertEqual(self.edge.fetch("/a.css").cache, "MISS")
        self.assertEqual(self.edge.fetch("/a.css").cache, "HIT")
        self.clock.advance(11_000)
        r = self.edge.fetch("/a.css")
        self.assertEqual((r.cache, len(r.body)), ("REVALIDATED", 100))
        self.assertEqual([self.edge.fetch("/p").cache for _ in range(2)], ["BYPASS", "BYPASS"])
        self.edge.fetch("/n")
        self.assertEqual(self.edge.fetch("/n").cache, "REVALIDATED")
        etag = r.headers["etag"]
        self.assertEqual(self.edge.fetch("/a.css", if_none_match=etag).status, 304)

    def test_s_maxage_wins_and_vary_and_purge(self):
        self.origin.publish("/v.js", b"js" * 100, "max-age=0, s-maxage=100", vary="Accept-Encoding")
        self.edge.fetch("/v.js", {"Accept-Encoding": "gzip"})
        self.assertEqual(self.edge.fetch("/v.js", {"Accept-Encoding": "gzip"}).cache, "HIT")
        self.assertEqual(self.edge.fetch("/v.js", {"Accept-Encoding": "br"}).cache, "MISS")
        self.assertEqual(self.edge.purge("/v"), 2)

    def test_stale_while_revalidate_and_shield(self):
        self.origin.publish("/f", b"1", "max-age=10, stale-while-revalidate=5")
        self.edge.fetch("/f")
        self.clock.advance(12_000)
        self.assertEqual(self.edge.fetch("/f").cache, "STALE")
        self.assertEqual(self.edge.fetch("/f").cache, "HIT")
        origin, clock = Origin(), Clock()
        origin.publish("/img", b"i" * 10, "max-age=100")
        shield = EdgeCache("shield", origin, clock)
        edges = [EdgeCache(f"e{i}", shield, clock) for i in range(3)]
        for e in edges:
            e.fetch("/img")
        self.assertEqual(origin.requests, 1)


class ServerlessTests(unittest.TestCase):
    def test_cold_start_and_scale_to_zero(self):
        arrivals = [0.0, 600_000.0]                     # two requests 10 minutes apart
        r = simulate(Platform("s", 0, 4, serverless=True), arrivals, duration_s=900)
        self.assertEqual(r["cold_starts"], 2)
        self.assertLess(r["cu_hours"], 0.2)
        p = simulate(Platform("p", 2, 2, serverless=False), arrivals, duration_s=900)
        self.assertEqual(p["cold_starts"], 0)
        self.assertAlmostEqual(p["cu_hours"] * 0 + p["cost"], 2 * 0.25 * 0.10)

    def test_connections_and_scaling(self):
        arrivals = workload("bursty", seconds=300)
        pooled = simulate(Platform("s", 1, 8, serverless=True), arrivals, duration_s=300)
        fresh = simulate(Platform("s", 1, 8, serverless=True), arrivals, pooled=False, duration_s=300)
        self.assertLess(pooled["p50_ms"], fresh["p50_ms"])
        small = simulate(Platform("p", 1, 1, serverless=False), arrivals, duration_s=300)
        self.assertGreater(small["p99_ms"], 10 * pooled["p50_ms"])


class TimeSeriesTests(unittest.TestCase):
    def test_encodings_round_trip(self):
        rng = random.Random(1)
        ts = sorted(rng.sample(range(10**6), 500))
        self.assertEqual(decode_timestamps(encode_timestamps(ts)), ts)
        regular = list(range(1_000, 4_600, 10))
        self.assertLess(len(encode_timestamps(regular)), 12)
        values = [round(rng.uniform(-50, 50), 1) for _ in range(300)]
        self.assertEqual(decode_values(encode_values(values)), values)
        self.assertEqual(decode_timestamps(encode_timestamps([])), [])
        self.assertEqual(decode_timestamps(encode_timestamps([7])), [7])

    def test_store_matches_row_table(self):
        rows = ts_generate(devices=5, hours=6)
        table, store = load(rows)
        now = rows[-1][0] + 1
        self.assertLess(store.size_bytes() * 2, table.size_bytes())   # 4 of 6 chunks compressed
        for start, end, device in ((0, now, None), (3_000, 9_000, "dev-002"), (now - 600, now, None)):
            self.assertEqual(sorted(table.range(start, end, device)), store.range(start, end, device))
        store.stats["chunks_excluded"] = 0
        store.range(3_600, 7_200)
        self.assertEqual(store.stats["chunks_excluded"], 5)
        with self.assertRaises(ValueError):
            store.insert((10, "dev-000", 1.0))           # late row into a compressed chunk
        self.assertEqual(store.drop_chunks(3 * 3_600), 3)

    def test_continuous_aggregate(self):
        rows = ts_generate(devices=3, hours=5)
        _, store = load(rows)
        cagg = ContinuousAggregate(store)
        self.assertEqual(cagg.refresh(up_to=4 * 3_600), 4)
        self.assertEqual(cagg.refresh(up_to=4 * 3_600), 0)
        got = cagg.query("dev-001", 0, 5 * 3_600)
        want = time_bucket([r for r in rows if r[1] == "dev-001"], 3_600)
        self.assertEqual([v for _, v in got], [want[k][0] for k in sorted(want)])
        self.assertEqual(len(cagg.query("dev-001", 0, 5 * 3_600, real_time=False)), 4)


class LearnedIndexTests(unittest.TestCase):
    def test_every_index_finds_every_key(self):
        for kind in ("uniform", "lognormal", "clustered", "sequential"):
            keys = make_keys(kind, 5_000)
            for index in (BPlusTree(keys, 16), SingleLinear(keys), RMI(keys, 50), PGMIndex(keys, 8)):
                evaluate(index, keys, probes=500)        # asserts positions and absent keys

    def test_pgm_error_bound_holds(self):
        keys = make_keys("lognormal", 20_000)
        pgm = PGMIndex(keys, eps=16)
        for i, k in enumerate(keys):
            k0, p0, slope = pgm.segments[max(0, __import__("bisect").bisect_right(pgm.starts, k) - 1)]
            self.assertLessEqual(abs(p0 + round(slope * (k - k0)) - i), 16)

    def test_tradeoffs(self):
        keys = make_keys("lognormal", 20_000)
        small, big = PGMIndex(keys, 256), PGMIndex(keys, 4)
        self.assertLess(small.size_bytes(), big.size_bytes())
        seq = make_keys("sequential", 20_000)
        self.assertLess(len(PGMIndex(seq, 32).segments), 10)
        self.assertLess(SingleLinear(make_keys("uniform", 20_000)).err, SingleLinear(keys).err)


class RecommenderTests(unittest.TestCase):
    def test_knn_beats_popularity_and_excludes_history(self):
        events, catalogue = generate(users=300)
        train, test = split_last(events)
        knn, pop = ItemKNN(train), Popularity(train)
        a, b = rec_evaluate(knn, test, catalogue), rec_evaluate(pop, test, catalogue)
        self.assertGreater(a["recall"], b["recall"])
        self.assertGreater(a["coverage"], b["coverage"])
        user = next(iter(test))
        self.assertFalse(set(knn.recommend(user)) & knn.user_items[user])
        self.assertEqual(len(knn.recommend("nobody")), 10)   # cold start falls back to popular

    def test_service_caches_and_invalidates(self):
        events, _ = generate(users=100)
        knn = ItemKNN(events)
        service = RecommendationService(knn, MiniRedis())
        knn.scored = 0
        first = service.get("u001")
        service.get("u001")
        self.assertEqual(knn.scored, 1)
        service.interact("u001", first[0])
        self.assertNotIn(first[0], service.get("u001"))
        self.assertEqual(knn.scored, 2)


class MonitoringTests(unittest.TestCase):
    def test_histogram_quantile_and_exposition(self):
        h = Histogram("lat", "latency", buckets=(1, 2, 4))
        for v in (0.5, 1.5, 1.5, 3, 10):
            h.observe(v)
        self.assertEqual(h.cumulative(), [1, 3, 4, 5])
        self.assertAlmostEqual(histogram_quantile(0.5, h.buckets, h.cumulative()), 1.75)
        self.assertEqual(histogram_quantile(0.99, h.buckets, h.cumulative()), 4)
        reg = Registry()
        reg.add(h)
        c = reg.add(Counter("req_total", "requests", ("tier",)))
        c.inc(tier="L1")
        text = reg.exposition()
        self.assertIn('lat_bucket{le="+Inf"} 5', text)
        self.assertIn('req_total{tier="L1"} 1', text)
        with self.assertRaises(ValueError):
            c.inc(-1)

    def test_alert_rule_states(self):
        rule = AlertRule("high", lambda s: s > 5, 20, "critical", "")
        states = [rule.evaluate(t, v) for t, v in ((0, 9), (10, 9), (20, 9), (30, 1))]
        self.assertEqual(states, ["pending", "pending", "firing", "inactive"])
        self.assertEqual([e[1] for e in rule.events], ["pending", "firing", "resolved"])

    def test_incident_fires_and_resolves(self):
        run = incident_run(minutes=8, warmup_s=300)
        events = {r.name: [e[1] for e in r.events] for r in run["rules"]}
        self.assertEqual(events["ReadLatencyP99High"], ["pending", "firing", "resolved"])
        i = run["series"]["t"].index(250)
        self.assertGreater(run["series"]["DB"][i], 10 * max(1, run["series"]["DB"][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
