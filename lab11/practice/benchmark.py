"""Benchmark for Practice 11: runs your student.py on fixed workloads and writes a dashboard.

    python labs/lab11/practice/benchmark.py        # writes labs/lab11/practice/out/practice_dashboard.html

The workloads are seeded, so two runs of the same code give the same counts. Wall-clock times
depend on your machine and are shown only for comparison between your own runs.
"""

from __future__ import annotations

import bisect
import math
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

from student import LearnedIndex, SharedStore, TieredCache  # noqa: E402
from monitoring import CSS, JS, line_chart, table_card  # noqa: E402  (the lab's dashboard parts)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def zipf_keys(n_keys: int, n: int, s: float, seed: int) -> list[int]:
    rng = random.Random(seed)
    weights = [1 / (k + 1) ** s for k in range(n_keys)]
    cumulative, total = [], 0.0
    for w in weights:
        total += w
        cumulative.append(total)
    return [bisect.bisect_left(cumulative, rng.random() * total) for _ in range(n)]


# ===================================================================== cache
def bench_cache() -> tuple[list[list], dict]:
    """4 app servers share one store; reads follow Zipf; 1% are writes; 2% ask for missing ids."""
    rows, timeline = [], {"t": [], "hit": [], "loads": []}
    for l1_size in (0, 50, 500):
        clock, calls = FakeClock(), [0]
        db = {k: {"id": k, "price": k % 97} for k in range(10_000)}

        def loader(key):
            calls[0] += 1
            return db.get(key)

        store = SharedStore(clock, max_keys=2_000)
        servers = [TieredCache(loader, store, clock, l1_size=max(1, l1_size), l1_ttl=5 if l1_size else 0.0,
                               l2_ttl=120, negative_ttl=30) for _ in range(4)]
        rng = random.Random(5)
        keys = zipf_keys(10_000, 40_000, 1.0, 6)
        stale = 0
        window_reads, window_loads = 0, 0
        for i, k in enumerate(keys):
            server = servers[i % 4]
            clock.now += 0.01
            if rng.random() < 0.01:
                db[k] = {"id": k, "price": rng.randrange(1_000)}
                server.invalidate(k)
                continue
            key = 20_000 + rng.randrange(500) if rng.random() < 0.02 else k
            before = calls[0]
            value = server.get(key)
            if value != db.get(key):
                stale += 1
            if l1_size == 50:
                window_reads += 1
                window_loads += calls[0] - before
                if window_reads == 1_000:
                    timeline["t"].append(round(clock.now))
                    timeline["loads"].append(window_loads / 10)
                    window_reads = window_loads = 0
        reads = sum(s.stats["l1_hits"] + s.stats["l2_hits"] + s.stats["loads"] for s in servers)
        l1 = sum(s.stats["l1_hits"] for s in servers)
        l2 = sum(s.stats["l2_hits"] for s in servers)
        neg = sum(s.stats["negative_hits"] for s in servers)
        rows.append([("off" if l1_size == 0 else f"{l1_size} entries"), f"{l1 / reads:.1%}", f"{l2 / reads:.1%}",
                     f"{calls[0]:,}", f"{neg:,}", f"{stale:,}"])

    # single flight under real threads
    flights = []
    for protect in (True,):
        calls = [0]
        lock = threading.Lock()

        def slow(key):
            with lock:
                calls[0] += 1
            time.sleep(0.2)
            return key

        cache = TieredCache(slow, SharedStore())
        barrier = threading.Barrier(32)

        def worker():
            barrier.wait()
            cache.get("hot")

        threads = [threading.Thread(target=worker) for _ in range(32)]
        start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        flights.append(["32 threads, one cold key, 0.2 s loader", f"{calls[0]}",
                        f"{(time.perf_counter() - start) * 1000:.0f} ms"])
    return rows, {"timeline": timeline, "flights": flights}


# ===================================================================== learned index
def bench_index() -> list[list]:
    rng = random.Random(8)
    data = {
        "sequential": list(range(200_000)),
        "uniform": sorted({rng.randrange(10**12) for _ in range(200_000)}),
        "lognormal": sorted({int(rng.lognormvariate(0, 2) * 10**9) for _ in range(200_000)}),
    }
    rows = []
    for name, keys in data.items():
        for eps in (8, 64):
            t0 = time.perf_counter()
            index = LearnedIndex(keys, eps=eps)
            build = time.perf_counter() - t0
            probes = 0
            sample = [keys[rng.randrange(len(keys))] for _ in range(5_000)]
            for k in sample:
                assert index.lookup(k) is not None, "lookup missed a stored key"
                probes += index.last_probes
            leaves = math.ceil(len(keys) / 64)
            rows.append([name, eps, f"{len(index.segments):,}", f"{leaves:,}", f"{probes / len(sample):.1f}",
                         f"{math.log2(len(keys)):.1f}", f"{build:.2f} s"])
    index = LearnedIndex(data["uniform"][::2], eps=32, buffer_limit=1_000)
    for k in data["uniform"][1::2][:5_000]:
        index.insert(k)
    rows.append(["uniform + 5,000 inserts", 32, f"{len(index.segments):,}", "", "", "",
                 f"{index.retrains} retrains"])
    return rows


def main() -> None:
    print("Running the cache workload ...")
    cache_rows, extra = bench_cache()
    print("Running the learned index workload ...")
    index_rows = bench_index()

    for title, header, rows in (
        ("Cache, 40,000 requests on 4 servers", ["L1", "L1 hits", "L2 hits", "loader calls", "negative hits",
                                                 "stale reads"], cache_rows),
        ("Single flight", ["case", "loader calls", "wall time"], extra["flights"]),
        ("Learned index", ["keys", "eps", "segments", "B+tree leaves", "avg probes", "log2(n)", "build"], index_rows),
    ):
        print(f"\n== {title}")
        print("  " + " | ".join(header))
        for r in rows:
            print("  " + " | ".join(str(c) for c in r))

    tl = extra["timeline"]
    chart = line_chart("Loader calls per 100 reads, L1 = 50 entries", "loads per 100 reads",
                       tl["t"], [("loader calls", "--series-1", tl["loads"])], 1) if len(tl["t"]) > 1 else ""
    cards = [
        table_card("Cache, 40,000 requests on 4 servers (1% writes, 2% missing ids)",
                   ["L1", "L1 hits", "L2 hits", "loader calls", "negative hits", "stale reads"], cache_rows),
        table_card("Single flight", ["case", "loader calls", "wall time"], extra["flights"]),
        chart,
        table_card("Learned index versus a B+tree with 64 keys per leaf",
                   ["keys", "eps", "segments", "B+tree leaves", "avg probes", "log2(n)", "build"], index_rows),
    ]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Practice 11 benchmark</title><style>{CSS}</style></head>
<body><div class="viz-root"><h1>Practice 11 benchmark</h1>
<p class="sub">Generated by benchmark.py from student.py at {time.strftime('%Y-%m-%d %H:%M')}. Counts are deterministic;
times depend on the machine.</p>
<div class="grid">{''.join(cards)}</div><div class="tip" id="tip"></div></div><script>{JS}</script></body></html>
"""
    out = HERE / "out" / "practice_dashboard.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"\nDashboard written to {out}")


if __name__ == "__main__":
    main()
