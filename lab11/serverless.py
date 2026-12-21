"""Benchmarking a serverless database against a provisioned one (a discrete-event simulation).

A *provisioned* database runs a fixed amount of compute all the time; you pay for it whether it
is busy or idle. A *serverless* database separates storage from compute: compute scales up and
down with the load (in compute units, CU) and can suspend itself after an idle period
("scale to zero"). You pay per CU-second used, at a higher unit price. Three effects decide
which one wins for a workload:

* Cold starts: the first request after a suspension waits while compute resumes.
* Scaling delay: added capacity arrives seconds after the load does, so a sudden burst queues.
* Connections: serverless *applications* (one short-lived function per request) open a new
  database connection per request. That costs a TLS handshake, authentication, and a new
  server process, and a burst can exceed `max_connections`. A connection pooler fixes both.

Prices and timings are round teaching numbers, not any provider's price list. `redis_demo.py
--mode connections` measures the connection cost on the real course PostgreSQL.

    python labs/lab11/serverless.py
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass

from caching import percentile

SLOTS_PER_CU = 2              # queries one compute unit runs at the same time
PRICE_PROVISIONED = 0.10      # $ per CU-hour, billed every hour of the day
PRICE_SERVERLESS = 0.16       # $ per CU-hour, billed only while compute runs
NEW_CONNECTION_MS = 30.0      # TLS + SCRAM authentication + backend process start
POOLED_CONNECTION_MS = 0.4    # borrow an open connection from the pooler


@dataclass
class Platform:
    name: str
    min_cu: int
    max_cu: int
    serverless: bool
    idle_suspend_s: float = 300.0     # suspend after this much idle time (serverless, min_cu = 0)
    cold_start_ms: float = 800.0      # resume compute from zero
    scale_delay_s: float = 4.0        # time for added capacity to come online
    target_util: float = 0.6          # autoscaler keeps utilization near this
    max_connections: int = 100


def workload(kind: str, seconds: int = 3_600, seed: int = 5) -> list[float]:
    """Poisson arrival times in ms. steady: 30/s. bursty: a 2-minute burst of 300/s every
    15 minutes and nothing in between. nightly: a handful of requests per hour (a back-office tool)."""
    rng = random.Random(seed)

    def rate_at(s: float) -> float:
        if kind == "steady":
            return 30.0
        if kind == "bursty":
            return 300.0 if (s % 900) < 120 else 0.0
        if kind == "nightly":
            return 0.002
        raise ValueError(kind)

    t, out = 0.0, []
    peak = {"steady": 30.0, "bursty": 300.0, "nightly": 0.002}[kind]
    while True:   # thinning: draw at the peak rate, keep each arrival with probability rate/peak
        t += rng.expovariate(peak)
        if t >= seconds:
            return out
        if rng.random() < rate_at(t) / peak:
            out.append(t * 1000)


def simulate(platform: Platform, arrivals: list[float], service_ms: float = 15.0,
             pooled: bool = True, duration_s: float = 3_600, seed: int = 9) -> dict:
    """Run every arrival through the platform and return latency, error, and cost figures."""
    rng = random.Random(seed)
    cu = platform.min_cu if platform.serverless else platform.max_cu
    slots = [0.0] * (cu * SLOTS_PER_CU)           # time at which each query slot becomes free
    heapq.heapify(slots)
    pending_cu, pending_at = None, None           # a scale change in progress
    suspended = platform.serverless and cu == 0
    ready_at = 0.0                                # when a resume finishes
    per_second: deque[int] = deque([0] * 10, maxlen=10)   # arrivals in each of the last 10 s
    since_tick = 0
    open_conns: list[float] = []                  # end times of open client connections
    latencies, errors, cold_starts = [], 0, 0
    cu_seconds, last_arrival, tick = 0.0, -1e18, 0.0

    def resize(new_cu: int, at: float) -> None:
        nonlocal slots, cu
        target = new_cu * SLOTS_PER_CU
        busy = sorted(slots)
        if target >= len(busy):
            busy += [at] * (target - len(busy))
        else:
            busy = busy[len(busy) - target:]       # keep the slots with work in progress
        slots = busy
        heapq.heapify(slots)
        cu = new_cu

    def advance_to(t: float) -> None:
        """The autoscaler and the idle timer run once per simulated second."""
        nonlocal tick, cu_seconds, pending_cu, pending_at, suspended, since_tick
        while tick + 1000 <= t:
            tick += 1000
            cu_seconds += cu
            per_second.append(since_tick)
            since_tick = 0
            if pending_cu is not None and tick >= pending_at:
                resize(pending_cu, tick)
                pending_cu = None
            if not platform.serverless:
                continue
            if cu > 0 and platform.min_cu == 0 and tick - last_arrival >= platform.idle_suspend_s * 1000:
                resize(0, tick)
                suspended, pending_cu = True, None
                continue
            if suspended:
                continue
            recent = (per_second[-1] + per_second[-2]) / 2.0     # last 2 s, to scale up quickly
            rate = max(recent, sum(per_second) / 10.0)            # last 10 s, to scale down slowly
            want = math.ceil(rate * service_ms / 1000 / SLOTS_PER_CU / platform.target_util)
            busy = sum(1 for free_at in slots if free_at > tick)
            if slots and busy == len(slots):       # saturated: a CPU-based scaler doubles
                want = max(want, 2 * cu)
            want = max(1, platform.min_cu, min(platform.max_cu, want))
            if want > max(cu, pending_cu or 0):
                if pending_cu is None:
                    pending_at = tick + platform.scale_delay_s * 1000
                pending_cu = want
            elif want < cu and pending_cu is None:
                resize(want, tick)                 # scaling down is immediate

    for t in arrivals:
        advance_to(t)
        since_tick += 1
        last_arrival = t

        # ---- a suspended database resumes on the first request
        if suspended:
            suspended = False
            cold_starts += 1
            ready_at = t + platform.cold_start_ms
            resize(max(1, platform.min_cu), ready_at)

        # ---- connection setup
        while open_conns and open_conns[0] <= t:
            heapq.heappop(open_conns)
        if not pooled and len(open_conns) >= platform.max_connections:
            errors += 1                            # FATAL: sorry, too many clients already
            continue
        connect = POOLED_CONNECTION_MS if pooled else NEW_CONNECTION_MS * rng.uniform(0.8, 1.2)
        backend_overhead = 0.0 if pooled else 1.5   # each new backend warms its caches

        # ---- run the query on the earliest free slot
        free_at = heapq.heappop(slots)
        start = max(t + connect, free_at, ready_at)
        end = start + service_ms * rng.uniform(0.7, 1.3) + backend_overhead
        heapq.heappush(slots, end)
        heapq.heappush(open_conns, end)
        latencies.append(end - t)

    advance_to(duration_s * 1000)
    hours = duration_s / 3600
    if platform.serverless:
        cost = cu_seconds / 3600 * PRICE_SERVERLESS
    else:
        cost = platform.max_cu * hours * PRICE_PROVISIONED
    return {
        "platform": platform.name, "requests": len(arrivals), "errors": errors,
        "p50_ms": percentile(latencies, 50) if latencies else 0.0,
        "p95_ms": percentile(latencies, 95) if latencies else 0.0,
        "p99_ms": percentile(latencies, 99) if latencies else 0.0,
        "max_ms": max(latencies) if latencies else 0.0,
        "cold_starts": cold_starts, "cu_hours": cu_seconds / 3600, "cost": cost,
    }


PLATFORMS = [
    Platform("provisioned 1 CU", 1, 1, serverless=False),
    Platform("provisioned 4 CU", 4, 4, serverless=False),
    Platform("serverless 0-8 CU", 0, 8, serverless=True),
    Platform("serverless 1-8 CU", 1, 8, serverless=True),
]


def fmt_ms(value: float, width: int) -> str:
    text = f"{value:.1f}" if value < 10_000 else f"{value / 1000:.0f} s"
    return text.rjust(width)


def demo() -> None:
    for kind in ("steady", "bursty", "nightly"):
        arrivals = workload(kind)
        print(f"== {kind} workload: {len(arrivals):,} requests in one hour, pooled connections")
        print(f"  {'platform':<20}{'p50 ms':>8}{'p95':>8}{'p99':>9}{'max':>9}{'cold':>6}{'CU-h':>7}{'$ / h':>8}")
        for platform in PLATFORMS:
            r = simulate(platform, arrivals)
            print(f"  {r['platform']:<20}{fmt_ms(r['p50_ms'], 8)}{fmt_ms(r['p95_ms'], 8)}"
                  f"{fmt_ms(r['p99_ms'], 9)}{fmt_ms(r['max_ms'], 9)}{r['cold_starts']:>6}"
                  f"{r['cu_hours']:>7.2f}{r['cost']:>8.3f}")
        print()

    print("== Bursty workload from serverless functions: a new connection per request")
    arrivals = workload("bursty")
    print(f"  {'platform':<20}{'connections':>12}{'p50 ms':>8}{'p99':>9}{'errors':>8}")
    for platform in (PLATFORMS[1], PLATFORMS[2], PLATFORMS[3]):
        for pooled in (False, True):
            r = simulate(platform, arrivals, pooled=pooled)
            print(f"  {r['platform']:<20}{'pooled' if pooled else 'new each':>12}{fmt_ms(r['p50_ms'], 8)}"
                  f"{fmt_ms(r['p99_ms'], 9)}{r['errors']:>8,}")


if __name__ == "__main__":
    demo()
