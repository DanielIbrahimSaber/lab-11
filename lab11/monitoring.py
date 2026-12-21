"""Performance monitoring: metrics, histograms, alert rules, and an HTML dashboard.

A monitoring stack has four parts, all implemented here in miniature:

1. Instrumentation: the application updates *counters* (only go up: requests, cache hits),
   *gauges* (go up and down: connections in use) and *histograms* (latency, counted into fixed
   buckets) in a registry.
2. Exposition and scraping: a scraper reads the registry every 10 s in the Prometheus text
   format and stores each value as a time series.
3. Queries: rates are differences between scrapes (`rate()`), percentiles are estimated from
   histogram buckets (`histogram_quantile()`), hit ratios are ratios of counter rates.
4. Alerts and dashboards: a rule such as "p99 > 2 ms for 30 s" goes pending, then firing; the
   dashboard plots the series so a person can see what happened and when.

The incident: an application with an L1 cache, Redis, and the database serves 300 requests per
second for 10 minutes. At minute 4 Redis restarts empty. The dashboard shows the hit ratio
collapse, the database absorb the load (its buffer pool misses climb), p99 jump, and the alert fire
and resolve as the cache warms up again.

    python labs/lab11/monitoring.py            # writes labs/lab11/out/dashboard.html
"""

from __future__ import annotations

import argparse
import bisect
import html
import json
import math
from pathlib import Path

from caching import AppServer, Clock, LocalCache, MiniRedis, ProductDB, ZipfSampler, percentile

DEFAULT_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


# ===================================================================== instrumentation
class Counter:
    def __init__(self, name: str, help_: str, labels: tuple = ()) -> None:
        self.name, self.help, self.labels, self.values = name, help_, labels, {}

    def inc(self, by: float = 1.0, **labels) -> None:
        if by < 0:
            raise ValueError("a counter only goes up")
        key = tuple(labels.get(l, "") for l in self.labels)
        self.values[key] = self.values.get(key, 0.0) + by


class Gauge(Counter):
    def set(self, value: float, **labels) -> None:
        self.values[tuple(labels.get(l, "") for l in self.labels)] = value

    def inc(self, by: float = 1.0, **labels) -> None:
        key = tuple(labels.get(l, "") for l in self.labels)
        self.values[key] = self.values.get(key, 0.0) + by


class Histogram:
    """Cumulative buckets like Prometheus: bucket le=x counts observations <= x."""

    def __init__(self, name: str, help_: str, buckets=DEFAULT_BUCKETS) -> None:
        self.name, self.help, self.buckets = name, help_, tuple(buckets)
        self.counts = [0] * (len(self.buckets) + 1)      # last one is +Inf
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.counts[bisect.bisect_left(self.buckets, value)] += 1
        self.sum += value
        self.count += 1

    def cumulative(self) -> list[int]:
        out, total = [], 0
        for c in self.counts:
            total += c
            out.append(total)
        return out


def histogram_quantile(q: float, bounds: tuple, cumulative: list[float]) -> float:
    """Prometheus' estimate: find the bucket holding rank q*total, interpolate linearly inside it."""
    total = cumulative[-1]
    if total == 0:
        return math.nan
    rank = q * total
    i = next(i for i, c in enumerate(cumulative) if c >= rank)
    if i == len(bounds):                 # in the +Inf bucket: the best answer is the top bound
        return bounds[-1]
    lower = 0.0 if i == 0 else bounds[i - 1]
    below = 0.0 if i == 0 else cumulative[i - 1]
    in_bucket = cumulative[i] - below
    return lower + (bounds[i] - lower) * ((rank - below) / in_bucket if in_bucket else 1.0)


class Registry:
    def __init__(self) -> None:
        self.metrics: dict[str, object] = {}

    def add(self, metric):
        self.metrics[metric.name] = metric
        return metric

    def exposition(self) -> str:
        """The Prometheus text format that a scraper reads from /metrics."""
        lines = []
        for m in self.metrics.values():
            kind = "histogram" if isinstance(m, Histogram) else "gauge" if isinstance(m, Gauge) else "counter"
            lines += [f"# HELP {m.name} {m.help}", f"# TYPE {m.name} {kind}"]
            if isinstance(m, Histogram):
                for bound, c in zip(list(m.buckets) + ["+Inf"], m.cumulative()):
                    lines.append(f'{m.name}_bucket{{le="{bound}"}} {c}')
                lines += [f"{m.name}_sum {m.sum:.3f}", f"{m.name}_count {m.count}"]
            else:
                for key, value in sorted(m.values.items()):
                    label = ",".join(f'{l}="{v}"' for l, v in zip(m.labels, key))
                    lines.append(f"{m.name}{{{label}}} {value:g}" if label else f"{m.name} {value:g}")
        return "\n".join(lines) + "\n"


# ===================================================================== alerting
class AlertRule:
    """Fires when `condition(sample)` holds for `for_s` seconds, like a Prometheus alerting rule."""

    def __init__(self, name: str, condition, for_s: float, severity: str, summary: str) -> None:
        self.name, self.condition, self.for_s = name, condition, for_s
        self.severity, self.summary = severity, summary
        self.state, self.since = "inactive", None
        self.events: list[tuple[float, str]] = []

    def evaluate(self, t: float, sample: dict) -> str:
        if self.condition(sample):
            if self.state == "inactive":
                self.state, self.since = "pending", t
                self.events.append((t, "pending"))
            if self.state == "pending" and t - self.since >= self.for_s:
                self.state = "firing"
                self.events.append((t, "firing"))
        elif self.state != "inactive":
            if self.state == "firing":
                self.events.append((t, "resolved"))
            self.state, self.since = "inactive", None
        return self.state


# ===================================================================== the incident
def incident_run(minutes: int = 10, rps: int = 300, restart_at_s: int = 240,
                 scrape_s: int = 10, warmup_s: int = 600, seed: int = 11) -> dict:
    clock = Clock()
    db = ProductDB(5_000, buffer_frames=60)
    redis = MiniRedis(clock, max_keys=10_000)
    app = AppServer("app1", db, redis, LocalCache(clock, 300, ttl_ms=5_000), redis_ttl_ms=900_000)
    sampler = ZipfSampler(5_000, 1.0, seed)
    for _ in range(warmup_s * rps):               # the service has been running for a while
        app.get(sampler.sample())
        clock.advance(1000 / rps)
    app.served = {"L1": 0, "Redis": 0, "DB": 0}
    redis.stats.update(hits=0, misses=0)

    reg = Registry()
    requests = reg.add(Counter("app_requests_total", "Reads served, by the tier that answered", ("tier",)))
    latency = reg.add(Histogram("app_request_duration_ms", "Read latency in milliseconds"))
    redis_ops = reg.add(Counter("redis_keyspace_total", "Redis lookups", ("result",)))
    db_queries = reg.add(Counter("db_queries_total", "Queries run by the database"))
    db_blocks = reg.add(Counter("db_blocks_total", "Buffer pool page accesses", ("result",)))
    redis_keys = reg.add(Gauge("redis_keys", "Keys currently in Redis"))

    rules = [
        AlertRule("RedisHitRatioLow", lambda s: s["redis_hit"] < 0.7, 20, "warning",
                  "Redis hit ratio below 70% for 20 s"),
        AlertRule("ReadLatencyP99High", lambda s: s["p99"] > 2.0, 30, "critical",
                  "p99 read latency above 2 ms for 30 s"),
    ]
    series = {k: [] for k in ("t", "L1", "Redis", "DB", "p50", "p99", "p99_exact", "redis_hit",
                              "buffer_hit", "db_qps")}
    prev = None
    exact_window: list[float] = []
    exposition_sample = ""
    step = 1000 / rps
    for i in range(minutes * 60 * rps):
        if i == restart_at_s * rps:
            redis.data.clear()
            redis.expires.clear()                 # restart without persistence
        _, cost, tier = app.get(sampler.sample())
        requests.inc(tier=tier)
        latency.observe(cost)
        exact_window.append(cost)
        clock.advance(step)
        if (i + 1) % (scrape_s * rps) == 0:       # ---- a scrape
            redis_ops.values = {("hit",): redis.stats["hits"], ("miss",): redis.stats["misses"]}
            db_queries.values = {(): db.queries}
            db_blocks.values = {("hit",): db.pool.hits, ("read",): db.pool.reads}
            redis_keys.set(len(redis.data))
            snap = {"t": (i + 1) / rps, "req": dict(requests.values), "lat": latency.cumulative(),
                    "rh": redis.stats["hits"], "rm": redis.stats["misses"], "q": db.queries,
                    "bh": db.pool.hits, "br": db.pool.reads}
            if prev is not None:
                def rate(key, sub=None):
                    a = snap[key] if sub is None else snap[key].get(sub, 0)
                    b = prev[key] if sub is None else prev[key].get(sub, 0)
                    return (a - b) / scrape_s
                window = [a - b for a, b in zip(snap["lat"], prev["lat"])]
                rh, rm = rate("rh"), rate("rm")
                bh, br = rate("bh"), rate("br")
                sample = {
                    "t": snap["t"], "L1": rate("req", ("L1",)), "Redis": rate("req", ("Redis",)),
                    "DB": rate("req", ("DB",)),
                    "p50": histogram_quantile(0.5, latency.buckets, window),
                    "p99": histogram_quantile(0.99, latency.buckets, window),
                    "p99_exact": percentile(exact_window, 99),
                    "redis_hit": rh / (rh + rm) if rh + rm else 1.0,
                    "buffer_hit": bh / (bh + br) if bh + br else 1.0,
                    "db_qps": rate("q"),
                }
                for key, value in sample.items():
                    series[key].append(value)
                for rule in rules:
                    rule.evaluate(snap["t"], sample)
            if snap["t"] == 120:
                exposition_sample = reg.exposition()
            prev, exact_window = snap, []
    return {"series": series, "rules": rules, "exposition": exposition_sample,
            "restart_at": restart_at_s, "rps": rps}


# ===================================================================== dashboard
CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;
--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--series-3:#00a888}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;
--series-2:#e76624;--series-3:#00a888}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
padding:24px;min-height:100vh;box-sizing:border-box}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 10px}
.sub{color:var(--text-secondary);margin:0 0 18px;max-width:900px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .v{font-size:26px;font-weight:600}.tile .l{color:var(--text-secondary);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px}
.card h3{font-size:13px;margin:0 0 2px}.card .u{color:var(--text-secondary);font-size:12px;margin:0 0 6px}
.legend{display:flex;gap:14px;color:var(--text-secondary);font-size:12px;margin-bottom:4px}
.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:5px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
padding:6px 9px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:5}
.tip b{color:var(--text-primary)}.tip .k{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid)}th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:500}
details{margin-top:8px}summary{cursor:pointer;color:var(--text-secondary);font-size:12px}
.left th,.left td{text-align:left}
.status{display:inline-flex;align-items:center;gap:6px}.dot{width:9px;height:9px;border-radius:50%}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('svg[data-chart]').forEach(svg=>{
  const d=JSON.parse(svg.dataset.chart);const hair=svg.querySelector('.hair');
  function show(ev){const r=svg.getBoundingClientRect();const vx=(ev.clientX-r.left)*d.w/r.width;
    let i=Math.round((vx-d.x0)/(d.x1-d.x0)*(d.t.length-1));i=Math.max(0,Math.min(d.t.length-1,i));
    const x=d.x0+(d.x1-d.x0)*i/(d.t.length-1);hair.setAttribute('x1',x);hair.setAttribute('x2',x);
    hair.style.display='';tip.replaceChildren();const h=document.createElement('div');
    h.textContent='t = '+d.t[i]+' s';tip.appendChild(h);
    d.s.forEach(s=>{const row=document.createElement('div');const k=document.createElement('span');k.className='k';
      k.style.background=s.c;const b=document.createElement('b');b.textContent=s.v[i].toFixed(d.p)+' '+d.u;
      row.append(k,b,document.createTextNode('  '+s.n));tip.appendChild(row);});
    tip.style.display='block';tip.style.left=(ev.clientX+14)+'px';tip.style.top=(ev.clientY+10)+'px';}
  svg.addEventListener('pointermove',show);
  svg.addEventListener('pointerleave',()=>{tip.style.display='none';hair.style.display='none';});
});
"""


def line_chart(title: str, unit: str, t: list[float], series: list[tuple[str, str, list[float]]],
               precision: int = 1, threshold: float | None = None, marker_t: float | None = None) -> str:
    """One measure per chart (one y axis); legend plus direct end labels; crosshair tooltip."""
    w, h, x0, x1, y0, y1 = 640, 220, 46, 560, 12, 190
    top = max(max(v) for _, _, v in series)
    if threshold is not None:
        top = max(top, threshold)
    step = 10 ** math.floor(math.log10(top)) if top > 0 else 1
    nice = next(m * step for m in (1, 2, 2.5, 5, 10) if m * step >= top)
    sx = lambda i: x0 + (x1 - x0) * i / (len(t) - 1)
    sy = lambda v: y1 - (y1 - y0) * v / nice
    parts = []
    for k in range(5):                                       # recessive grid and y ticks
        v = nice * k / 4
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" '
                     f'stroke="var({"--axis" if k == 0 else "--grid"})" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for i, tv in enumerate(t):                               # x ticks every 2 minutes
        if tv % 120 == 0:
            parts.append(f'<text x="{sx(i):.1f}" y="{y1 + 16}" text-anchor="middle">{tv / 60:g} min</text>')
    if marker_t is not None:
        i = min(range(len(t)), key=lambda j: abs(t[j] - marker_t))
        parts.append(f'<line x1="{sx(i):.1f}" x2="{sx(i):.1f}" y1="{y0}" y2="{y1}" stroke="var(--text-secondary)" '
                     f'stroke-dasharray="3 3"/><text x="{sx(i) + 4:.1f}" y="{y0 + 10}">Redis restart</text>')
    if threshold is not None:
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{sy(threshold):.1f}" y2="{sy(threshold):.1f}" '
                     f'stroke="var(--critical)" stroke-dasharray="5 4" stroke-width="1"/>'
                     f'<text x="{x0 + 4}" y="{sy(threshold) - 4:.1f}">alert threshold {threshold:g}</text>')
    ends = []
    for name, color, values in series:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(values))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="2" '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
        ends.append([sy(values[-1]), name])
    ends.sort()
    for k in range(1, len(ends)):                            # keep end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
    for y, name in ends:
        parts.append(f'<text x="{x1 + 8}" y="{y + 4:.1f}" style="fill:var(--text-primary)">{html.escape(name)}</text>')
    parts.append(f'<line class="hair" x1="0" x2="0" y1="{y0}" y2="{y1}" stroke="var(--text-secondary)" '
                 f'stroke-width="1" style="display:none"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="transparent"/>')
    data = {"w": w, "x0": x0, "x1": x1, "t": [round(v) for v in t], "u": unit, "p": precision,
            "s": [{"n": n, "c": f"var({c})", "v": [round(x, 4) for x in v]} for n, c, v in series]}
    legend = "".join(f'<span><i style="background:var({c})"></i>{html.escape(n)}</span>' for n, c, _ in series) \
        if len(series) > 1 else ""
    rows = "".join(f"<tr><td>{tv:g}</td>" + "".join(f"<td>{v[i]:.{precision}f}</td>" for _, _, v in series) + "</tr>"
                   for i, tv in enumerate(t))
    table = (f'<details><summary>Table view</summary><table><tr><th>t (s)</th>'
             + "".join(f"<th>{html.escape(n)}</th>" for n, _, _ in series) + f"</tr>{rows}</table></details>")
    return (f'<div class="card"><h3>{html.escape(title)}</h3><p class="u">{html.escape(unit)}</p>'
            f'<div class="legend">{legend}</div>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}" '
            f"data-chart='{html.escape(json.dumps(data), quote=True)}'>{''.join(parts)}</svg>{table}</div>")


def table_card(title: str, header: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="card"><h3>{html.escape(title)}</h3><table><tr>{head}</tr>{body}</table></div>'


def benchmark_tables() -> list[str]:
    """Small versions of the other modules' experiments, for the dashboard's second section."""
    from caching import run_benchmark
    from learned_index import BPlusTree, PGMIndex, RMI, evaluate, make_keys
    from serverless import PLATFORMS, simulate, workload
    from timeseries import generate, load

    cache_rows = []
    for config in ("db", "redis", "l1+redis"):
        r = run_benchmark(config, n_requests=20_000)
        cache_rows.append([config, f"{r['mean_ms']:.3f}", f"{r['p99_ms']:.3f}", f"{r['DB']:.1%}",
                           f"{r['buffer_hit']:.1%}", f"{r['db_queries']:,}"])
    arrivals = workload("bursty", seconds=1_800)
    sl_rows = []
    for p in PLATFORMS:
        r = simulate(p, arrivals, duration_s=1_800)
        sl_rows.append([p.name, f"{r['p50_ms']:.1f}", f"{r['p99_ms']:.1f}", r["cold_starts"],
                        f"{r['cu_hours']:.2f}", f"{r['cost']:.3f}"])
    keys = make_keys("lognormal", 50_000)
    li_rows = []
    for name, index in (("B+tree (fanout 64)", BPlusTree(keys)), ("RMI (1,000 leaves)", RMI(keys)),
                        ("PGM (eps 32)", PGMIndex(keys, 32))):
        r = evaluate(index, keys, probes=2_000)
        li_rows.append([name, f"{r['comparisons']:.1f}", f"{r['size'] / 1024:.1f}"])
    rows = generate(devices=20, hours=12)
    table, store = load(rows)
    ts_rows = [["row table + B-tree", f"{table.size_bytes() / 1e6:.2f}"],
               ["hypertable (compressed + open chunks)", f"{store.size_bytes() / 1e6:.2f}"]]
    return [
        table_card("Cache tiers, Zipf reads (ms)", ["tiers", "mean", "p99", "to DB", "buffer hit", "DB queries"],
                   cache_rows),
        table_card("Serverless vs provisioned, bursty 30 min", ["platform", "p50 ms", "p99 ms", "cold starts",
                                                                "CU-h", "$"], sl_rows),
        table_card("Learned vs B+tree, 50,000 lognormal keys", ["index", "comparisons", "size KB"], li_rows),
        table_card("Time-series storage, 172,800 readings", ["layout", "MB"], ts_rows),
    ]


def build_dashboard(run: dict, extra_cards: list[str]) -> str:
    s, rules = run["series"], run["rules"]
    t = s["t"]
    total = sum(s["L1"]) + sum(s["Redis"]) + sum(s["DB"])
    fired = [(r, e) for r in rules for e in r.events if e[1] == "firing"]
    tiles = [
        ("Reads answered by a cache", f"{(sum(s['L1']) + sum(s['Redis'])) / total:.1%}"),
        ("Worst 10 s p99 (ms)", f"{max(s['p99']):.2f}"),
        ("Peak DB queries / s", f"{max(s['db_qps']):.0f}"),
        ("Alerts fired", str(len(fired))),
    ]
    tile_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{html.escape(l)}</div></div>'
                        for l, v in tiles)
    marker = run["restart_at"]
    charts = [
        line_chart("Reads per second, by the tier that answered", "requests / s", t,
                   [("L1", "--series-1", s["L1"]), ("Redis", "--series-2", s["Redis"]), ("DB", "--series-3", s["DB"])],
                   0, marker_t=marker),
        line_chart("Read latency p99 (from histogram buckets)", "ms", t,
                   [("p99 estimate", "--series-1", s["p99"]), ("p99 exact", "--series-2", s["p99_exact"])],
                   2, threshold=2.0, marker_t=marker),
        line_chart("Redis hit ratio", "% of Redis lookups", t, [("hit ratio", "--series-1",
                   [100 * v for v in s["redis_hit"]])], 1, threshold=70, marker_t=marker),
        line_chart("Database buffer pool hit ratio", "% of page accesses", t,
                   [("buffer hit", "--series-1", [100 * v for v in s["buffer_hit"]])], 1, marker_t=marker),
    ]
    alert_rows = []
    colors = {"warning": "--warning", "critical": "--critical"}
    for rule in rules:
        for when, state in rule.events:
            alert_rows.append(f'<tr><td><span class="status"><span class="dot" style="background:var('
                              f'{colors[rule.severity]})"></span>{html.escape(rule.severity)}</span></td>'
                              f"<td>{html.escape(rule.name)}</td><td>{html.escape(state)}</td>"
                              f"<td>{when / 60:.2f} min</td><td>{html.escape(rule.summary)}</td></tr>")
    alerts = ('<div class="card"><h3>Alert timeline</h3><table class="left"><tr><th>severity</th><th>rule</th><th>state</th>'
              f'<th>at</th><th>condition</th></tr>{"".join(alert_rows)}</table></div>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lab 11 performance dashboard</title><style>{CSS}</style></head>
<body><div class="viz-root">
<h1>Lab 11 performance dashboard</h1>
<p class="sub">Simulated run: {run['rps']} reads/s for 10 minutes through L1 + Redis + database. Redis restarts empty at
minute {marker / 60:g}. Each point is one 10-second scrape. All numbers come from the lab's simulator.</p>
<div class="tiles">{tile_html}</div>
<h2>The incident</h2><div class="grid">{''.join(charts)}</div>
<h2>Alerts</h2>{alerts}
<h2>Benchmarks from the other parts of the lab</h2><div class="grid">{''.join(extra_cards)}</div>
<div class="tip" id="tip"></div></div><script>{JS}</script></body></html>
"""


def demo(out: Path, with_benchmarks: bool = True) -> None:
    run = incident_run()
    s = run["series"]
    print("== Incident run: 300 reads/s, Redis restarts empty at minute 4 (one line per minute)")
    print(f"  {'min':>4}{'L1/s':>7}{'Redis/s':>9}{'DB/s':>7}{'redis hit':>11}{'buffer hit':>12}{'p99 est':>9}{'p99 exact':>11}")
    for i, t in enumerate(s["t"]):
        if t % 60 == 0 or 240 <= t <= 300:
            print(f"  {t / 60:>4.1f}{s['L1'][i]:>7.0f}{s['Redis'][i]:>9.0f}{s['DB'][i]:>7.0f}{s['redis_hit'][i]:>11.1%}"
                  f"{s['buffer_hit'][i]:>12.1%}{s['p99'][i]:>9.2f}{s['p99_exact'][i]:>11.2f}")
    print("\n== Alert events")
    for rule in run["rules"]:
        for when, state in rule.events:
            print(f"  {when / 60:5.2f} min  {rule.name:<20} {state}")
    print("\n== Part of /metrics at minute 2 (Prometheus text format)")
    print("  " + "\n  ".join(run["exposition"].splitlines()[:16]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_dashboard(run, benchmark_tables() if with_benchmarks else []), encoding="utf-8")
    print(f"\n== Dashboard written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "dashboard.html")
    parser.add_argument("--no-benchmarks", action="store_true", help="skip the benchmark tables (faster)")
    args = parser.parse_args()
    demo(args.out, not args.no_benchmarks)
