"""CDN-style caching for static content: edges, an origin shield, HTTP freshness, revalidation.

A content delivery network keeps copies of static files (images, scripts, style sheets) on edge
servers close to the users. Whether an edge may answer by itself is decided by HTTP headers:

* `Cache-Control: max-age=N` (any cache) and `s-maxage=N` (shared caches only, wins over
  max-age); `no-store` and `private` keep the response out of the CDN; `no-cache` means "store
  it, but ask the origin every time"; `stale-while-revalidate=N` lets an edge answer with a stale
  copy for N more seconds while it refreshes in the background.
* `ETag` + `If-None-Match`: a stale copy is revalidated; if it did not change, the origin
  answers `304 Not Modified` without a body.
* `Vary: Accept-Encoding`: the request header is part of the cache key (gzip and brotli copies).
* Tiered caching: edges fetch from a regional *origin shield* instead of the origin, so a file
  requested in 3 regions costs the origin one request, not three.
* Fingerprinted names (`app.3f9a1c.js`) with `immutable` never need a purge: a deployment
  changes the name, and the HTML that references it is revalidated on every visit.

    python labs/lab11/cdn.py
"""

from __future__ import annotations

import hashlib
import random
from collections import OrderedDict
from dataclasses import dataclass, field

from caching import ZipfSampler

CLIENT_EDGE_MS = 12        # user to nearest edge
EDGE_SHIELD_MS = 35        # edge to regional shield
TO_ORIGIN_MS = 140         # edge or shield to the origin data center
ORIGIN_WORK_MS = 8         # origin reads the file and builds the response


def parse_cache_control(value: str) -> dict:
    """'public, max-age=60, s-maxage=300' -> {'public': True, 'max-age': 60, 's-maxage': 300}."""
    out = {}
    for part in filter(None, (p.strip().lower() for p in value.split(","))):
        name, _, arg = part.partition("=")
        out[name] = int(arg) if arg.isdigit() else True
    return out


@dataclass
class Response:
    status: int
    headers: dict
    body: bytes = b""
    latency_ms: float = 0.0
    cache: str = ""          # HIT, MISS, REVALIDATED, STALE, BYPASS (the X-Cache header)


@dataclass
class Origin:
    """The web server that owns the files."""
    files: dict = field(default_factory=dict)     # path -> (body, cache-control, vary)
    requests: int = 0
    bytes_sent: int = 0

    def publish(self, path: str, body: bytes, cache_control: str, vary: str = "") -> None:
        self.files[path] = (body, cache_control, vary)

    @staticmethod
    def etag(body: bytes) -> str:
        return '"' + hashlib.sha256(body).hexdigest()[:12] + '"'

    def fetch(self, path: str, headers: dict, if_none_match: str | None = None) -> Response:
        self.requests += 1
        latency = TO_ORIGIN_MS + ORIGIN_WORK_MS
        if path not in self.files:
            return Response(404, {"cache-control": "max-age=10"}, b"", latency)
        body, cache_control, vary = self.files[path]
        if headers.get("accept-encoding") == "br":
            body = body[: len(body) * 3 // 4]           # pretend brotli is 25% smaller than gzip
        tag = self.etag(body)
        out = {"cache-control": cache_control, "etag": tag}
        if vary:
            out["vary"] = vary
        if if_none_match == tag:
            return Response(304, out, b"", latency)
        self.bytes_sent += len(body)
        return Response(200, out, body, latency)


class EdgeCache:
    """One CDN cache server. Its upstream is the origin or another EdgeCache (a shield)."""

    def __init__(self, name: str, upstream, clock, capacity_bytes: int = 10_000_000,
                 hop_ms: float = TO_ORIGIN_MS) -> None:
        self.name, self.upstream, self.clock = name, upstream, clock
        self.capacity_bytes, self.hop_ms = capacity_bytes, hop_ms
        self.entries: OrderedDict = OrderedDict()   # cache key -> [response, stored_at, used bytes]
        self.used = 0
        self.vary_of: dict[str, str] = {}           # path -> Vary header seen from upstream
        self.stats = {"HIT": 0, "MISS": 0, "REVALIDATED": 0, "STALE": 0, "BYPASS": 0}

    def _key(self, path: str, headers: dict) -> tuple:
        vary = self.vary_of.get(path, "")
        return (path,) + tuple(headers.get(h.strip().lower(), "") for h in vary.split(",") if h.strip())

    @staticmethod
    def _ttl(cc: dict) -> int:
        return cc.get("s-maxage", cc.get("max-age", 0))

    def _store(self, key: tuple, response: Response) -> None:
        size = len(response.body) + 200
        if key in self.entries:
            self.used -= self.entries.pop(key)[2]
        while self.entries and self.used + size > self.capacity_bytes:
            self.used -= self.entries.popitem(last=False)[1][2]
        self.entries[key] = [response, self.clock.now, size]
        self.used += size

    def _upstream(self, path, headers, if_none_match=None) -> Response:
        if isinstance(self.upstream, EdgeCache):
            response = self.upstream.fetch(path, headers, if_none_match)
            return Response(response.status, dict(response.headers), response.body,
                            response.latency_ms - CLIENT_EDGE_MS + self.hop_ms, response.cache)
        response = self.upstream.fetch(path, headers, if_none_match)
        response.latency_ms += self.hop_ms - TO_ORIGIN_MS
        return response

    def fetch(self, path: str, headers: dict | None = None, if_none_match: str | None = None) -> Response:
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        key = self._key(path, headers)
        entry = self.entries.get(key)
        if entry is not None:
            cached, stored_at, _ = entry
            cc = parse_cache_control(cached.headers["cache-control"])
            age = (self.clock.now - stored_at) / 1000
            self.entries.move_to_end(key)
            if age < self._ttl(cc) and "no-cache" not in cc:
                return self._answer(cached, "HIT", CLIENT_EDGE_MS, age, if_none_match)
            if age < self._ttl(cc) + cc.get("stale-while-revalidate", 0):
                self._revalidate(key, path, headers, cached)      # in the background
                return self._answer(cached, "STALE", CLIENT_EDGE_MS, age, if_none_match)
            fresh = self._revalidate(key, path, headers, cached)
            label = "REVALIDATED" if fresh.status == 304 else "MISS"
            return self._answer(self.entries[key][0] if key in self.entries else fresh, label,
                                CLIENT_EDGE_MS + fresh.latency_ms, 0, if_none_match)
        response = self._upstream(path, headers)
        cc = parse_cache_control(response.headers.get("cache-control", ""))
        if "no-store" in cc or "private" in cc:
            self.stats["BYPASS"] += 1
            response.latency_ms += CLIENT_EDGE_MS
            response.cache = "BYPASS"
            return response
        if "vary" in response.headers:
            self.vary_of[path] = response.headers["vary"]
            key = self._key(path, headers)
        self._store(key, response)
        return self._answer(response, "MISS", CLIENT_EDGE_MS + response.latency_ms, 0, if_none_match)

    def _revalidate(self, key, path, headers, cached: Response) -> Response:
        fresh = self._upstream(path, headers, cached.headers.get("etag"))
        if fresh.status == 304:
            merged = Response(cached.status, {**cached.headers, **fresh.headers}, cached.body)
            self._store(key, merged)
        elif fresh.status == 200:
            self._store(key, fresh)
        return fresh

    def _answer(self, cached: Response, label: str, latency: float, age: float,
                if_none_match: str | None) -> Response:
        self.stats[label] += 1
        headers = {**cached.headers, "age": str(int(age)), "x-cache": f"{label} from {self.name}"}
        if if_none_match is not None and if_none_match == cached.headers.get("etag"):
            return Response(304, headers, b"", latency, label)
        return Response(cached.status, headers, cached.body, latency, label)

    def purge(self, prefix: str) -> int:
        """Invalidate every cached copy whose path starts with prefix."""
        doomed = [k for k in self.entries if k[0].startswith(prefix)]
        for k in doomed:
            self.used -= self.entries.pop(k)[2]
        return len(doomed)


# ===================================================================== demos
def build_site(origin: Origin, n_images: int = 60) -> list[str]:
    origin.publish("/index.html", b"<html>app.3f9a1c.js</html>", "no-cache")
    origin.publish("/static/app.3f9a1c.js", b"js" * 40_000, "public, max-age=31536000, immutable",
                   vary="Accept-Encoding")
    origin.publish("/static/site.css", b"css" * 5_000, "public, max-age=300")
    origin.publish("/api/cart", b'{"items": 2}', "private, max-age=0")
    paths = []
    for i in range(n_images):
        path = f"/img/product-{i}.webp"
        origin.publish(path, bytes([i % 256]) * (20_000 + 500 * i), "public, max-age=86400")
        paths.append(path)
    return paths


def traffic(shield: bool, n_requests: int = 6_000, seed: int = 3) -> dict:
    from caching import Clock
    clock, origin = Clock(), Origin()
    images = build_site(origin)
    upstream = EdgeCache("shield-eu", origin, clock, hop_ms=TO_ORIGIN_MS) if shield else origin
    edges = [EdgeCache(f"edge-{r}", upstream, clock, capacity_bytes=1_500_000,
                       hop_ms=EDGE_SHIELD_MS if shield else TO_ORIGIN_MS)
             for r in ("cairo", "frankfurt", "dubai")]
    rng, sampler = random.Random(seed), ZipfSampler(len(images), 0.9, seed)
    latencies = []
    for _ in range(n_requests):
        edge = edges[rng.randrange(3)]
        latencies.append(edge.fetch(images[sampler.sample()]).latency_ms)
        clock.advance(10)
    hits = sum(e.stats["HIT"] for e in edges)
    return {"edge_hit": hits / n_requests, "origin_requests": origin.requests,
            "origin_mb": origin.bytes_sent / 1e6, "mean_ms": sum(latencies) / n_requests}


def demo() -> None:
    from caching import Clock, percentile  # noqa: F401
    print("== 6,000 image requests from 3 regions (60 images, Zipf 0.9, 1.5 MB per edge)")
    for shield in (False, True):
        r = traffic(shield)
        print(f"  shield={shield!s:<5} edge hit {r['edge_hit']:.1%}, origin requests {r['origin_requests']:>4},"
              f" origin egress {r['origin_mb']:.1f} MB, mean latency {r['mean_ms']:.1f} ms")

    clock, origin = Clock(), Origin()
    build_site(origin)
    edge = EdgeCache("edge-cairo", origin, clock)

    print("\n== Freshness rules, request by request")
    steps = [
        ("GET /static/site.css", "/static/site.css", {}, 0),
        ("GET /static/site.css again", "/static/site.css", {}, 1_000),
        ("GET /static/site.css after 301 s", "/static/site.css", {}, 300_000),
        ("GET /index.html (no-cache)", "/index.html", {}, 0),
        ("GET /index.html again", "/index.html", {}, 1_000),
        ("GET /api/cart (private)", "/api/cart", {}, 0),
        ("GET app.js, gzip", "/static/app.3f9a1c.js", {"Accept-Encoding": "gzip"}, 0),
        ("GET app.js, br", "/static/app.3f9a1c.js", {"Accept-Encoding": "br"}, 0),
        ("GET app.js, gzip again", "/static/app.3f9a1c.js", {"Accept-Encoding": "gzip"}, 0),
    ]
    for label, path, headers, wait in steps:
        clock.advance(wait)
        before = origin.requests
        r = edge.fetch(path, headers)
        print(f"  {label:<34} {r.status} {r.cache:<11} {len(r.body):>7,} B  {r.latency_ms:6.1f} ms"
              f"  origin +{origin.requests - before}")
    print(f"  entries for app.js (Vary: Accept-Encoding): "
          f"{sum(1 for k in edge.entries if k[0] == '/static/app.3f9a1c.js')}")

    print("\n== A deployment changes site.css and app.js")
    origin.publish("/static/site.css", b"CSS" * 5_000, "public, max-age=300")
    origin.publish("/static/app.7b20e4.js", b"JS" * 40_000, "public, max-age=31536000, immutable")
    origin.publish("/index.html", b"<html>app.7b20e4.js</html>", "no-cache")
    clock.advance(10_000)
    css = edge.fetch("/static/site.css")
    html = edge.fetch("/index.html")
    print(f"  site.css (unversioned): edge still serves the {'OLD' if css.body[:3] == b'css' else 'NEW'} file"
          f" ({css.cache}) until max-age ends or someone purges")
    print(f"  index.html: {html.cache}, now references {html.body.decode()[6:-7]}: the new script is a new URL,"
          " so no purge is needed")
    print(f"  purge('/static/site.css') removed {edge.purge('/static/site.css')} entry; next GET: "
          f"{edge.fetch('/static/site.css').cache}")

    print("\n== stale-while-revalidate")
    origin.publish("/feed.json", b"[1,2,3]", "public, max-age=60, stale-while-revalidate=30")
    edge.fetch("/feed.json")
    for wait, note in ((61_000, "61 s: stale copy served, refresh starts"), (1_000, "62 s: refreshed copy")):
        clock.advance(wait)
        r = edge.fetch("/feed.json")
        print(f"  {note:<40} {r.cache:<6} {r.latency_ms:5.1f} ms")


if __name__ == "__main__":
    demo()
