"""Time-series storage: a row table versus time-partitioned, compressed column chunks.

Time-series data (sensor readings, metrics, prices) is appended in time order, almost never
updated, queried by time range, aggregated into coarser buckets, and deleted by age. A
time-series engine (TimescaleDB, InfluxDB, Prometheus' TSDB, ClickHouse) exploits all of that:

* Chunks: rows are split by time (here one chunk per hour, like a TimescaleDB "hypertable"), so
  a time-range query reads only the chunks that overlap it ("chunk exclusion").
* Columnar compression of closed chunks: segment by device, order by time, store each column
  separately. Timestamps become delta-of-delta (a fixed 10 s interval encodes as zeros), values
  become deltas of scaled integers, and every integer is a zigzag varint (small numbers, few bytes).
* Continuous aggregates: hourly rollups are materialized once and refreshed only for chunks that
  changed. A real-time aggregate adds the not-yet-materialized raw rows.
* Retention: dropping a whole old chunk is a metadata operation; DELETE of the same rows in a row
  table rewrites pages and leaves dead tuples for VACUUM.

    python labs/lab11/timeseries.py
"""

from __future__ import annotations

import bisect
import random
import zlib
from collections import defaultdict

ROW_OVERHEAD = 24 + 4      # PostgreSQL heap tuple header + line pointer, in bytes
CHUNK_SECONDS = 3600


def row_bytes(row: tuple) -> int:
    """Heap size of one (ts timestamptz, device text, value float8) row."""
    return ROW_OVERHEAD + 8 + len(row[1]) + 1 + 8


# ===================================================================== data
def generate(devices: int = 40, hours: int = 24, step_s: int = 10, seed: int = 7) -> list[tuple]:
    """(ts, device, temperature) rows in arrival (time) order. Temperatures drift slowly."""
    rng = random.Random(seed)
    base = {f"dev-{d:03d}": 20.0 + rng.uniform(-3, 3) for d in range(devices)}
    temp = dict(base)
    rows = []
    for ts in range(0, hours * 3600, step_s):
        for device in temp:
            pull = 0.1 if temp[device] < base[device] - 1 else -0.1 if temp[device] > base[device] + 1 else 0.0
            temp[device] = round(temp[device] + rng.choice((-0.1, 0.0, 0.0, 0.1)) + pull, 1)
            rows.append((ts, device, temp[device]))
    return rows


# ===================================================================== encodings
def zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63)


def unzigzag(z: int) -> int:
    return (z >> 1) ^ -(z & 1)


def varint(n: int) -> bytes:
    """Unsigned LEB128: 7 bits per byte, high bit set while more bytes follow."""
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def read_varints(data: bytes) -> list[int]:
    out, n, shift = [], 0, 0
    for byte in data:
        n |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            out.append(n)
            n, shift = 0, 0
    return out


def encode_timestamps(ts: list[int]) -> bytes:
    """Count, first value, first delta, then (delta-of-delta, run length) pairs.

    Readings every 10 s give delta-of-delta 0 again and again, so a run of 358 zeros becomes two
    small numbers. All numbers are zigzag varints.
    """
    nums = [len(ts)]
    if ts:
        nums.append(zigzag(ts[0]))
    if len(ts) > 1:
        nums.append(zigzag(ts[1] - ts[0]))
        dods = [(ts[i] - ts[i - 1]) - (ts[i - 1] - ts[i - 2]) for i in range(2, len(ts))]
        i = 0
        while i < len(dods):
            j = i
            while j < len(dods) and dods[j] == dods[i]:
                j += 1
            nums += [zigzag(dods[i]), j - i]
            i = j
    return b"".join(varint(n) for n in nums)


def decode_timestamps(data: bytes) -> list[int]:
    nums = read_varints(data)
    count, out = nums[0], []
    if count:
        out.append(unzigzag(nums[1]))
    if count > 1:
        delta = unzigzag(nums[2])
        out.append(out[0] + delta)
        for k in range(3, len(nums), 2):
            dod, run = unzigzag(nums[k]), nums[k + 1]
            for _ in range(run):
                delta += dod
                out.append(out[-1] + delta)
    return out


def encode_values(values: list[float], scale: int = 10) -> bytes:
    """Fixed-point deltas: 20.3, 20.4, 20.4 -> 203, +1, 0 (zigzag varints)."""
    out, prev = bytearray(), 0
    for v in values:
        n = round(v * scale)
        out += varint(zigzag(n - prev))
        prev = n
    return bytes(out)


def decode_values(data: bytes, scale: int = 10) -> list[float]:
    out, n = [], 0
    for z in read_varints(data):
        n += unzigzag(z)
        out.append(n / scale)
    return out


# ===================================================================== row table
class RowTable:
    """A heap table in arrival order with a B-tree on ts (rows arrive sorted, so bisect works)."""

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.ts_index: list[int] = []
        self.rows_read = self.bytes_read = 0

    def insert(self, row: tuple) -> None:
        self.rows.append(row)
        self.ts_index.append(row[0])

    def size_bytes(self) -> int:
        heap = sum(row_bytes(r) for r in self.rows)
        index = len(self.rows) * 20            # B-tree entry: key + tuple id + item overhead
        return heap + index

    def range(self, start: int, end: int, device: str | None = None) -> list[tuple]:
        lo, hi = bisect.bisect_left(self.ts_index, start), bisect.bisect_left(self.ts_index, end)
        self.rows_read += hi - lo
        self.bytes_read += sum(row_bytes(r) for r in self.rows[lo:hi])
        return [r for r in self.rows[lo:hi] if device is None or r[1] == device]

    def delete_before(self, ts: int) -> int:
        cut = bisect.bisect_left(self.ts_index, ts)
        self.rows_read += cut                  # every deleted row is visited and marked dead
        del self.rows[:cut], self.ts_index[:cut]
        return cut


# ===================================================================== chunked store
class Chunk:
    def __init__(self, start: int) -> None:
        self.start, self.end = start, start + CHUNK_SECONDS
        self.rows: list[tuple] = []                       # uncompressed (open chunk), in ts order
        self.ts: list[int] = []                           # the open chunk's own index on ts
        self.segments: dict[str, tuple[bytes, bytes, int, int]] | None = None   # compressed
        self.min_ts = self.max_ts = None

    @property
    def compressed(self) -> bool:
        return self.segments is not None

    def compress(self) -> None:
        by_device = defaultdict(list)
        for ts, device, value in self.rows:
            by_device[device].append((ts, value))
        self.segments = {}
        for device, points in by_device.items():
            points.sort()
            ts = [p[0] for p in points]
            self.segments[device] = (encode_timestamps(ts), encode_values([p[1] for p in points]),
                                     ts[0], ts[-1])
        self.rows, self.ts = [], []

    def size_bytes(self) -> int:
        if not self.compressed:
            return sum(row_bytes(r) for r in self.rows) + 20 * len(self.rows)
        # one row per segment: device, two column blobs, min/max ts, plus its row overhead
        return sum(ROW_OVERHEAD + len(d) + 1 + len(t) + len(v) + 16 for d, (t, v, _, _) in self.segments.items())

    def scan(self, start: int, end: int, device: str | None, stats: dict) -> list[tuple]:
        if not self.compressed:
            lo, hi = bisect.bisect_left(self.ts, start), bisect.bisect_left(self.ts, end)
            stats["rows_read"] += hi - lo
            stats["bytes_read"] += sum(row_bytes(r) for r in self.rows[lo:hi])
            return [r for r in self.rows[lo:hi] if device is None or r[1] == device]
        out = []
        for name, (ts_blob, value_blob, lo, hi) in self.segments.items():
            if (device is not None and name != device) or hi < start or lo >= end:
                continue                           # skipped using segment metadata only
            ts, values = decode_timestamps(ts_blob), decode_values(value_blob)
            stats["rows_read"] += len(ts)
            stats["bytes_read"] += len(ts_blob) + len(value_blob)
            out += [(t, name, v) for t, v in zip(ts, values) if start <= t < end]
        return out


class ChunkedStore:
    """A hypertable: one chunk per hour; chunks older than `compress_after` hours are compressed."""

    def __init__(self, compress_after: int = 2) -> None:
        self.chunks: dict[int, Chunk] = {}
        self.compress_after = compress_after
        self.stats = {"chunks_scanned": 0, "chunks_excluded": 0, "rows_read": 0, "bytes_read": 0}
        self.changed: set[int] = set()           # chunks with rows not yet in the rollup

    def insert(self, row: tuple) -> None:
        start = row[0] - row[0] % CHUNK_SECONDS
        chunk = self.chunks.get(start)
        if chunk is None:
            chunk = self.chunks[start] = Chunk(start)
        if chunk.compressed:
            raise ValueError("late row for a compressed chunk (a real engine decompresses or buffers it)")
        chunk.rows.append(row)
        chunk.ts.append(row[0])
        self.changed.add(start)

    def compress_policy(self, now: int) -> int:
        done = 0
        for start, chunk in self.chunks.items():
            if not chunk.compressed and chunk.end <= now - (self.compress_after - 1) * CHUNK_SECONDS:
                chunk.compress()
                done += 1
        return done

    def size_bytes(self) -> int:
        return sum(c.size_bytes() for c in self.chunks.values())

    def range(self, start: int, end: int, device: str | None = None) -> list[tuple]:
        out = []
        for chunk_start in sorted(self.chunks):
            chunk = self.chunks[chunk_start]
            if chunk.end <= start or chunk.start >= end:
                self.stats["chunks_excluded"] += 1
                continue
            self.stats["chunks_scanned"] += 1
            out += chunk.scan(start, end, device, self.stats)
        return sorted(out)

    def drop_chunks(self, older_than: int) -> int:
        doomed = [s for s, c in self.chunks.items() if c.end <= older_than]
        for s in doomed:
            del self.chunks[s]
        return len(doomed)


# ===================================================================== aggregates
def time_bucket(rows, width_s: int) -> dict:
    """{(bucket_start, device): (avg, min, max, count)} like TimescaleDB's time_bucket()."""
    acc = defaultdict(lambda: [0.0, float("inf"), float("-inf"), 0])
    for ts, device, value in rows:
        a = acc[(ts - ts % width_s, device)]
        a[0] += value
        a[1], a[2], a[3] = min(a[1], value), max(a[2], value), a[3] + 1
    return {k: (round(s / n, 3), lo, hi, n) for k, (s, lo, hi, n) in acc.items()}


class ContinuousAggregate:
    """Hourly per-device rollup, refreshed incrementally from the chunks that changed."""

    def __init__(self, store: ChunkedStore) -> None:
        self.store, self.rollup, self.watermark, self.refreshed_chunks = store, {}, 0, 0

    def refresh(self, up_to: int) -> int:
        """Materialize changed chunks that end before `up_to`; return how many were processed."""
        todo = sorted(s for s in self.store.changed if s + CHUNK_SECONDS <= up_to)
        for start in todo:
            rows = self.store.range(start, start + CHUNK_SECONDS)
            self.rollup.update(time_bucket(rows, CHUNK_SECONDS))
            self.store.changed.discard(start)
        self.watermark = max([self.watermark] + [s + CHUNK_SECONDS for s in todo])
        self.refreshed_chunks += len(todo)
        return len(todo)

    def query(self, device: str, start: int, end: int, real_time: bool = True) -> list[tuple]:
        """Hourly averages: materialized buckets below the watermark, raw rows above it."""
        out = [(b, v[0]) for (b, d), v in self.rollup.items() if d == device and start <= b < min(end, self.watermark)]
        if real_time and end > self.watermark:
            raw = self.store.range(max(start, self.watermark), end, device)
            out += [(b, v[0]) for (b, d), v in time_bucket(raw, CHUNK_SECONDS).items()]
        return sorted(out)


# ===================================================================== demo
def load(rows) -> tuple[RowTable, ChunkedStore]:
    table, store = RowTable(), ChunkedStore()
    for r in rows:
        table.insert(r)
        store.insert(r)
    store.compress_policy(now=rows[-1][0] + 1)
    return table, store


def demo() -> None:
    rows = generate()
    table, store = load(rows)
    now = rows[-1][0] + 1
    raw_csv = "\n".join(f"{t},{d},{v}" for t, d, v in rows).encode()
    print(f"== {len(rows):,} readings: 40 devices, every 10 s, for 24 hours")
    print(f"  row table + B-tree on ts : {table.size_bytes() / 1e6:7.2f} MB")
    print(f"  CSV text                 : {len(raw_csv) / 1e6:7.2f} MB")
    print(f"  CSV + zlib level 6       : {len(zlib.compress(raw_csv, 6)) / 1e6:7.2f} MB")
    closed = [c for c in store.chunks.values() if c.compressed]
    open_ = [c for c in store.chunks.values() if not c.compressed]
    closed_bytes = sum(c.size_bytes() for c in closed)
    closed_rows_bytes = sum(14_400 * row_bytes(rows[0]) + 20 * 14_400 for _ in closed)
    print(f"  hypertable               : {store.size_bytes() / 1e6:7.2f} MB in total")
    print(f"    {str(len(closed)) + ' compressed chunks':<21}: {closed_bytes / 1e6:7.2f} MB"
          f"  ({closed_rows_bytes / closed_bytes:.0f}x smaller than the same rows uncompressed)")
    print(f"    {str(len(open_)) + ' open chunks':<21}: {sum(c.size_bytes() for c in open_) / 1e6:7.2f} MB (still rows)")
    seg = next(iter(store.chunks[0].segments.values()))
    print(f"  one device-hour segment: 360 timestamps in {len(seg[0])} bytes, 360 values in {len(seg[1])} bytes")

    print("\n== Queries: rows and bytes read (hypertable: chunks scanned / excluded)")
    queries = [
        ("last 15 minutes, all devices", now - 900, now, None),
        ("one device, whole day", 0, now, "dev-007"),
        ("all devices, hours 3-5", 3 * 3600, 6 * 3600, None),
    ]
    for label, start, end, device in queries:
        table.rows_read = table.bytes_read = 0
        store.stats.update(chunks_scanned=0, chunks_excluded=0, rows_read=0, bytes_read=0)
        a, b = table.range(start, end, device), store.range(start, end, device)
        assert sorted(a) == b, label
        s = store.stats
        print(f"  {label:<30} row table {table.rows_read:>8,} rows {table.bytes_read / 1e6:6.2f} MB"
              f"   hypertable {s['rows_read']:>7,} rows {s['bytes_read'] / 1e6:6.2f} MB"
              f"  ({s['chunks_scanned']} / {s['chunks_excluded']})")

    print("\n== Continuous aggregate (hourly averages per device)")
    cagg = ContinuousAggregate(store)
    print(f"  first refresh materializes {cagg.refresh(up_to=now - 3600)} chunks; "
          f"a second refresh {cagg.refresh(up_to=now - 3600)} (nothing changed)")
    hourly = cagg.query("dev-007", 0, now)
    print(f"  dev-007: {len(hourly)} hourly buckets; the last one comes from raw rows: {hourly[-1]}")
    direct = time_bucket(table.range(0, now, "dev-007"), CHUNK_SECONDS)
    assert [v for _, v in hourly] == [direct[k][0] for k in sorted(direct)]
    print("  identical to aggregating the raw rows directly: True")

    print("\n== Retention: keep the last 6 hours")
    cutoff = now - 6 * 3600
    table.rows_read = 0
    deleted = table.delete_before(cutoff)
    print(f"  row table : DELETE visited and marked dead {deleted:,} rows (VACUUM must reclaim them)")
    print(f"  hypertable: drop_chunks removed {store.drop_chunks(cutoff)} chunk files, no row touched")


if __name__ == "__main__":
    demo()
