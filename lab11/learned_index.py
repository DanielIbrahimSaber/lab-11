"""Learned indexes versus a B+tree on a sorted array of keys.

An index on a sorted array maps a key to its position. A B+tree does that with a tree of
separator keys. A *learned index* (Kraska et al., SIGMOD 2018) treats the same job as fitting
the cumulative distribution of the keys: predict the position with a model, then correct the
prediction with a short search in [prediction - error, prediction + error].

* SingleLinear: one straight line for all keys. Tiny, but its error is huge unless the keys are
  uniform.
* RMI: a two-stage recursive model index; a root model picks one of many leaf models.
* PGM: an error-bounded piecewise linear index (Ferragina and Vinciguerra, VLDB 2020). A greedy
  "shrinking cone" pass cuts the keys into segments so that every prediction is within `eps`.

All four structures are built over the same keys, and every lookup counts its comparisons
(the work, and roughly the cache misses, of a lookup). Sizes count only the index, not the
sorted data array that every structure shares.

    python labs/lab11/learned_index.py
"""

from __future__ import annotations

import bisect
import math
import random


def bounded_search(keys: list[int], key: int, lo: int, hi: int, counter: list[int]) -> int | None:
    """Binary search in keys[lo:hi], counting comparisons. Returns the position or None."""
    lo, hi = max(0, lo), min(len(keys), hi)
    while lo < hi:
        mid = (lo + hi) // 2
        counter[0] += 1
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    counter[0] += 1
    return lo if lo < len(keys) and keys[lo] == key else None


# ===================================================================== B+tree
class BPlusTree:
    """A bulk-loaded B+tree whose leaves are pages of the sorted array (`fanout` keys each)."""

    def __init__(self, keys: list[int], fanout: int = 64) -> None:
        self.keys, self.fanout = keys, fanout
        # level 0 holds the first key of every leaf page; each higher level indexes the one below
        level = keys[::fanout]
        self.levels = [level]
        while len(level) > fanout:
            level = level[::fanout]
            self.levels.append(level)
        self.levels.reverse()          # root first

    def lookup(self, key: int, counter: list[int]) -> int | None:
        node = 0                        # index of the node at the current level
        for level in self.levels:
            lo, hi = node * self.fanout, min(len(level), (node + 1) * self.fanout)
            child = lo
            while lo < hi:              # last separator <= key inside this node
                mid = (lo + hi) // 2
                counter[0] += 1
                if level[mid] <= key:
                    child, lo = mid, mid + 1
                else:
                    hi = mid
            node = child
        start = node * self.fanout
        return bounded_search(self.keys, key, start, start + self.fanout, counter)

    def size_bytes(self) -> int:
        return sum(len(level) for level in self.levels) * 16    # key + child pointer

    def height(self) -> int:
        return len(self.levels) + 1


# ===================================================================== models
def fit_line(xs: list[int], ys: list[int]) -> tuple[float, float]:
    """Least-squares slope and intercept."""
    n = len(xs)
    if n == 1:
        return 0.0, float(ys[0])
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    return slope, my - slope * mx


class SingleLinear:
    def __init__(self, keys: list[int]) -> None:
        self.keys = keys
        self.slope, self.intercept = fit_line(keys, list(range(len(keys))))
        self.err = max((abs(self._predict(k) - i) for i, k in enumerate(keys)), default=0)

    def _predict(self, key: int) -> int:
        return round(self.slope * key + self.intercept)

    def lookup(self, key: int, counter: list[int]) -> int | None:
        p = self._predict(key)
        return bounded_search(self.keys, key, p - self.err, p + self.err + 1, counter)

    def size_bytes(self) -> int:
        return 3 * 8


class RMI:
    """Two stages: a root line chooses one of `leaves` lines; each leaf stores its own error."""

    def __init__(self, keys: list[int], leaves: int = 1_000) -> None:
        self.keys, self.n_leaves = keys, leaves
        n = len(keys)
        self.root = fit_line(keys, [i * leaves / n for i in range(n)])
        groups: list[list[int]] = [[] for _ in range(leaves)]
        for i, k in enumerate(keys):
            groups[self._route(k)].append(i)
        self.models = []
        for positions in groups:
            if not positions:
                self.models.append((0.0, 0.0, 0, 0, 0))
                continue
            xs = [keys[i] for i in positions]
            slope, intercept = fit_line(xs, positions)
            err = max(abs(round(slope * x + intercept) - i) for x, i in zip(xs, positions))
            self.models.append((slope, intercept, err, positions[0], positions[-1]))

    def _route(self, key: int) -> int:
        slope, intercept = self.root
        return min(self.n_leaves - 1, max(0, int(slope * key + intercept)))

    def lookup(self, key: int, counter: list[int]) -> int | None:
        slope, intercept, err, first, last = self.models[self._route(key)]
        p = round(slope * key + intercept)
        return bounded_search(self.keys, key, max(first, p - err), min(last, p + err) + 1, counter)

    def max_error(self) -> int:
        return max(m[2] for m in self.models)

    def size_bytes(self) -> int:
        return 2 * 8 + len(self.models) * (3 * 8 + 2 * 4)


class PGMIndex:
    """Error-bounded piecewise linear index built with the shrinking-cone algorithm.

    A segment starts at key k0 (position p0). Each following key (k, p) must be predicted within
    eps, so the slope is restricted to [(p - eps - p0) / (k - k0), (p + eps - p0) / (k - k0)].
    The allowed range ("cone") shrinks with every key; when it becomes empty, a new segment starts.
    """

    def __init__(self, keys: list[int], eps: int = 32) -> None:
        self.keys, self.eps = keys, eps
        self.starts: list[int] = []        # first key of each segment
        self.segments: list[tuple[int, int, float]] = []   # (first key, first position, slope)
        i, n = 0, len(keys)
        while i < n:
            k0, p0 = keys[i], i
            lo_slope, hi_slope = 0.0, math.inf
            j = i + 1
            while j < n:
                dx = keys[j] - k0
                new_lo = max(lo_slope, (j - eps - p0) / dx)
                new_hi = min(hi_slope, (j + eps - p0) / dx)
                if new_lo > new_hi:
                    break
                lo_slope, hi_slope = new_lo, new_hi
                j += 1
            slope = 0.0 if j == i + 1 else (lo_slope + hi_slope) / 2
            self.starts.append(k0)
            self.segments.append((k0, p0, slope))
            i = j

    def lookup(self, key: int, counter: list[int]) -> int | None:
        # find the segment: binary search over the segment start keys (a real PGM recurses)
        s = bounded_search_floor(self.starts, key, counter)
        if s < 0:
            return None
        k0, p0, slope = self.segments[s]
        p = p0 + round(slope * (key - k0))
        return bounded_search(self.keys, key, p - self.eps, p + self.eps + 1, counter)

    def size_bytes(self) -> int:
        return len(self.segments) * (8 + 8 + 8)


def bounded_search_floor(starts: list[int], key: int, counter: list[int]) -> int:
    """Index of the last start <= key (-1 if none), counting comparisons."""
    lo, hi = 0, len(starts)
    while lo < hi:
        mid = (lo + hi) // 2
        counter[0] += 1
        if starts[mid] <= key:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


# ===================================================================== data sets
def make_keys(kind: str, n: int = 200_000, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    if kind == "uniform":
        raw = (rng.randrange(10**12) for _ in range(n))
    elif kind == "lognormal":                       # skewed: many small keys, a long tail
        raw = (int(rng.lognormvariate(0, 2) * 10**9) for _ in range(n))
    elif kind == "clustered":                       # timestamps from bursts of activity
        centers = [rng.randrange(10**12) for _ in range(50)]
        raw = (int(rng.gauss(rng.choice(centers), 10**8)) for _ in range(n))
    elif kind == "sequential":                      # auto-increment ids with a few deletions
        raw = (i for i in range(int(n * 1.05)) if rng.random() > 0.05)
    else:
        raise ValueError(kind)
    return sorted(set(raw))


def evaluate(index, keys: list[int], probes: int = 5_000, seed: int = 1) -> dict:
    rng = random.Random(seed)
    sample = [keys[rng.randrange(len(keys))] for _ in range(probes)]
    counter = [0]
    for k in sample:
        assert index.lookup(k, counter) == bisect.bisect_left(keys, k)
    present = set(keys)
    for k in sample[:500]:                          # absent keys must come back as None
        if k + 1 not in present:
            assert index.lookup(k + 1, [0]) is None
    return {"comparisons": counter[0] / probes, "size": index.size_bytes()}


def demo() -> None:
    print("== 200,000 keys per data set; average comparisons per lookup, and index size")
    print(f"  {'data set':<11}{'B+tree':>16}{'single line':>22}{'RMI 1,000':>22}{'PGM eps=32':>22}")
    for kind in ("sequential", "uniform", "lognormal", "clustered"):
        keys = make_keys(kind)
        built = [BPlusTree(keys), SingleLinear(keys), RMI(keys), PGMIndex(keys, eps=32)]
        cells = []
        for index in built:
            r = evaluate(index, keys)
            cells.append(f"{r['comparisons']:5.1f} / {r['size'] / 1024:7.1f} KB")
        print(f"  {kind:<11}" + "".join(c.rjust(22 if i else 16) for i, c in enumerate(cells)))
        print(f"  {'':<11}{'height ' + str(built[0].height()):>16}{'max err ' + format(built[1].err, ','):>22}"
              f"{'max err ' + format(built[2].max_error(), ','):>22}{str(len(built[3].segments)) + ' segments':>22}")

    print("\n== PGM: the error bound trades index size for search work (lognormal keys)")
    keys = make_keys("lognormal")
    for eps in (4, 16, 64, 256):
        pgm = PGMIndex(keys, eps)
        r = evaluate(pgm, keys)
        print(f"  eps={eps:<4} {len(pgm.segments):>6,} segments  {r['size'] / 1024:7.1f} KB"
              f"  {r['comparisons']:5.1f} comparisons")

    print("\n== Inserts break the model: positions shift, predictions drift")
    keys = make_keys("uniform", 100_000)
    pgm = PGMIndex(keys, eps=32)
    rng = random.Random(3)
    new = sorted(rng.randrange(10**12) for _ in range(5_000))
    merged = sorted(set(keys) | set(new))
    worst = 0
    for i in range(0, len(merged), 97):
        k = merged[i]
        s = bisect.bisect_right(pgm.starts, k) - 1
        k0, p0, slope = pgm.segments[max(s, 0)]
        worst = max(worst, abs(p0 + round(slope * (k - k0)) - i))
    print(f"  after 5,000 inserts (5%), the old model is off by up to {worst:,} positions (bound was 32)")
    print("  fixes: a sorted insert buffer that is searched first and merged by retraining (the")
    print("  home practice builds this), or gaps left in the array so most inserts shift nothing (ALEX).")


if __name__ == "__main__":
    demo()
