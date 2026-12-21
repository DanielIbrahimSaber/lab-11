"""A recommendation system prototype: item-to-item collaborative filtering, evaluated and cached.

"Customers who bought this also bought..." is item-to-item collaborative filtering:

1. Two items are similar when the same users interact with both. With implicit feedback
   (views, purchases) the similarity is the cosine of their user sets:
       sim(i, j) = |users(i) & users(j)| / sqrt(|users(i)| * |users(j)|)
2. A user's score for an unseen item j is the sum of sim(i, j) over the items i they already have.
3. Keep only the top-k neighbours per item (the model), so scoring is cheap.

The offline evaluation hides each user's most recent interactions and checks whether they appear
in the top 10: precision@10, recall@10, hit rate, and catalogue coverage, compared with a
popularity baseline. The online part serves recommendations through the multi-tier cache of
`caching.py`: per-user lists in Redis with a TTL, invalidated when the user interacts again.

    python labs/lab11/recommender.py
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from caching import Clock, MiniRedis

GENRES = ["laptops", "phones", "audio", "gaming", "kitchen", "books"]


def generate(users: int = 800, items_per_genre: int = 50, seed: int = 21) -> tuple[list[tuple], dict]:
    """(user, item, timestamp) interactions. Each user mostly stays in one or two genres, and
    popular items within a genre are chosen more often (Zipf-like)."""
    rng = random.Random(seed)
    catalogue = {f"{g}-{i:02d}": g for g in GENRES for i in range(items_per_genre)}
    by_genre = defaultdict(list)
    for item, genre in catalogue.items():
        by_genre[genre].append(item)
    weights = [1 / (r + 1) ** 0.8 for r in range(items_per_genre)]
    events, t = [], 0
    for u in range(users):
        liked = rng.sample(GENRES, rng.choice((1, 2)))
        seen = set()
        for _ in range(rng.randint(8, 30)):
            genre = rng.choice(liked) if rng.random() < 0.85 else rng.choice(GENRES)
            item = rng.choices(by_genre[genre], weights)[0]
            if item not in seen:
                seen.add(item)
                t += 1
                events.append((f"u{u:03d}", item, t))
    return events, catalogue


def split_last(events: list[tuple], holdout: float = 0.2) -> tuple[list[tuple], dict[str, set]]:
    """Hide each user's most recent 20% of interactions (at least one)."""
    per_user = defaultdict(list)
    for e in events:
        per_user[e[0]].append(e)
    train, test = [], {}
    for user, evs in per_user.items():
        evs.sort(key=lambda e: e[2])
        cut = len(evs) - max(1, round(len(evs) * holdout))
        train += evs[:cut]
        test[user] = {e[1] for e in evs[cut:]}
    return train, test


class ItemKNN:
    def __init__(self, events: list[tuple], k: int = 30) -> None:
        self.user_items: dict[str, set] = defaultdict(set)
        item_users: dict[str, set] = defaultdict(set)
        for user, item, _ in events:
            self.user_items[user].add(item)
            item_users[item].add(user)
        co = defaultdict(Counter)                    # co-occurrence counts, one pass per user
        for items in self.user_items.values():
            for i in items:
                for j in items:
                    if i != j:
                        co[i][j] += 1
        self.neighbours: dict[str, list[tuple[str, float]]] = {}
        for i, counts in co.items():
            sims = [(j, c / math.sqrt(len(item_users[i]) * len(item_users[j]))) for j, c in counts.items()]
            sims.sort(key=lambda p: (-p[1], p[0]))
            self.neighbours[i] = sims[:k]
        self.popular = [i for i, _ in Counter(item for _, item, _ in events).most_common()]
        self.scored = 0                              # how many times recommend() did real work

    def recommend(self, user: str, n: int = 10, history: set | None = None) -> list[str]:
        self.scored += 1
        have = history if history is not None else self.user_items.get(user, set())
        scores: dict[str, float] = defaultdict(float)
        for i in have:
            for j, s in self.neighbours.get(i, []):
                if j not in have:
                    scores[j] += s
        ranked = sorted(scores, key=lambda j: (-scores[j], j))[:n]
        for j in self.popular:                       # cold start / short lists: fill with popular
            if len(ranked) >= n:
                break
            if j not in have and j not in ranked:
                ranked.append(j)
        return ranked


class Popularity:
    def __init__(self, events: list[tuple]) -> None:
        self.user_items = defaultdict(set)
        for user, item, _ in events:
            self.user_items[user].add(item)
        self.popular = [i for i, _ in Counter(item for _, item, _ in events).most_common()]

    def recommend(self, user: str, n: int = 10) -> list[str]:
        have = self.user_items.get(user, set())
        return [i for i in self.popular if i not in have][:n]


def evaluate(model, test: dict[str, set], catalogue: dict, n: int = 10) -> dict:
    precision = recall = hits = 0.0
    shown = set()
    for user, relevant in test.items():
        recs = model.recommend(user, n)
        shown.update(recs)
        good = len(set(recs) & relevant)
        precision += good / n
        recall += good / len(relevant)
        hits += good > 0
    users = len(test)
    return {"precision": precision / users, "recall": recall / users, "hit_rate": hits / users,
            "coverage": len(shown) / len(catalogue)}


class RecommendationService:
    """Serves top-10 lists from Redis; computes on a miss; invalidates on a new interaction."""

    def __init__(self, model: ItemKNN, redis: MiniRedis, ttl_ms: float = 600_000) -> None:
        self.model, self.redis, self.ttl_ms = model, redis, ttl_ms

    def get(self, user: str) -> list[str]:
        key = f"recs:{user}"
        recs = self.redis.get(key)
        if recs is None:
            recs = self.model.recommend(user)
            self.redis.set(key, recs, px=self.ttl_ms)
        return recs

    def interact(self, user: str, item: str) -> None:
        self.model.user_items[user].add(item)
        self.redis.delete(f"recs:{user}")          # the cached list no longer fits the user


def demo() -> None:
    events, catalogue = generate()
    train, test = split_last(events)
    print(f"== {len(events):,} interactions, {len(test)} users, {len(catalogue)} items in {len(GENRES)} genres")
    print(f"  {'model':<22}{'precision@10':>14}{'recall@10':>11}{'hit rate':>10}{'coverage':>10}")
    knn = ItemKNN(train)
    for name, model in (("popularity", Popularity(train)), ("item-kNN (k=30)", knn),
                        ("item-kNN (k=5)", ItemKNN(train, k=5))):
        r = evaluate(model, test, catalogue)
        print(f"  {name:<22}{r['precision']:>14.3f}{r['recall']:>11.3f}{r['hit_rate']:>10.1%}{r['coverage']:>10.1%}")

    item = "audio-00"
    print(f"\n== Nearest neighbours of {item}: " +
          ", ".join(f"{j} ({s:.2f})" for j, s in knn.neighbours[item][:5]))
    print(f"  a new user who viewed only {item} gets: {knn.recommend('new-user', 5, history={item})}")

    print("\n== Serving through Redis: 5,000 requests from 800 users (Zipf over users)")
    from caching import ZipfSampler
    clock = Clock()
    redis = MiniRedis(clock)
    service = RecommendationService(knn, redis)
    users = sorted(test)
    sampler, rng = ZipfSampler(len(users), 0.8, 4), random.Random(4)
    knn.scored = 0
    for step in range(5_000):
        user = users[sampler.sample()]
        if step % 50 == 0:                        # now and then a user buys something
            service.interact(user, rng.choice(list(catalogue)))
        service.get(user)
        clock.advance(100)
    print(f"  model computations: {knn.scored:,} of 5,000 requests; Redis hit ratio {redis.hit_ratio():.1%}")
    before = service.get(users[0])
    service.interact(users[0], before[0])
    after = service.get(users[0])
    print(f"  {users[0]} buys {before[0]}: cached list invalidated, new list starts with {after[0]}"
          f" and no longer contains {before[0]}: {before[0] not in after}")


if __name__ == "__main__":
    demo()
