"""Session co-occurrence item-kNN with cosine-normalized item similarities."""
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import sqrt
from .base import Recommender


class ItemKNN(Recommender):
    def __init__(self, max_neighbors: int = 100, top_k: int = 10):
        super().__init__(top_k)
        self.max_neighbors = max_neighbors

    def fit(self, sessions: dict[str, list[int]]) -> "ItemKNN":
        co: dict[int, Counter[int]] = defaultdict(Counter)
        frequency: Counter[int] = Counter()
        for sequence in sessions.values():
            unique = set(sequence)
            frequency.update(unique)
            for source in unique:
                co[source].update(target for target in unique if target != source)
        self.neighbors = {}
        for source, counts in co.items():
            self.neighbors[source] = sorted(
                ((target, count / sqrt(frequency[source] * frequency[target])) for target, count in counts.items()),
                key=lambda pair: (-pair[1], pair[0]),
            )[: self.max_neighbors]
        self.popularity = [item for item, _ in Counter(i for s in sessions.values() for i in s).most_common()]
        return self

    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]:
        limit = self.top_k if k is None else k
        scores: Counter[int] = Counter()
        for recency, item in enumerate(reversed(session)):
            weight = 1.0 / (recency + 1)
            for neighbor, similarity in self.neighbors.get(item, ()):
                scores[neighbor] += similarity * weight
        seen = set(session)
        ranked = [item for item, _ in scores.most_common() if item not in seen]
        ranked.extend(item for item in self.popularity if item not in seen and item not in scores)
        return ranked[:limit]
