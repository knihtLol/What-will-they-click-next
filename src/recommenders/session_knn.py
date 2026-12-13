"""Session-kNN based on overlap with training prefixes and next-item votes."""
from collections import Counter
from collections.abc import Sequence
from .base import Recommender


class SessionKNN(Recommender):
    def __init__(self, max_neighbors: int = 100, top_k: int = 10):
        super().__init__(top_k)
        self.max_neighbors = max_neighbors

    def fit(self, sessions: dict[str, list[int]]) -> "SessionKNN":
        self.examples: list[tuple[set[int], int]] = []
        self.popularity = Counter()
        for sequence in sessions.values():
            self.popularity.update(sequence)
            for index in range(1, len(sequence)):
                self.examples.append((set(sequence[:index]), sequence[index]))
        return self

    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]:
        limit = self.top_k if k is None else k
        query = set(session)
        if not query:
            return [item for item, _ in self.popularity.most_common(limit)]
        scored = []
        for prefix, target in self.examples:
            intersection = len(query & prefix)
            if intersection:
                similarity = intersection / ((len(query) * len(prefix)) ** 0.5)
                scored.append((similarity, target))
        scored.sort(reverse=True)
        votes: Counter[int] = Counter()
        for similarity, target in scored[: self.max_neighbors]:
            votes[target] += similarity
        seen = set(session)
        results = [item for item, _ in votes.most_common() if item not in seen]
        results.extend(item for item, _ in self.popularity.most_common() if item not in seen and item not in votes)
        return results[:limit]
