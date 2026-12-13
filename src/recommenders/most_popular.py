"""Popularity ranked from training interactions only."""
from collections import Counter
from collections.abc import Sequence
from .base import Recommender


class MostPopular(Recommender):
    def fit(self, sessions: dict[str, list[int]]) -> "MostPopular":
        counts = Counter(item for sequence in sessions.values() for item in sequence)
        self.ranked_items = [item for item, _ in counts.most_common()]
        return self

    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]:
        limit = self.top_k if k is None else k
        seen = set(session)
        result = [item for item in self.ranked_items if item not in seen][:limit]
        return result
