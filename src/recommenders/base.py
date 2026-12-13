"""Shared recommender interface and input policy."""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Sequence


class Recommender(ABC):
    def __init__(self, top_k: int = 10):
        self.top_k = top_k

    @abstractmethod
    def fit(self, sessions: dict[str, list[int]]) -> "Recommender": ...

    @abstractmethod
    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]: ...

    def recommend(self, session: Sequence[int], k: int | None = None) -> list[int]:
        """Alias with a stable public name; implementations return item IDs only."""
        limit = self.top_k if k is None else k
        if limit < 1:
            raise ValueError("k must be positive")
        return self.predict(session, limit)


def apply_session_input(session: Sequence[int], strategy: str) -> list[int]:
    if strategy == "last_item":
        return list(session[-1:])
    if strategy == "last_5":
        return list(session[-5:])
    if strategy == "whole_session":
        return list(session)
    raise ValueError(f"Unknown session input strategy: {strategy}")
