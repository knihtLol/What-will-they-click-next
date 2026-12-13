"""Scoring strategy interface."""
from abc import ABC, abstractmethod


class ItemScorer(ABC):
    @abstractmethod
    def fit(self, item_vectors): ...

    @abstractmethod
    def search(self, query_vectors, k: int): ...
