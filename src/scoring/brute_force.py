"""Exact batched inner-product retrieval using NumPy."""
import numpy as np
from .base import ItemScorer


class BruteForceScorer(ItemScorer):
    def fit(self, item_vectors):
        self.vectors = np.asarray(item_vectors, dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError("item_vectors must be a 2D matrix")
        return self

    def search(self, query_vectors, k: int):
        if k < 1:
            raise ValueError("k must be positive")
        queries = np.asarray(query_vectors, dtype=np.float32)
        scores = queries @ self.vectors.T
        k = min(k, self.vectors.shape[0])
        if k == 0:
            return np.empty((len(queries), 0), dtype=np.int64), np.empty((len(queries), 0), dtype=np.float32)
        candidates = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(scores, candidates, axis=1).argsort(axis=1)[:, ::-1]
        ranked_ids = np.take_along_axis(candidates, order, axis=1)
        ranked_scores = np.take_along_axis(np.take_along_axis(scores, candidates, axis=1), order, axis=1)
        return ranked_ids, ranked_scores
