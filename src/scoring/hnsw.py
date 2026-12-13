"""HNSW approximate inner-product retrieval backed by optional hnswlib."""
import numpy as np
from .base import ItemScorer


class HNSWScorer(ItemScorer):
    def __init__(self, m: int = 16, ef_construction: int = 200, ef_search: int = 100, seed: int = 42):
        self.parameters = (m, ef_construction, ef_search, seed)

    def fit(self, item_vectors):
        try:
            import hnswlib
        except ImportError as exc:
            raise RuntimeError("HNSW requires hnswlib; install requirements.txt") from exc
        vectors = np.asarray(item_vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("item_vectors must be a 2D matrix")
        m, ef_construction, ef_search, seed = self.parameters
        self.index = hnswlib.Index(space="ip", dim=vectors.shape[1])
        self.index.init_index(max_elements=len(vectors), ef_construction=ef_construction, M=m, random_seed=seed)
        self.index.add_items(vectors, np.arange(len(vectors)))
        self.index.set_ef(max(ef_search, 10))
        self.count = len(vectors)
        return self

    def search(self, query_vectors, k: int):
        if k < 1:
            raise ValueError("k must be positive")
        labels, distances = self.index.knn_query(np.asarray(query_vectors, dtype=np.float32), k=min(k, self.count))
        return labels, 1.0 - distances
