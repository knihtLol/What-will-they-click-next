"""Scoring components are checked independently of the recommenders."""
import unittest

from src.utils.config import build_scorer


class ScoringTests(unittest.TestCase):
    def config(self, kind):
        return {"scoring": {"type": kind, "params": {}}, "seed": 7}

    def test_brute_force_exact_topk(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        scorer = build_scorer(self.config("brute_force"))
        ids, scores = scorer.fit(np.array([[1., 0.], [0., 1.], [0.8, 0.8]], dtype="float32")) \
            .search(np.array([[1., 0.]], dtype="float32"), 2)
        self.assertEqual(ids.tolist(), [[0, 2]])
        self.assertEqual(scores.shape, (1, 2))

    def test_full_softmax_topk(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        scorer = build_scorer(self.config("full_softmax"))
        ids, probabilities = scorer.search(torch.tensor([[1., 3., 2.]]), 2)
        self.assertEqual(ids.tolist(), [[1, 2]])
        self.assertTrue(bool((probabilities[0, 0] > probabilities[0, 1]).item()))

    def test_hnsw_recall_on_small_catalog(self):
        try:
            import numpy as np
            import hnswlib  # noqa: F401
        except ImportError:
            self.skipTest("NumPy and hnswlib are not installed")
        exact = build_scorer(self.config("brute_force"))
        approximate = build_scorer(self.config("hnsw"))
        vectors = np.array([[1., 0.], [0., 1.], [0.8, 0.8], [-1., 0.]], dtype="float32")
        queries = np.array([[1., 0.], [0., 1.]], dtype="float32")
        exact_ids, _ = exact.fit(vectors).search(queries, 2)
        approximate_ids, _ = approximate.fit(vectors).search(queries, 2)
        recalls = [len(set(a) & set(b)) / 2 for a, b in zip(exact_ids, approximate_ids)]
        self.assertEqual(recalls, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
