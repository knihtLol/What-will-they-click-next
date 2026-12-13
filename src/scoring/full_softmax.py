"""Exact full-catalog softmax probabilities for PyTorch model logits."""
from .base import ItemScorer


class FullSoftmaxScorer(ItemScorer):
    def fit(self, item_vectors=None):
        """No index is needed because every item's logits are supplied by the model."""
        return self

    def search(self, logits, k: int):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Full softmax scoring requires PyTorch") from exc
        if k < 1:
            raise ValueError("k must be positive")
        probabilities = torch.softmax(logits, dim=-1)
        values, indices = torch.topk(probabilities, k=min(k, probabilities.shape[-1]), dim=-1)
        return indices, values
