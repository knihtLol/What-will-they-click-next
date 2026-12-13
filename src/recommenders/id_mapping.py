"""Adapt dense-index models to external item IDs at the pipeline boundary."""
from __future__ import annotations
from collections.abc import Sequence
from .base import Recommender, apply_session_input
from src.utils.item_ids import ItemIdEncoder


class ItemIdMappedRecommender(Recommender):
    """Encode IDs during fit and always decode recommendation results."""

    def __init__(self, inner: Recommender):
        super().__init__(inner.top_k)
        self.inner = inner

    @property
    def kind(self):
        return getattr(self.inner, "kind", None)

    @property
    def model(self):
        return getattr(self.inner, "model", None)

    @property
    def num_items(self):
        return getattr(self.inner, "num_items", len(getattr(self, "encoder", {}).index_to_item)
                       if hasattr(self, "encoder") else 0)

    def fit(self, sessions: dict[str, list[int]], **kwargs):
        self.session_input = kwargs.get("session_input", "whole_session")
        self.encoder = ItemIdEncoder().fit(item for sequence in sessions.values() for item in sequence)
        dense = {sid: self.encoder.encode_sequence(sequence) for sid, sequence in sessions.items()}
        if self.kind is None:
            self.inner.fit(dense)
        else:
            self.inner.fit(dense, **kwargs)
        return self

    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]:
        if not hasattr(self, "encoder"):
            raise RuntimeError("Call fit before predict")
        inputs = apply_session_input(session, self.session_input)
        encoded = [self.encoder.item_to_index[item] for item in inputs if item in self.encoder.item_to_index]
        seen = set(session)
        available_seen = sum(item in self.encoder.item_to_index for item in seen)
        requested = self.top_k if k is None else k
        predictions = self.inner.recommend(encoded, min(len(self.encoder.index_to_item), requested + available_seen))
        decoded = self.encoder.decode_sequence(predictions)
        return [item for item in decoded if item not in seen][:requested]
