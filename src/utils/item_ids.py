"""Stable dense encoding for external string or integer product IDs."""
from __future__ import annotations


class ItemIdEncoder:
    def fit(self, item_ids):
        self.item_to_index = {item: index for index, item in enumerate(sorted(set(item_ids), key=str))}
        self.index_to_item = list(self.item_to_index)
        return self

    def encode(self, item_id):
        return self.item_to_index[item_id]

    def decode(self, index):
        return self.index_to_item[index]

    def encode_sequence(self, item_ids):
        return [self.encode(item) for item in item_ids]

    def decode_sequence(self, indices):
        return [self.decode(index) for index in indices]
