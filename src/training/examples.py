"""Compact, deterministic index over next-item training examples.

Only sequence references and two uint32 position arrays are retained. Prefix
lists are materialized on demand by ``get`` for the current mini-batch.
"""
from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
import random

class TrainingExampleIndex:
    """Index every (prefix, next item) pair without retaining copied prefixes."""

    def __init__(self, sessions: Mapping[str, Sequence[int]]):
        self.sequences: list[Sequence[int]] = []
        self.sequence_indices = array("I")
        self.prefix_lengths = array("I")
        max_index = (1 << (8 * self.sequence_indices.itemsize)) - 1
        for sequence in sessions.values():
            if len(sequence) < 2:
                continue
            sequence_index = len(self.sequences)
            if sequence_index > max_index or len(sequence) - 1 > max_index:
                raise OverflowError("Sequence/example index exceeds compact uint32 storage")
            self.sequences.append(sequence)
            for prefix_length in range(1, len(sequence)):
                self.sequence_indices.append(sequence_index)
                self.prefix_lengths.append(prefix_length)

    def __len__(self) -> int:
        return len(self.prefix_lengths)

    @property
    def index_bytes(self) -> int:
        """Bytes used by the two compact per-example locator arrays."""
        return self.sequence_indices.buffer_info()[1] * self.sequence_indices.itemsize + \
            self.prefix_lengths.buffer_info()[1] * self.prefix_lengths.itemsize

    def shuffled_order(self, seed: int, epoch: int) -> array:
        """Return a deterministic compact permutation for one epoch."""
        order = array("I", range(len(self)))
        random.Random(seed + epoch).shuffle(order)
        return order

    def get(self, example_index: int, session_input: str, max_sequence_length: int):
        """Materialize one bounded prefix and its target (for the active batch)."""
        if max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive")
        sequence_index = self.sequence_indices[example_index]
        prefix_length = self.prefix_lengths[example_index]
        sequence = self.sequences[sequence_index]
        if session_input == "last_item":
            start = prefix_length - 1
        elif session_input == "last_5":
            start = max(0, prefix_length - min(5, max_sequence_length))
        elif session_input == "whole_session":
            start = max(0, prefix_length - max_sequence_length)
        else:
            raise ValueError(f"Unknown session input strategy: {session_input}")
        # Slice only the retained suffix; do not first allocate the entire
        # historical prefix for long sessions.
        prefix = list(sequence[start:prefix_length])
        return prefix, int(sequence[prefix_length])
