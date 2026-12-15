"""Correctness and compactness tests for lazy neural prefix/target indexing."""
import unittest

from src.training.examples import TrainingExampleIndex


def old_reference(sessions, input_type, max_length):
    from src.recommenders.base import apply_session_input
    examples = []
    for sequence in sessions.values():
        for end in range(1, len(sequence)):
            prefix = apply_session_input(sequence[:end], input_type)
            examples.append((prefix[-max_length:], int(sequence[end])))
    return examples


class TrainingExampleIndexTests(unittest.TestCase):
    def test_matches_reference_generation_for_all_inputs_and_caps(self):
        sessions = {"a": [7, 9, 3, 4, 8, 12, 2], "empty": [], "one": [42], "b": [6, 5]}
        index = TrainingExampleIndex(sessions)
        for strategy in ("last_item", "last_5", "whole_session"):
            for max_length in (1, 3, 20):
                actual = [index.get(row, strategy, max_length) for row in range(len(index))]
                self.assertEqual(actual, old_reference(sessions, strategy, max_length))

    def test_seeded_order_is_reproducible_and_seed_sensitive(self):
        sessions = {f"s{sid}": list(range(12)) for sid in range(8)}
        index = TrainingExampleIndex(sessions)
        first = list(index.shuffled_order(42, 0))
        self.assertEqual(first, list(index.shuffled_order(42, 0)))
        self.assertNotEqual(first, list(index.shuffled_order(43, 0)))
        self.assertEqual(sorted(first), list(range(len(index))))

    def test_empty_and_single_item_sequences_make_no_examples(self):
        index = TrainingExampleIndex({"empty": [], "one": [5]})
        self.assertEqual(len(index), 0)
        self.assertEqual(index.sequences, [])

    def test_prefixes_are_not_retained_and_locator_storage_is_compact(self):
        sequence = list(range(101))
        index = TrainingExampleIndex({"long": sequence})
        self.assertIs(index.sequences[0], sequence)
        self.assertEqual(index.index_bytes, len(index) * 2 * index.sequence_indices.itemsize)
        self.assertFalse(hasattr(index, "examples"))

    def test_only_training_partition_can_supply_examples(self):
        from src.data.splitting import chronological_three_way_split
        rows = [{"session_id": "s", "item_id": i, "timestamp": i} for i in range(20)]
        train, validation, test = chronological_three_way_split(rows, .6, .2)
        index = TrainingExampleIndex(train)
        permitted = {i for sequence in train.values() for i in sequence}
        training_targets = [index.get(position, "whole_session", 512)[1]
                            for position in range(len(index))]
        self.assertTrue(set(training_targets).issubset(permitted))
        self.assertEqual(validation[0][2], 12)
        self.assertEqual(test[0][2], 16)


if __name__ == "__main__":
    unittest.main()
