"""Estimate retained example-index memory from the old and compact designs."""
from __future__ import annotations
import argparse
from array import array
import json
import struct
import sys
from pathlib import Path


def estimate(example_count: int) -> dict:
    if example_count < 0:
        raise ValueError("example_count must be non-negative")
    pointer_bytes = struct.calcsize("P")
    outer_list_header = sys.getsizeof([])
    tuple_bytes = sys.getsizeof((None, None))
    one_item_prefix_list_bytes = sys.getsizeof([None])
    old_lower_bound = (outer_list_header + example_count * pointer_bytes +
                       example_count * (tuple_bytes + one_item_prefix_list_bytes))
    uint_bytes = array("I").itemsize
    locator_payload = 2 * example_count * uint_bytes
    shuffle_payload = example_count * uint_bytes
    sequence_refs_upper = outer_list_header + example_count * pointer_bytes
    compact = (locator_payload + shuffle_payload + sequence_refs_upper +
               3 * sys.getsizeof(array("I")))
    return {
        "example_count": example_count,
        "runtime": f"CPython {sys.version.split()[0]}",
        "estimate_only": True,
        "old_structure_lower_bound_bytes": old_lower_bound,
        "old_structure_lower_bound_mib": old_lower_bound / (1024 ** 2),
        "old_bytes_per_example_lower_bound": pointer_bytes + tuple_bytes + one_item_prefix_list_bytes,
        "compact_locator_payload_bytes": locator_payload,
        "compact_shuffle_payload_bytes": shuffle_payload,
        "compact_sequence_reference_bytes_ideal": sequence_refs_upper,
        "compact_index_storage_estimate_bytes": compact,
        "compact_index_storage_estimate_mib": compact / (1024 ** 2),
        "estimated_reduction_percent": (100 * (1 - compact / old_lower_bound)) if old_lower_bound else 0,
        "excluded": ["longer prefix contents", "source sessions", "active mini-batch", "model/optimizer tensors",
                     "Python allocator overhead", "full process peak RSS"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=907_943)
    parser.add_argument("--output", type=Path, default=Path("results/tables/training_memory_estimate.json"))
    args = parser.parse_args()
    result = estimate(args.examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
