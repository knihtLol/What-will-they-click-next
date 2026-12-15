"""Stream-validate RetailRocket-shaped events.csv and write basic source statistics."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def validate_events(path: str | Path) -> dict:
    path = Path(path)
    event_counts = Counter()
    visitors, items = set(), set()
    invalid = 0
    minimum_timestamp = maximum_timestamp = None
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp", "visitorid", "event", "itemid"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"events.csv must include {sorted(required)}")
        row_count = 0
        for row in reader:
            row_count += 1
            event_counts[row.get("event") or "<missing>"] += 1
            try:
                timestamp, item_id = int(row["timestamp"]), int(row["itemid"])
                visitor_id = str(row["visitorid"])
                if timestamp < 0 or item_id < 0 or not visitor_id:
                    raise ValueError
            except (TypeError, ValueError):
                invalid += 1
                continue
            visitors.add(visitor_id)
            items.add(item_id)
            minimum_timestamp = timestamp if minimum_timestamp is None else min(minimum_timestamp, timestamp)
            maximum_timestamp = timestamp if maximum_timestamp is None else max(maximum_timestamp, timestamp)
    return {
        "dataset": "retailrocket_events_schema",
        "input_path": str(path),
        "input_bytes": path.stat().st_size,
        "interaction_semantics": "raw RetailRocket event types; only view is treated as click downstream",
        "row_count": row_count,
        "event_type_counts": dict(sorted(event_counts.items())),
        "unique_visitor_count_valid_rows": len(visitors),
        "unique_item_count_valid_rows": len(items),
        "invalid_id_or_timestamp_rows": invalid,
        "timestamp_min_ms": minimum_timestamp,
        "timestamp_max_ms": maximum_timestamp,
        "exact_duplicate_check": "not performed by this streaming preflight; preparation drops exact duplicate view events",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/events.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/tables/retailrocket_raw_validation.json"))
    args = parser.parse_args()
    result = validate_events(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
