"""Summarize prepared sequence JSONL or Spark JSON part files without changing data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import fmean, median


def read_records(path: Path):
    files = sorted(path.glob("part-*.json")) if path.is_dir() else [path]
    return [json.loads(line) for file in files for line in file.open(encoding="utf-8") if line.strip()]


def summarize(records):
    lengths = [len(row.get("items", [])) for row in records]
    unique_items = set()
    total_events = 0
    missing_timestamps = 0
    interactions = set()
    visitor_ids, user_ids = set(), set()
    timestamps = []
    for record in records:
        items = record.get("items", [])
        times = record.get("timestamps", [])
        total_events += len(items)
        missing_timestamps += max(0, len(items) - len(times))
        unique_items.update(items)
        if times:
            timestamps.extend(times)
        interactions.add("synthetic_click" if record.get("data_kind") == "synthetic"
                         else record.get("interaction_type", "click"))
        if record.get("visitor_id") is not None:
            visitor_ids.add(str(record["visitor_id"]))
        if record.get("user_id") is not None:
            user_ids.add(str(record["user_id"]))
    return {
        "dataset": records[0].get("dataset", "unspecified") if records else "empty",
        "data_provenance": records[0].get("data_kind", "unspecified") if records else "unknown",
        "interaction_types": sorted(interactions),
        "sequence_count": len(records),
        "unique_visitor_count": len(visitor_ids) if visitor_ids else None,
        "unique_user_count": len(user_ids) if user_ids else None,
        "interaction_count": total_events,
        "unique_item_count": len(unique_items),
        "sequence_length_mean": fmean(lengths) if lengths else 0,
        "sequence_length_median": median(lengths) if lengths else 0,
        "sequence_length_min": min(lengths, default=0),
        "sequence_length_max": max(lengths, default=0),
        "missing_timestamps": missing_timestamps,
        "timestamp_min": min(timestamps, default=None),
        "timestamp_max": max(timestamps, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/tables/dataset_statistics.json"))
    args = parser.parse_args()
    records = read_records(args.data)
    result = summarize(records)
    result["dataset"] = args.dataset
    result["data_provenance"] = "synthetic" if any(row.get("data_kind") == "synthetic" for row in records) else "local_dataset"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
