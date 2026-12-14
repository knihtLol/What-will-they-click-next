"""Validation and normalized loading for the two supported datasets."""
from __future__ import annotations

import csv
import logging
from pathlib import Path

RETAIL_COLUMNS = {"timestamp": "timestamp", "visitorid": "visitor_id", "itemid": "item_id", "event": "event_type"}


def load_retailrocket(path: str | Path) -> list[dict[str, object]]:
    """Load RetailRocket events.csv and retain click events only."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = set(RETAIL_COLUMNS)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"RetailRocket file must include {sorted(required)}")
        result, seen = [], set()
        counts = {"rows": 0, "non_view": 0, "invalid": 0, "duplicates": 0}
        event_types: dict[str, int] = {}
        for row in reader:
            counts["rows"] += 1
            event_type = str(row.get("event") or "<missing>")
            event_types[event_type] = event_types.get(event_type, 0) + 1
            if row.get("event") != "view":
                counts["non_view"] += 1
                continue
            try:
                normalized = {new: row[old] for old, new in RETAIL_COLUMNS.items()}
                normalized["timestamp"] = int(normalized["timestamp"])
                normalized["visitor_id"] = str(normalized["visitor_id"])
                normalized["item_id"] = int(normalized["item_id"])
            except (ValueError, TypeError):
                counts["invalid"] += 1
                continue
            key = tuple(normalized[name] for name in ("timestamp", "visitor_id", "item_id", "event_type"))
            if normalized["item_id"] < 0 or normalized["timestamp"] < 0 or not normalized["visitor_id"]:
                counts["invalid"] += 1
                continue
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            result.append(normalized)
    logging.getLogger(__name__).info(
        "RetailRocket rows: %s; event types: %s; retained views: %s; unique visitors: %s; "
        "dropped non-view: %s; invalid views: %s; duplicate views: %s",
        counts["rows"], event_types, len(result), len({row["visitor_id"] for row in result}),
        counts["non_view"], counts["invalid"], counts["duplicates"],
    )
    return sorted(result, key=lambda row: int(row["timestamp"]))


def load_movielens_1m(path: str | Path) -> list[dict[str, object]]:
    """Load MovieLens 1M ratings.dat; explicit ratings remain labeled, not clicks."""
    rows = []
    seen = set()
    counts = {"rows": 0, "invalid": 0, "duplicates": 0}
    with Path(path).open(encoding="latin-1") as handle:
        for line in handle:
            counts["rows"] += 1
            try:
                user, item, rating, timestamp = line.strip().split("::")
                parsed_rating, parsed_time, parsed_item = float(rating), int(timestamp), int(item)
                if parsed_time < 0 or parsed_item <= 0 or parsed_rating not in {1., 2., 3., 4., 5.} or not user:
                    counts["invalid"] += 1
                    continue
                key = (user, parsed_item, parsed_rating, parsed_time)
                if key in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(key)
                rows.append({"visitor_id": user, "item_id": parsed_item, "rating": parsed_rating,
                             "timestamp": parsed_time, "event_type": "rating"})
            except (ValueError, TypeError):
                counts["invalid"] += 1
                continue
    logging.getLogger(__name__).info("MovieLens rows: %s; retained: %s; invalid: %s; duplicates: %s",
                                    counts["rows"], len(rows), counts["invalid"], counts["duplicates"])
    return sorted(rows, key=lambda row: (str(row["visitor_id"]), int(row["timestamp"])))
