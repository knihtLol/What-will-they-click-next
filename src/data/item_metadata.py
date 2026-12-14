"""Validated RetailRocket category metadata loading helpers."""
from __future__ import annotations

import csv
from pathlib import Path


def load_retailrocket_categories(properties_paths, category_tree_path, *, cutoff_timestamp=None):
    """Return item -> root category from categoryid property records.

    When a time cutoff is supplied, only metadata observed at or before it is
    considered. For each item, the latest eligible category assignment wins.
    Items without a valid category are omitted rather than assigned a default.
    """
    assignments = {}
    for path in properties_paths:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"timestamp", "itemid", "property", "value"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Invalid RetailRocket item properties schema: {path}")
            for row in reader:
                if row["property"] != "categoryid":
                    continue
                try:
                    timestamp, item_id, category_id = int(row["timestamp"]), int(row["itemid"]), int(row["value"])
                except (TypeError, ValueError):
                    continue
                if item_id < 0 or category_id < 0 or (cutoff_timestamp is not None and timestamp > cutoff_timestamp):
                    continue
                previous = assignments.get(item_id)
                if previous is None or timestamp >= previous[0]:
                    assignments[item_id] = (timestamp, category_id)

    parents = {}
    with Path(category_tree_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"categoryid", "parentid"}.issubset(reader.fieldnames or []):
            raise ValueError("RetailRocket category tree must contain categoryid,parentid")
        for row in reader:
            try:
                category = int(row["categoryid"])
                parent = None if row["parentid"] in ("", "None", "null") else int(row["parentid"])
            except (TypeError, ValueError):
                continue
            parents[category] = parent

    output = {}
    for item_id, (_, category) in assignments.items():
        if category not in parents:
            continue
        seen = set()
        root = category
        while parents[root] is not None:
            if root in seen:
                raise ValueError(f"Cycle in RetailRocket category tree at {root}")
            seen.add(root)
            parent = parents[root]
            if parent not in parents:
                root = -1
                break
            root = parent
        if root >= 0:
            output[item_id] = root
    return output
