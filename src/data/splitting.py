"""Leakage-safe data splitting helpers."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping


def leave_last_out(sessions: Iterable[Mapping[str, object]]):
    """Split each sequence into train prefix and one held-out next item."""
    train: dict[str, list[int]] = {}
    test: list[tuple[str, list[int], int]] = []
    for session_id, items in _group(sessions).items():
        if len(items) < 2:
            continue
        train[session_id] = items[:-1]
        test.append((session_id, items[:-1], items[-1]))
    return train, test


def chronological_split(sessions: Iterable[Mapping[str, object]], train_fraction: float = 0.8):
    """Make one global timestamp cut; every test query sees only earlier clicks."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    all_rows = []
    for row in sessions:
        sid = str(row["session_id"])
        grouped[sid].append(row)
        all_rows.append(row)
    if len(all_rows) < 2:
        raise ValueError("At least two interactions are required for chronological splitting")
    # Sort the owned materialization in place; a second pointer list for
    # ``sorted(all_rows)`` is unnecessary for this split.
    all_rows.sort(key=lambda row: (int(row["timestamp"]), str(row["session_id"])))
    ordered = all_rows
    cut_index = min(len(ordered) - 1, max(1, int(len(ordered) * train_fraction)))
    cutoff = int(ordered[cut_index]["timestamp"])
    train = {}
    test = []
    for sid, rows in grouped.items():
        ordered_rows = sorted(rows, key=lambda row: (int(row["timestamp"]), int(row["item_id"])))
        train_items = [int(row["item_id"]) for row in ordered_rows if int(row["timestamp"]) < cutoff]
        if train_items:
            train[sid] = train_items
        prefix = []
        for row in ordered_rows:
            if int(row["timestamp"]) >= cutoff:
                test.append((sid, list(prefix), int(row["item_id"])))
            prefix.append(int(row["item_id"]))
    if not train:
        raise ValueError("The timestamp distribution left no training interactions; use more data or another split")
    return train, sorted(test, key=lambda row: (row[0], len(row[1])))


def chronological_user_history_split(records, train_fraction: float = 0.8):
    """Split long per-user histories at one global timestamp boundary.

    Earlier interactions within a user's test period are valid context for a
    later online query; no post-cutoff interactions are used to fit the model.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    events = []
    for record in records:
        sid = str(record.get("session_id", record.get("user_id")))
        for index, (item, timestamp) in enumerate(zip(record["items"], record["timestamps"])):
            events.append((int(timestamp), sid, index, int(item)))
    if len(events) < 2:
        raise ValueError("At least two timestamped interactions are required")
    events.sort()
    boundary_index = min(len(events) - 1, max(1, int(len(events) * train_fraction)))
    cutoff = events[boundary_index][0]
    train: dict[str, list[int]] = defaultdict(list)
    histories: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for timestamp, sid, index, item in events:
        histories[sid].append((timestamp, index, item))
        if timestamp < cutoff:
            train[sid].append(item)
    queries = []
    for sid, history in histories.items():
        history.sort()
        prefix = []
        for timestamp, _, item in history:
            if timestamp >= cutoff:
                queries.append((sid, list(prefix), item))
            prefix.append(item)
    if not train:
        raise ValueError("The timestamp distribution left no training interactions; use more data or another split")
    return dict(train), sorted(queries, key=lambda row: (row[0], len(row[1])))


def chronological_three_way_split(rows, train_fraction: float = 0.7, validation_fraction: float = 0.1):
    """Split timestamped interactions globally into train, validation and test.

    The remaining fraction is the test period. Queries in each later period use
    only earlier events from their own session/history as context.
    """
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("train_fraction and validation_fraction must be in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    flat = list(rows)
    if len(flat) < 3:
        raise ValueError("At least three timestamped interactions are required")
    for row in flat:
        grouped[str(row["session_id"])].append(row)
    flat.sort(key=lambda row: (int(row["timestamp"]), str(row["session_id"])))
    train_index = max(1, int(len(flat) * train_fraction))
    validation_index = max(train_index + 1, int(len(flat) * (train_fraction + validation_fraction)))
    validation_index = min(len(flat) - 1, validation_index)
    train_cutoff = int(flat[train_index]["timestamp"])
    test_cutoff = int(flat[validation_index]["timestamp"])
    if train_cutoff >= test_cutoff:
        raise ValueError("Timestamp ties prevent non-empty chronological validation/test periods")
    train: dict[str, list[int]] = {}
    validation, test = [], []
    for sid, session_rows in grouped.items():
        ordered = sorted(session_rows, key=lambda row: (int(row["timestamp"]), int(row["item_id"])))
        train_items = [int(row["item_id"]) for row in ordered if int(row["timestamp"]) < train_cutoff]
        if train_items:
            train[sid] = train_items
        prefix = []
        for row in ordered:
            timestamp = int(row["timestamp"])
            query = (sid, list(prefix), int(row["item_id"]))
            if train_cutoff <= timestamp < test_cutoff:
                validation.append(query)
            elif timestamp >= test_cutoff:
                test.append(query)
            prefix.append(int(row["item_id"]))
    if not train or not validation or not test:
        raise ValueError("Timestamp cut produced an empty train, validation or test partition")
    ordering = lambda query: (query[0], len(query[1]))
    return train, sorted(validation, key=ordering), sorted(test, key=ordering)


def _group(rows: Iterable[Mapping[str, object]]) -> dict[str, list[int]]:
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["session_id"])].append((int(row["timestamp"]), int(row["item_id"])))
    return {sid: [item for _, item in sorted(items)] for sid, items in grouped.items()}
