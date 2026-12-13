"""Chronological session construction for click events."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

Event = Mapping[str, object]


def sessionize_events(events: Iterable[Event], gap_minutes: int = 30) -> list[dict[str, object]]:
    """Group events by visitor and inactivity gap; timestamps are Unix seconds or ms.

    Returns rows with visitor_id, session_id, item_id, timestamp, event_type.
    A timestamp scale is inferred per event from its magnitude (RetailRocket uses ms).
    """
    if gap_minutes <= 0:
        raise ValueError("gap_minutes must be positive")
    by_visitor: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in events:
        visitor = row.get("visitor_id")
        item = row.get("item_id")
        timestamp = row.get("timestamp")
        if visitor is None or item is None or timestamp is None:
            continue
        try:
            ts = int(timestamp)
            item_id = int(item)
        except (TypeError, ValueError):
            continue
        if item_id < 0 or ts < 0:
            continue
        by_visitor[str(visitor)].append({**row, "timestamp": ts, "item_id": item_id})

    output: list[dict[str, object]] = []
    gap_ms = gap_minutes * 60 * 1000
    for visitor, rows in by_visitor.items():
        rows.sort(key=lambda row: int(row["timestamp"]))
        session_number = 0
        previous: int | None = None
        for row in rows:
            ts = int(row["timestamp"])
            # All RetailRocket data are milliseconds; smaller values are Unix seconds.
            gap = (ts - previous) * (1000 if ts < 10**11 else 1) if previous is not None else 0
            if previous is not None and gap > gap_ms:
                session_number += 1
            output.append({
                "visitor_id": visitor,
                "session_id": f"{visitor}_{session_number}",
                "item_id": int(row["item_id"]),
                "timestamp": ts,
                "event_type": row.get("event_type", row.get("event", "click")),
            })
            previous = ts
    return sorted(output, key=lambda row: (str(row["visitor_id"]), int(row["timestamp"])))


def sessionize_events_spark(events_frame, gap_minutes: int = 30):
    """Distributed counterpart for a Spark frame with visitor_id, item_id, timestamp.

    Returns a new frame and requires a Spark session already owned by the caller.
    """
    try:
        from pyspark.sql import Window, functions as F
    except ImportError as exc:
        raise RuntimeError("Spark sessionization requires pyspark") from exc
    window = Window.partitionBy("visitor_id").orderBy("timestamp")
    seconds_per_unit = F.when(F.col("timestamp") >= 10**11, 1000).otherwise(1)
    gap = (F.col("timestamp") - F.lag("timestamp").over(window)) / seconds_per_unit
    marked = events_frame.withColumn("_new_session", F.when(
        F.lag("timestamp").over(window).isNull() | (gap > gap_minutes * 60), 1).otherwise(0))
    cumulative = window.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    return marked.withColumn("_session_number", F.sum("_new_session").over(cumulative)) \
        .withColumn("session_id", F.concat_ws("_", F.col("visitor_id"), F.col("_session_number"))) \
        .drop("_new_session", "_session_number")
