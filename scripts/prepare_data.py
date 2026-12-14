"""Prepare either dataset into distinct interaction sequences."""
from __future__ import annotations
import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocessing import load_movielens_1m, load_retailrocket
from src.data.sessionization import sessionize_events


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["retailrocket", "movielens-1m"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/sessions.jsonl"))
    parser.add_argument("--engine", choices=["python", "pyspark"], default="python")
    parser.add_argument("--provenance", choices=["observed", "synthetic"], default="observed")
    args = parser.parse_args()
    if args.engine == "pyspark":
        prepare_with_spark(args.dataset, args.input, args.output, args.provenance)
        return
    events = load_retailrocket(args.input) if args.dataset == "retailrocket" else load_movielens_1m(args.input)
    if args.dataset == "retailrocket":
        rows = sessionize_events(events)
        sequences = defaultdict(list)
        for row in rows:
            sequences[str(row["session_id"])].append({"visitor_id": row["visitor_id"],
                                                       "item_id": row["item_id"],
                                                       "timestamp": row["timestamp"]})
        records = [{"session_id": sid, "visitor_id": str(values[0]["visitor_id"]),
                    "items": [x["item_id"] for x in sorted(values, key=lambda x: x["timestamp"])],
                    "timestamps": [x["timestamp"] for x in sorted(values, key=lambda x: x["timestamp"])]}
                   for sid, values in sequences.items()]
    else:
        # Ratings are user-history events, not click sessions. Keep the rating label explicit.
        histories = defaultdict(list)
        for event in events:
            histories[str(event["visitor_id"])].append(event)
        records = [{"session_id": f"movielens_user_{user}", "user_id": user, "interaction_type": "rating",
                    "items": [int(row["item_id"]) for row in sorted(rows, key=lambda r: int(r["timestamp"]))],
                    "timestamps": [int(row["timestamp"]) for row in sorted(rows, key=lambda r: int(r["timestamp"]))],
                    "ratings": [float(row["rating"]) for row in sorted(rows, key=lambda r: int(r["timestamp"]))]}
                   for user, rows in histories.items()]
    for record in records:
        record["data_kind"] = args.provenance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"Wrote {len(records)} sequences to {args.output}")


def prepare_with_spark(dataset, source, destination, provenance="observed"):
    """Read, validate, order and sessionize using distributed Spark operations."""
    try:
        from pyspark.sql import SparkSession, Window, functions as F
        from src.data.sessionization import sessionize_events_spark
    except ImportError as exc:
        raise SystemExit("Install pyspark to use --engine pyspark") from exc
    spark = SparkSession.builder.appName("project5-data-preparation").getOrCreate()
    if dataset == "retailrocket":
        raw = spark.read.option("header", True).csv(str(source))
        events = raw.select(
            F.col("visitorid").cast("string").alias("visitor_id"),
            F.col("itemid").cast("long").alias("item_id"),
            F.col("timestamp").cast("long").alias("timestamp"),
            F.col("event").alias("event_type"),
        ).where(F.col("event_type") == "view").dropna().dropDuplicates(
            ["visitor_id", "item_id", "timestamp", "event_type"]
        ).where((F.col("item_id") >= 0) & (F.col("timestamp") >= 0))
        sessions = sessionize_events_spark(events, 30)
        identity = "session_id"
        interaction = None
    else:
        raw = spark.read.text(str(source)).select(F.split("value", "::").alias("fields"))
        events = raw.select(
            F.col("fields").getItem(0).alias("visitor_id"),
            F.col("fields").getItem(1).cast("long").alias("item_id"),
            F.col("fields").getItem(2).cast("double").alias("rating"),
            F.col("fields").getItem(3).cast("long").alias("timestamp"),
        ).dropna().dropDuplicates(["visitor_id", "item_id", "rating", "timestamp"]).where(
            (F.col("item_id") > 0) & (F.col("timestamp") >= 0) &
            (F.col("rating") >= 0.5) & (F.col("rating") <= 5.0)
        )
        identity = "session_id"
        interaction = "rating"
        sessions = events.withColumn("session_id", F.concat(F.lit("movielens_user_"), F.col("visitor_id")))
    event_struct = F.struct(F.col("timestamp"), F.col("item_id"), *([F.col("rating")] if dataset == "movielens-1m" else []))
    grouped = sessions.groupBy(identity).agg(F.sort_array(F.collect_list(event_struct)).alias("ordered_events"))
    output = grouped.select(
        F.col(identity).alias("session_id"),
        F.transform("ordered_events", lambda item: item["item_id"]).alias("items"),
        F.transform("ordered_events", lambda item: item["timestamp"]).alias("timestamps"),
    )
    if dataset == "retailrocket":
        output = output.join(sessions.select("session_id", "visitor_id").dropDuplicates(["session_id"]),
                             on="session_id", how="left")
    else:
        output = output.withColumn("user_id", F.regexp_replace("session_id", "^movielens_user_", ""))
    if interaction:
        output = output.withColumn("interaction_type", F.lit(interaction)).withColumn(
            "ratings", F.transform("ordered_events", lambda item: item["rating"]))
    output = output.withColumn("data_kind", F.lit(provenance))
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.write.mode("overwrite").json(str(destination))
    spark.stop()
    print(f"Wrote Spark JSON records to directory {destination}")


if __name__ == "__main__":
    main()
