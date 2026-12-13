"""Session-level item co-occurrence vectors with optional Spark counting."""
from collections import Counter
from itertools import combinations


def cooccurrence_counts(sessions: dict[str, list[int]]) -> Counter[tuple[int, int]]:
    pairs: Counter[tuple[int, int]] = Counter()
    for items in sessions.values():
        for left, right in combinations(sorted(set(items)), 2):
            pairs[left, right] += 1
            pairs[right, left] += 1
    return pairs


def spark_cooccurrence(session_rows, spark_session=None):
    """Count co-occurring pairs with PySpark; accepts rows (session_id, item_id).

    Each pair is returned in both directions; diagonal values are within-session
    item frequencies. The caller owns/stops a supplied Spark session.
    """
    try:
        from pyspark.sql import SparkSession, functions as F
    except ImportError as exc:
        raise RuntimeError("Spark co-occurrence requires pyspark") from exc
    spark = spark_session or SparkSession.builder.appName("session-recommender-cooccurrence").getOrCreate()
    frame = spark.createDataFrame(session_rows, ["session_id", "item_id"])
    unique = frame.dropDuplicates(["session_id", "item_id"])
    left, right = unique.alias("left"), unique.alias("right")
    paired = left.join(right, F.col("left.session_id") == F.col("right.session_id")) \
        .select(F.col("left.item_id").alias("source"), F.col("right.item_id").alias("target"))
    return paired.groupBy("source", "target").count()
