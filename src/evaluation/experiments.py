"""Reusable experiment helpers for session and protocol comparisons."""
from __future__ import annotations
from collections import defaultdict
from .evaluator import evaluate


def evaluate_by_session_length(recommender, test_queries, k=10, session_lengths=None):
    """Evaluate by original session length when supplied, else prefix length.

    ``test_queries`` contain only the observed prefix, so full-session buckets
    require a session-id to original-length mapping from the prepared records.
    """
    buckets = defaultdict(list)
    for query in test_queries:
        length = (session_lengths[str(query[0])] if session_lengths is not None
                  else len(query[1]))
        label = "1-2" if length <= 2 else "3-5" if length <= 5 else "6-10" if length <= 10 else "11+"
        buckets[label].append(query)
    order = {"1-2": 0, "3-5": 1, "6-10": 2, "11+": 3}
    return {label: evaluate(recommender, rows, k)
            for label, rows in sorted(buckets.items(), key=lambda pair: order[pair[0]])}


def shuffled_session_queries(test_queries, seed=42):
    import random
    rng = random.Random(seed)
    output = []
    for session_id, prefix, target in test_queries:
        shuffled = list(prefix)
        rng.shuffle(shuffled)
        output.append((session_id, shuffled, target))
    return output


def ranking_recall(exact_ids, approximate_ids):
    exact, approximate = set(exact_ids), set(approximate_ids)
    return len(exact & approximate) / len(exact) if exact else 1.0


def nearest_item_neighbors(item_vectors, item_ids, query_item_id, k=5):
    """Return cosine-nearest item IDs, excluding the query item itself."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Nearest-neighbor lookup requires NumPy") from exc
    vectors = np.asarray(item_vectors, dtype=np.float32)
    ids = list(item_ids)
    if vectors.ndim != 2 or len(ids) != len(vectors):
        raise ValueError("item_vectors rows must correspond one-to-one with item_ids")
    if query_item_id not in ids or k < 1:
        raise ValueError("query item must exist and k must be positive")
    query_index = ids.index(query_item_id)
    norms = np.linalg.norm(vectors, axis=1)
    denominator = np.maximum(norms * norms[query_index], 1e-12)
    similarity = vectors @ vectors[query_index] / denominator
    similarity[query_index] = -np.inf
    indices = np.argsort(-similarity, kind="stable")[:k]
    return [(ids[index], float(similarity[index])) for index in indices]


def nearest_neighbors_for_items(item_vectors, item_ids, query_item_ids, k=5):
    """Return cosine-nearest neighbours for several known items, keyed by ID."""
    ids = list(item_ids)
    missing = [item_id for item_id in query_item_ids if item_id not in ids]
    if missing:
        raise ValueError(f"Query items are absent from the vector catalog: {missing}")
    return {
        query_id: [{"item_id": item_id, "cosine_similarity": similarity}
                   for item_id, similarity in nearest_item_neighbors(item_vectors, ids, query_id, k)]
        for query_id in query_item_ids
    }


def compare_shuffled_recommendations(recommender, test_queries, k=10, seed=42):
    """Compare score metrics and top-k overlap before/after session shuffling."""
    test_queries = list(test_queries)
    original_metrics = evaluate(recommender, test_queries, k)
    shuffled_queries = shuffled_session_queries(test_queries, seed)
    shuffled_metrics = evaluate(recommender, shuffled_queries, k)
    overlaps = []
    for (_, original_session, _), (_, shuffled_session, _) in zip(test_queries, shuffled_queries):
        original = set(recommender.recommend(original_session, k))
        shuffled = set(recommender.recommend(shuffled_session, k))
        denominator = min(k, len(original), len(shuffled))
        overlaps.append(len(original & shuffled) / denominator if denominator else 1.0)
    return {"original": original_metrics, "shuffled": shuffled_metrics,
            "mean_top_k_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0,
            "queries": len(test_queries)}


def cold_start_capability(recommender, item_id):
    """Describe whether an interaction-only fitted model contains a new item ID."""
    encoder = getattr(recommender, "encoder", None)
    if encoder is not None:
        known = item_id in encoder.item_to_index
    else:
        catalog = set(getattr(recommender, "ranked_items", []))
        catalog.update(getattr(recommender, "neighbors", {}).keys())
        popularity = getattr(recommender, "popularity", [])
        catalog.update(popularity.keys() if hasattr(popularity, "keys") else popularity)
        known = item_id in catalog
    return {"item_id": item_id, "known_from_training_interactions": known,
            "recommendable_without_features": known,
            "limitation": "Interaction-only models have no item vector or evidence for an unseen item."}
