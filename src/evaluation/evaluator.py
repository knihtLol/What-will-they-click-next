"""Model-only inference timing and ranking evaluation."""
from __future__ import annotations
from time import perf_counter
from statistics import mean
from .metrics import hit_rate_at_k, ndcg_at_k


def evaluate(recommender, test_queries, k: int = 10):
    hits, ndcgs, latencies = [], [], []
    test_queries = list(test_queries)
    device = getattr(getattr(recommender, "inner", recommender), "device", None)
    try:
        import torch
        sync = bool(device is not None and str(device).startswith("cuda") and torch.cuda.is_available())
    except ImportError:
        sync = False
    for _, prefix, _ in test_queries[:min(5, len(test_queries))]:
        recommender.recommend(prefix, k)
    for _, prefix, target in test_queries:
        if sync:
            torch.cuda.synchronize(device)
        start = perf_counter()
        output = recommender.recommend(prefix, k)
        if sync:
            torch.cuda.synchronize(device)
        latencies.append((perf_counter() - start) * 1000)
        hits.append(hit_rate_at_k(output, target, k))
        ndcgs.append(ndcg_at_k(output, target, k))
    return {"hr@10": mean(hits) if hits else 0.0,
            "ndcg@10": mean(ndcgs) if ndcgs else 0.0,
            "latency_ms": mean(latencies) if latencies else 0.0,
            "latency_samples": len(latencies), "queries": len(test_queries)}
