"""Ranking metrics with explicit top-k semantics."""
import math


def hit_rate_at_k(recommendations, target: int, k: int = 10) -> float:
    return float(target in list(recommendations)[:k])


def ndcg_at_k(recommendations, target: int, k: int = 10) -> float:
    try:
        rank = list(recommendations)[:k].index(target)
    except ValueError:
        return 0.0
    return 1.0 / math.log2(rank + 2)
