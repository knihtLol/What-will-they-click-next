"""YAML loading, defaults validation and implementation factories."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"dataset", "recommender", "session_input", "scoring", "embeddings", "training", "evaluation", "seed", "device"}
    missing = required - set(config or {})
    if missing:
        raise ValueError(f"Configuration is missing keys: {sorted(missing)}")
    if config["session_input"]["type"] not in {"last_item", "last_5", "whole_session"}:
        raise ValueError("session_input.type must be last_item, last_5, or whole_session")
    if config["scoring"]["type"] not in {"full_softmax", "brute_force", "hnsw"}:
        raise ValueError("Unsupported scoring.type")
    if config["embeddings"]["type"] not in {"output_embeddings", "cooccurrence", "tied_input_output"}:
        raise ValueError("Unsupported embeddings.type")
    if int(config["embeddings"].get("dimension", 64)) < 1:
        raise ValueError("embeddings.dimension must be positive")
    if config["recommender"]["type"] not in {
        "most_popular", "item_knn", "session_knn", "gru", "lstm", "transformer"
    }:
        raise ValueError("Unsupported recommender.type")
    if config["evaluation"].get("k", 10) != 10:
        raise ValueError("Project comparison requires evaluation.k=10")
    if config["evaluation"].get("protocol", "strict_time") not in {"strict_time", "leave_last_out"}:
        raise ValueError("Unsupported evaluation.protocol")
    return config


def build_recommender(config: dict[str, Any]):
    kind, params = config["recommender"]["type"], config["recommender"].get("params", {})
    if kind == "most_popular":
        from src.recommenders.most_popular import MostPopular
        model = MostPopular(top_k=config["evaluation"].get("k", 10))
    if kind == "item_knn":
        from src.recommenders.item_knn import ItemKNN
        model = ItemKNN(max_neighbors=params.get("max_neighbors", 100), top_k=config["evaluation"].get("k", 10))
    if kind == "session_knn":
        from src.recommenders.session_knn import SessionKNN
        model = SessionKNN(max_neighbors=params.get("max_neighbors", 100), top_k=config["evaluation"].get("k", 10))
    if kind in {"gru", "lstm", "transformer"}:
        from src.recommenders.neural import NeuralSequenceRecommender
        params = dict(params)
        params["embedding_dim"] = int(config["embeddings"].get("dimension", params.get("embedding_dim", 64)))
        model = NeuralSequenceRecommender(kind=kind, top_k=config["evaluation"].get("k", 10), **params)
    elif kind not in {"most_popular", "item_knn", "session_knn", "gru", "lstm", "transformer"}:
        raise ValueError(f"Unknown recommender: {kind}")
    from src.recommenders.id_mapping import ItemIdMappedRecommender
    return ItemIdMappedRecommender(model)


def build_scorer(config: dict[str, Any]):
    """Create an explicitly selected retrieval strategy for vector queries."""
    kind, params = config["scoring"]["type"], config["scoring"].get("params", {})
    if kind == "full_softmax":
        from src.scoring.full_softmax import FullSoftmaxScorer
        return FullSoftmaxScorer()
    if kind == "brute_force":
        from src.scoring.brute_force import BruteForceScorer
        return BruteForceScorer()
    if kind == "hnsw":
        from src.scoring.hnsw import HNSWScorer
        return HNSWScorer(m=params.get("hnsw_m", 16),
                          ef_construction=params.get("ef_construction", 200),
                          ef_search=params.get("ef_search", 100), seed=config.get("seed", 42))
    raise ValueError(f"Unknown scoring strategy: {kind}")
