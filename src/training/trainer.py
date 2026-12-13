"""Training orchestration with elapsed time and checkpoint metadata."""
from pathlib import Path
from time import perf_counter


def _peak_rss_bytes():
    try:
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, AttributeError):
        try:
            import psutil
            return int(psutil.Process().memory_info().rss)
        except ImportError:
            return None


def train(recommender, sessions, config, checkpoint: str | Path | None = None):
    before_peak = _peak_rss_bytes()
    start = perf_counter()
    if getattr(recommender, "kind", None) is not None:
        recommender.fit(sessions, **{
            "epochs": config["training"]["epochs"],
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["learning_rate"],
            "device": config["device"], "seed": config["seed"],
            "session_input": config["session_input"]["type"],
            "scoring_strategy": config["scoring"]["type"],
            "embedding_strategy": config["embeddings"]["type"],
            "scoring_params": config["scoring"].get("params", {}),
            "max_gpu_hours": config["training"].get("max_gpu_hours", 2.0),
            "embedding_params": config["embeddings"],
        })
    else:
        recommender.fit(sessions, session_input=config["session_input"]["type"])
    elapsed = perf_counter() - start
    after_peak = _peak_rss_bytes()
    # Process-wide peak includes already loaded data; delta can be zero if the high-water mark predates fit.
    recommender.training_peak_rss_mb = after_peak / (1024 * 1024) if after_peak is not None else None
    recommender.training_peak_rss_delta_mb = (
        max(0, after_peak - before_peak) / (1024 * 1024)
        if after_peak is not None and before_peak is not None else None
    )
    if checkpoint is not None and hasattr(recommender, "model"):
        import torch
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": recommender.model.state_dict(), "kind": recommender.kind,
                    "num_items": recommender.num_items,
                    "item_ids": list(recommender.encoder.index_to_item), "config": config}, path)
    return recommender, elapsed
