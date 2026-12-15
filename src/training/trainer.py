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


def _host_memory_snapshot():
    """Return host total/available RAM in bytes when the OS exposes it."""
    try:
        values = {}
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                key, value, *_ = line.split()
                if key in {"MemTotal:", "MemAvailable:"}:
                    values[key] = int(value) * 1024
        return {"total_bytes": values.get("MemTotal:"), "available_bytes": values.get("MemAvailable:")}
    except (OSError, ValueError):
        return {"total_bytes": None, "available_bytes": None}


def train(recommender, sessions, config, checkpoint: str | Path | None = None):
    before_peak = _peak_rss_bytes()
    host_before = _host_memory_snapshot()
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
    host_after = _host_memory_snapshot()
    inner = getattr(recommender, "inner", recommender)
    # Process-wide peak includes already loaded data; delta can be zero if the high-water mark predates fit.
    recommender.training_peak_rss_mb = after_peak / (1024 * 1024) if after_peak is not None else None
    recommender.training_peak_rss_delta_mb = (
        max(0, after_peak - before_peak) / (1024 * 1024)
        if after_peak is not None and before_peak is not None else None
    )
    recommender.training_peak_gpu_memory_allocated_mb = getattr(inner, "peak_gpu_memory_allocated_mb", None)
    recommender.training_peak_gpu_memory_reserved_mb = getattr(inner, "peak_gpu_memory_reserved_mb", None)
    recommender.training_device = getattr(inner, "training_device", config.get("device", "unknown"))
    recommender.training_gpu_used = bool(getattr(inner, "gpu_used", False))
    recommender.training_examples_per_epoch = getattr(inner, "training_examples_per_epoch", None)
    recommender.training_examples_total = getattr(inner, "training_examples_total", None)
    recommender.training_examples_seen = getattr(inner, "training_examples_seen", None)
    recommender.training_batches = getattr(inner, "training_batches", None)
    recommender.training_epochs_completed = getattr(inner, "completed_epochs", None)
    recommender.training_budget_exhausted = bool(getattr(inner, "budget_exhausted", False))
    recommender.training_index_bytes = getattr(inner, "training_index_bytes", None)
    recommender.host_ram_total_mb = (host_after["total_bytes"] / (1024 ** 2)
                                     if host_after["total_bytes"] is not None else None)
    recommender.host_ram_available_before_mb = (host_before["available_bytes"] / (1024 ** 2)
                                                if host_before["available_bytes"] is not None else None)
    recommender.host_ram_available_after_mb = (host_after["available_bytes"] / (1024 ** 2)
                                               if host_after["available_bytes"] is not None else None)
    if checkpoint is not None and hasattr(recommender, "model"):
        import torch
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": recommender.model.state_dict(), "kind": recommender.kind,
                    "num_items": recommender.num_items,
                    "item_ids": list(recommender.encoder.index_to_item), "config": config,
                    "training_metrics": {
                        "training_seconds": elapsed,
                        "peak_process_rss_mb": recommender.training_peak_rss_mb,
                        "process_rss_delta_mb": recommender.training_peak_rss_delta_mb,
                        "peak_gpu_memory_allocated_mb": recommender.training_peak_gpu_memory_allocated_mb,
                        "peak_gpu_memory_reserved_mb": recommender.training_peak_gpu_memory_reserved_mb,
                        "host_ram_total_mb": recommender.host_ram_total_mb,
                        "host_ram_available_before_mb": recommender.host_ram_available_before_mb,
                        "host_ram_available_after_mb": recommender.host_ram_available_after_mb,
                        "training_examples_per_epoch": recommender.training_examples_per_epoch,
                        "training_examples_total": recommender.training_examples_total,
                        "training_examples_seen": recommender.training_examples_seen,
                        "training_batches": recommender.training_batches,
                        "training_epochs_completed": recommender.training_epochs_completed,
                        "training_budget_exhausted": recommender.training_budget_exhausted,
                        "training_device": recommender.training_device,
                        "gpu_used": recommender.training_gpu_used,
                        "training_index_bytes": recommender.training_index_bytes,
                    }}, path)
    return recommender, elapsed
