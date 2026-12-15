"""Train one configured model and evaluate the held-out protocol."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splitting import chronological_split, chronological_three_way_split, leave_last_out
from src.evaluation.evaluator import evaluate
from src.training.trainer import train
from src.utils.config import build_recommender, load_config
from src.utils.reproducibility import set_seed


def iter_records(path):
    """Yield validated session records one JSONL row at a time."""
    source = Path(path)
    paths = sorted(source.glob("part-*.json")) if source.is_dir() else [source]
    found = False
    for item in paths:
        with item.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if len(row.get("items", [])) != len(row.get("timestamps", [])):
                    raise ValueError(f"Item/timestamp count mismatch in sequence {row.get('session_id')}")
                found = True
                yield row
    if not found:
        raise ValueError(f"No sequences found in {path}")


def load_records(path):
    """Compatibility helper for callers that explicitly need materialized records."""
    return list(iter_records(path))


def validate_dataset_records(records, dataset):
    """Validate interaction semantics and identify synthetic-only provenance in one pass."""
    if dataset not in {"retailrocket", "movielens-1m"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    saw_synthetic = saw_observed = saw_record = False
    for row in records:
        saw_record = True
        is_rating = row.get("interaction_type") == "rating"
        if dataset == "movielens-1m":
            if not is_rating or len(row.get("ratings", [])) != len(row["items"]):
                raise ValueError("MovieLens config requires MovieLens rating-history JSONL; datasets cannot be mixed")
        elif is_rating:
            raise ValueError("RetailRocket click config cannot consume MovieLens rating histories")
        is_synthetic = row.get("data_kind") == "synthetic" or str(row["session_id"]).startswith("synthetic_")
        saw_synthetic |= is_synthetic
        saw_observed |= not is_synthetic
        if saw_synthetic and saw_observed:
            raise ValueError("Synthetic and observed data cannot be mixed in one evaluation")
    if not saw_record:
        raise ValueError("No sequences found")
    return saw_synthetic


def iter_interaction_rows(records):
    """Flatten records lazily into the row schema used by chronological splitters."""
    for record in records:
        for item, timestamp in zip(record["items"], record["timestamps"]):
            yield {"session_id": str(record["session_id"]), "item_id": int(item),
                   "timestamp": int(timestamp)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--checkpoint", default="results/logs/model.pt")
    parser.add_argument("--output", default="results/tables/metrics.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data is None:
        filename = "movielens_histories.jsonl" if config["dataset"] == "movielens-1m" else "retailrocket_sessions.jsonl"
        args.data = str(Path(config["data"]["processed_path"]) / filename)
    set_seed(config["seed"])
    dataset = config["dataset"]
    synthetic = validate_dataset_records(iter_records(args.data), dataset)
    if config["evaluation"]["protocol"] == "leave_last_out":
        records = load_records(args.data)
        train_sequences, test = leave_last_out(iter_interaction_rows(records))
        validation = []
        del records
    elif config["evaluation"]["protocol"] == "strict_time":
        validation_fraction = config["evaluation"].get("validation_fraction", 0.1)
        if validation_fraction > 0:
            train_sequences, validation, test = chronological_three_way_split(
                iter_interaction_rows(iter_records(args.data)),
                config["evaluation"].get("train_fraction", 0.7), validation_fraction)
        else:
            train_sequences, test = chronological_split(
                iter_interaction_rows(iter_records(args.data)), config["evaluation"].get("train_fraction", 0.8))
            validation = []
    else:
        raise ValueError("protocol must be strict_time or leave_last_out")
    known_items = {item for sequence in train_sequences.values() for item in sequence}
    valid_validation = [(sid, prefix, target) for sid, prefix, target in validation if target in known_items]
    valid_test = [(sid, prefix, target) for sid, prefix, target in test if target in known_items]
    if not valid_test:
        raise ValueError("No evaluable test targets remain in the training catalog; cannot report HR/NDCG")
    dropped_unseen = len(test) - len(valid_test)
    model = build_recommender(config)
    is_neural = getattr(model, "kind", None) is not None
    model, training_seconds = train(model, train_sequences, config, args.checkpoint if is_neural else None)
    result = evaluate(model, valid_test, config["evaluation"].get("k", 10))
    validation_result = evaluate(model, valid_validation, config["evaluation"].get("k", 10)) if valid_validation else None
    result.update({"training_seconds": training_seconds, "training_time_seconds": training_seconds,
                   "protocol": config["evaluation"]["protocol"],
                   "seed": config["seed"], "catalog_size": len(known_items),
                   "dataset": "synthetic_click_fixture" if synthetic else dataset,
                   "configured_dataset": dataset,
                   "interaction_type": "synthetic_click" if synthetic else "rating" if dataset == "movielens-1m" else "click",
                   "data_provenance": "synthetic" if synthetic else "local_dataset",
                   "unseen_targets_excluded": dropped_unseen,
                   "training_budget_exhausted": getattr(getattr(model, "inner", model), "budget_exhausted", False),
                   "training_complete": not getattr(model, "training_budget_exhausted", False),
                   "training_device": getattr(model, "training_device", config.get("device")),
                   "gpu_used": bool(getattr(model, "training_gpu_used", False)),
                   "training_examples_per_epoch": getattr(model, "training_examples_per_epoch", None),
                   "training_examples_total": getattr(model, "training_examples_total", None),
                   "training_examples_seen": getattr(model, "training_examples_seen", None),
                   "training_batches": getattr(model, "training_batches", None),
                   "training_epochs_completed": getattr(model, "training_epochs_completed", None),
                   "training_epochs_configured": config["training"].get("epochs"),
                   "training_status": "time_budget_exhausted" if getattr(
                       model, "training_budget_exhausted", False) else "completed",
                   "training_budget_hours": config["training"].get("max_gpu_hours"),
                   "training_index_bytes": getattr(model, "training_index_bytes", None),
                   "peak_gpu_memory_allocated_mb": getattr(model, "training_peak_gpu_memory_allocated_mb", None),
                   "peak_gpu_memory_reserved_mb": getattr(model, "training_peak_gpu_memory_reserved_mb", None),
                   "peak_process_rss_mb": getattr(model, "training_peak_rss_mb", None),
                   "process_rss_delta_mb": getattr(model, "training_peak_rss_delta_mb", None),
                   "host_ram_total_mb": getattr(model, "host_ram_total_mb", None),
                   "host_ram_available_before_mb": getattr(model, "host_ram_available_before_mb", None),
                   "host_ram_available_after_mb": getattr(model, "host_ram_available_after_mb", None),
                   "memory_peak_rss_mb": getattr(model, "training_peak_rss_mb", None),
                   "memory_peak_rss_delta_mb": getattr(model, "training_peak_rss_delta_mb", None)})
    result["validation_metrics"] = validation_result
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
