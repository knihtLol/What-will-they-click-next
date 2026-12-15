"""Run the seven assignment probes for selected data/configs and save raw runs.

This command can be expensive: it fits every config for each supplied seed and
protocol. Outputs retain data_provenance and are never synthesized from missing
observations. The 1M-catalog benchmark remains the separate explicit script.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splitting import chronological_three_way_split, leave_last_out
from src.evaluation.evaluator import evaluate
from src.evaluation.experiments import (
    cold_start_capability,
    compare_shuffled_recommendations,
    evaluate_by_session_length,
    nearest_neighbors_for_items,
)
from src.training.trainer import train
from src.utils.config import build_recommender, load_config
from src.utils.reproducibility import set_seed
from scripts.train import load_records


def make_splits(records, dataset, protocol, evaluation):
    rows = [{"session_id": str(record["session_id"]), "item_id": int(item), "timestamp": int(timestamp)}
            for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
    if protocol == "leave_last_out":
        train_data, test = leave_last_out(rows)
        validation = []
    else:
        train_data, validation, test = chronological_three_way_split(
            rows, evaluation.get("train_fraction", 0.7), evaluation.get("validation_fraction", 0.1))
    known = {item for sequence in train_data.values() for item in sequence}
    validation = [query for query in validation if query[2] in known]
    test = [query for query in test if query[2] in known]
    if not test:
        raise ValueError(f"No known-item test targets for {dataset}/{protocol}")
    return train_data, validation, test, known


def validate_dataset_interactions(dataset: str, records: list[dict], synthetic: bool) -> None:
    """Fail fast if config and record interaction semantics disagree."""
    rating_flags = [row.get("interaction_type") == "rating" for row in records]
    if any(rating_flags) and not all(rating_flags):
        raise ValueError("Rating histories and click sessions cannot be mixed")
    if synthetic:
        return
    if dataset == "movielens-1m" and not all(rating_flags):
        raise ValueError("MovieLens config requires MovieLens rating-history records")
    if dataset == "retailrocket" and any(rating_flags):
        raise ValueError("RetailRocket click config cannot consume MovieLens rating histories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=[
        "configs/most_popular.yaml", "configs/item_knn.yaml", "configs/session_knn.yaml",
        "configs/gru.yaml", "configs/lstm.yaml", "configs/transformer.yaml",
    ])
    parser.add_argument("--protocols", nargs="+", choices=["strict_time", "leave_last_out"],
                        default=["strict_time", "leave_last_out"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--output", type=Path, default=Path("results/tables/assignment_experiments.json"))
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Pass exactly three distinct seeds")
    records = load_records(args.data)
    synthetic = all(row.get("data_kind") == "synthetic" or str(row["session_id"]).startswith("synthetic_")
                    for row in records)
    if any(row.get("data_kind") == "synthetic" or str(row["session_id"]).startswith("synthetic_")
           for row in records) and not synthetic:
        parser.error("Synthetic and observed data cannot be mixed")
    try:
        for config_path in args.configs:
            validate_dataset_interactions(load_config(config_path)["dataset"], records, synthetic)
    except ValueError as exc:
        parser.error(str(exc))
    session_lengths = {str(row["session_id"]): len(row.get("items", [])) for row in records}
    raw_runs = []
    for config_path in args.configs:
        base_config = load_config(config_path)
        dataset = "synthetic_click_fixture" if synthetic else base_config["dataset"]
        for protocol in args.protocols:
            train_data, validation, test, known = make_splits(
                records, dataset, protocol, base_config["evaluation"])
            for seed in args.seeds:
                config = load_config(config_path)
                config["seed"] = seed
                config["evaluation"]["protocol"] = protocol
                set_seed(seed)
                model = build_recommender(config)
                checkpoint = None
                if getattr(model, "kind", None) is not None:
                    checkpoint = Path("results/logs/runs") / f"{Path(config_path).stem}_{protocol}_seed{seed}.pt"
                model, training_seconds = train(model, train_data, config, checkpoint)
                k = config["evaluation"].get("k", 10)
                metrics = evaluate(model, test, k)
                length_metrics = evaluate_by_session_length(model, test, k, session_lengths)
                shuffle_metrics = compare_shuffled_recommendations(model, test, k, seed)
                cold_id = max(known) + 1 if known and all(isinstance(item, int) for item in known) else "__new_item__"
                cold_result = cold_start_capability(model, cold_id)
                nearest = []
                inner = getattr(model, "inner", model)
                if getattr(inner, "kind", None) == "gru" and getattr(inner, "embedding_strategy", None) == "output_embeddings":
                    vectors = inner.model.item_vectors.detach().cpu().numpy()
                    ids = model.encoder.index_to_item
                    query_ids = ids[: min(5, len(ids))]
                    nearest = nearest_neighbors_for_items(vectors, ids, query_ids, k=5)
                raw_runs.append({
                    "config": config_path, "model": config["recommender"]["type"],
                    "dataset": dataset, "data_provenance": "synthetic" if synthetic else "local_dataset",
                    "protocol": protocol, "seed": seed, "catalog_size": len(known),
                    "metrics": metrics, "training_seconds": training_seconds,
                    "memory_peak_rss_mb": getattr(model, "training_peak_rss_mb", None),
                    "peak_process_rss_mb": getattr(model, "training_peak_rss_mb", None),
                    "process_rss_delta_mb": getattr(model, "training_peak_rss_delta_mb", None),
                    "peak_gpu_memory_allocated_mb": getattr(model, "training_peak_gpu_memory_allocated_mb", None),
                    "peak_gpu_memory_reserved_mb": getattr(model, "training_peak_gpu_memory_reserved_mb", None),
                    "training_device": getattr(model, "training_device", config.get("device")),
                    "gpu_used": getattr(model, "training_gpu_used", False),
                    "training_examples_per_epoch": getattr(model, "training_examples_per_epoch", None),
                    "training_examples_total": getattr(model, "training_examples_total", None),
                    "training_examples_seen": getattr(model, "training_examples_seen", None),
                    "training_batches": getattr(model, "training_batches", None),
                    "training_epochs_completed": getattr(model, "training_epochs_completed", None),
                    "training_budget_exhausted": getattr(model, "training_budget_exhausted", False),
                    "training_complete": not getattr(model, "training_budget_exhausted", False),
                    "training_index_bytes": getattr(model, "training_index_bytes", None),
                    "host_ram_total_mb": getattr(model, "host_ram_total_mb", None),
                    "host_ram_available_before_mb": getattr(model, "host_ram_available_before_mb", None),
                    "host_ram_available_after_mb": getattr(model, "host_ram_available_after_mb", None),
                    "length_basis": "original_session_length",
                    "length_buckets": length_metrics, "shuffle_comparison": shuffle_metrics,
                    "cold_start": cold_result, "gru_output_neighbors": nearest,
                    "validation_metrics": evaluate(model, validation, k) if validation else None,
                })
                print(f"Finished {dataset} {config['recommender']['type']} {protocol} seed={seed}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in raw_runs:
        grouped[(row["model"], row["protocol"], row["dataset"])].append(row)
    summaries = []
    for (model_name, protocol, dataset), runs in grouped.items():
        summary = {"model": model_name, "protocol": protocol, "dataset": dataset,
                   "data_provenance": runs[0]["data_provenance"], "seeds": [row["seed"] for row in runs]}
        metric_values = {
            "hr@10": [row["metrics"]["hr@10"] for row in runs],
            "ndcg@10": [row["metrics"]["ndcg@10"] for row in runs],
            "training_seconds": [row["training_seconds"] for row in runs],
            "latency_ms": [row["metrics"]["latency_ms"] for row in runs],
            "shuffle_overlap": [row["shuffle_comparison"]["mean_top_k_overlap"] for row in runs],
        }
        for name, values in metric_values.items():
            summary[name + "_mean"] = mean(values)
            summary[name + "_std"] = stdev(values) if len(values) > 1 else 0.0
        summary["length_buckets"] = {
            bucket: {
                metric: {
                    "mean": mean(run["length_buckets"][bucket][metric] for run in runs
                                 if bucket in run["length_buckets"]),
                    "std": stdev([run["length_buckets"][bucket][metric] for run in runs
                                  if bucket in run["length_buckets"]])
                    if sum(bucket in run["length_buckets"] for run in runs) > 1 else 0.0,
                }
                for metric in ("hr@10", "ndcg@10")
            }
            for bucket in sorted({b for run in runs for b in run["length_buckets"]})
        }
        summary["cold_start_recommendable_count"] = sum(
            bool(run["cold_start"]["recommendable_without_features"]) for run in runs)
        summaries.append(summary)
    args.output.write_text(json.dumps({"runs": raw_runs, "summary": summaries}, indent=2), encoding="utf-8")
    print(f"Saved {len(raw_runs)} raw experiment runs to {args.output}")


if __name__ == "__main__":
    main()
