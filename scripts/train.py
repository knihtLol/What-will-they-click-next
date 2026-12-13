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


def load_records(path):
    source = Path(path)
    paths = sorted(source.glob("part-*.json")) if source.is_dir() else [source]
    records = [json.loads(line) for item in paths for line in item.open(encoding="utf-8") if line.strip()]
    if not records:
        raise ValueError(f"No sequences found in {path}")
    for row in records:
        if len(row.get("items", [])) != len(row.get("timestamps", [])):
            raise ValueError(f"Item/timestamp count mismatch in sequence {row.get('session_id')}")
    return records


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
    records = load_records(args.data)
    dataset = config["dataset"]
    if dataset == "movielens-1m":
        if any(row.get("interaction_type") != "rating" or len(row.get("ratings", [])) != len(row["items"])
               for row in records):
            raise ValueError("MovieLens config requires MovieLens rating-history JSONL; datasets cannot be mixed")
    elif dataset == "retailrocket":
        if any(row.get("interaction_type") == "rating" for row in records):
            raise ValueError("RetailRocket click config cannot consume MovieLens rating histories")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    synthetic_flags = [row.get("data_kind") == "synthetic" or str(row["session_id"]).startswith("synthetic_")
                       for row in records]
    if any(synthetic_flags) and not all(synthetic_flags):
        raise ValueError("Synthetic and observed data cannot be mixed in one evaluation")
    synthetic = all(synthetic_flags)
    sequences = {str(row["session_id"]): [int(item) for item in row["items"]] for row in records}
    if config["evaluation"]["protocol"] == "leave_last_out":
        train_sequences, test = leave_last_out([{"session_id": sid, "item_id": item, "timestamp": index}
                                                for sid, items in sequences.items() for index, item in enumerate(items)])
        validation = []
    elif config["evaluation"]["protocol"] == "strict_time":
        rows = [{"session_id": str(record["session_id"]), "item_id": int(item), "timestamp": int(timestamp)}
                for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
        validation_fraction = config["evaluation"].get("validation_fraction", 0.1)
        if validation_fraction > 0:
            train_sequences, validation, test = chronological_three_way_split(
                rows, config["evaluation"].get("train_fraction", 0.7), validation_fraction)
        else:
            train_sequences, test = chronological_split(
                rows, config["evaluation"].get("train_fraction", 0.8))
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
    result.update({"training_seconds": training_seconds, "protocol": config["evaluation"]["protocol"],
                   "seed": config["seed"], "catalog_size": len(known_items),
                   "dataset": "synthetic_click_fixture" if synthetic else dataset,
                   "configured_dataset": dataset,
                   "interaction_type": "synthetic_click" if synthetic else "rating" if dataset == "movielens-1m" else "click",
                   "data_provenance": "synthetic" if synthetic else "local_dataset",
                   "unseen_targets_excluded": dropped_unseen,
                   "training_budget_exhausted": getattr(getattr(model, "inner", model), "budget_exhausted", False),
                   "memory_peak_rss_mb": getattr(model, "training_peak_rss_mb", None),
                   "memory_peak_rss_delta_mb": getattr(model, "training_peak_rss_delta_mb", None)})
    result["validation_metrics"] = validation_result
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
