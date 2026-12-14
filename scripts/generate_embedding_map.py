"""Train a configured GRU and plot its item vectors by validated RetailRocket category."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train import load_records
from src.data.item_metadata import load_retailrocket_categories
from src.data.splitting import chronological_three_way_split
from src.embeddings.visualization import plot_embedding_map
from src.training.trainer import train
from src.utils.config import build_recommender, load_config
from src.utils.reproducibility import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gru.yaml")
    parser.add_argument("--data", required=True, help="Prepared RetailRocket sessions JSONL")
    parser.add_argument("--properties", nargs="+", required=True, help="item_properties_part*.csv files")
    parser.add_argument("--category-tree", required=True)
    parser.add_argument("--output", default="results/plots/retailrocket_item_embeddings_by_category.png")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["dataset"] != "retailrocket" or config["recommender"]["type"] != "gru":
        parser.error("Category map requires a RetailRocket GRU config")
    records = load_records(args.data)
    if any(row.get("interaction_type") == "rating" for row in records):
        parser.error("MovieLens ratings cannot be used for the RetailRocket category map")
    rows = [{"session_id": str(record["session_id"]), "item_id": int(item), "timestamp": int(timestamp)}
            for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
    train_sequences, _, _ = chronological_three_way_split(
        rows, config["evaluation"].get("train_fraction", 0.7),
        config["evaluation"].get("validation_fraction", 0.1))
    if not train_sequences:
        parser.error("No training interactions after chronological split")
    ordered_timestamps = sorted(int(row["timestamp"]) for row in rows)
    train_cut = max(1, int(len(ordered_timestamps) * config["evaluation"].get("train_fraction", 0.7)))
    cutoff = ordered_timestamps[train_cut]
    categories = load_retailrocket_categories(args.properties, args.category_tree, cutoff_timestamp=cutoff)
    set_seed(config["seed"])
    model, _ = train(build_recommender(config), train_sequences, config)
    inner = model.inner
    vectors = inner.model.item_vectors.detach().cpu().numpy()
    item_ids = model.encoder.index_to_item
    aligned = [(vectors[index], categories[item_id]) for index, item_id in enumerate(item_ids)
               if item_id in categories]
    if len(aligned) < 3:
        parser.error(f"Only {len(aligned)} training items have validated category metadata; need at least 3")
    import numpy as np
    plot_embedding_map(np.stack([row[0] for row in aligned]), [row[1] for row in aligned], args.output)
    print(f"Saved category map for {len(aligned)} items to {args.output}")


if __name__ == "__main__":
    main()
