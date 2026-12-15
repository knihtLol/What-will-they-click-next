"""Train configured Transformer on prepared sequences and plot an observed session's attention."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train import load_records
from src.data.splitting import chronological_three_way_split
from src.evaluation.attention import extract_transformer_attention
from src.training.trainer import train
from src.utils.config import build_recommender, load_config
from src.utils.reproducibility import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transformer.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output", default="results/plots/transformer_attention.png")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--head", type=int, default=0)
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import torch
    except ImportError as exc:
        parser.error(f"Transformer attention plot dependencies are unavailable: {exc}")
    config = load_config(args.config)
    if config["recommender"]["type"] != "transformer":
        parser.error("Use a Transformer configuration")
    records = load_records(args.data)
    records_by_id = {str(row["session_id"]): row for row in records}
    if args.session_id not in records_by_id:
        parser.error(f"Unknown session id: {args.session_id}")
    rows = [{"session_id": str(record["session_id"]), "item_id": int(item), "timestamp": int(timestamp)}
            for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
    train_sequences, _, _ = chronological_three_way_split(
        rows, config["evaluation"].get("train_fraction", .7),
        config["evaluation"].get("validation_fraction", .1))
    set_seed(config["seed"])
    recommender, _ = train(build_recommender(config), train_sequences, config)
    inner = recommender.inner
    record = records_by_id[args.session_id]
    raw_prefix = [int(item) for item in record["items"][:-1]]
    if not raw_prefix:
        parser.error("Selected session has no preceding interactions")
    mapped = [recommender.encoder.item_to_index[item] for item in raw_prefix
              if item in recommender.encoder.item_to_index]
    mapped = mapped[-inner.max_sequence_length:]
    if not mapped:
        parser.error("Selected session has no items present in the training catalog")
    device = inner.device
    inputs = torch.tensor([mapped], dtype=torch.long, device=device)
    lengths = torch.tensor([len(mapped)], dtype=torch.long, device=device)
    layers = extract_transformer_attention(inner.model, inputs, lengths)
    layer_index = args.layer if args.layer >= 0 else len(layers) + args.layer
    if not 0 <= layer_index < len(layers):
        parser.error("Requested layer index is out of range")
    attention = layers[layer_index][0]
    if not 0 <= args.head < attention.shape[0]:
        parser.error("Requested head index is out of range")
    matrix = attention[args.head].numpy()
    labels = [str(recommender.encoder.index_to_item[index]) for index in mapped]
    figure, axis = plt.subplots(figsize=(max(6, len(labels) * .55), max(5, len(labels) * .5)))
    sns.heatmap(matrix, xticklabels=labels, yticklabels=labels, cmap="mako", vmin=0,
                annot=len(labels) <= 20, fmt=".2f", ax=axis)
    axis.set(title=f"Transformer attention · session {args.session_id} · layer {layer_index}, head {args.head}",
             xlabel="Key item (attended to)", ylabel="Query item")
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(json.dumps({"session_id": args.session_id, "layer": layer_index, "head": args.head,
                      "input_item_ids": [int(value) for value in labels],
                      "attention_shape": list(matrix.shape), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
