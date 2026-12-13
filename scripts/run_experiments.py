"""Run configured variants and seeds, preserving each raw metrics record."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["configs/most_popular.yaml", "configs/item_knn.yaml", "configs/session_knn.yaml", "configs/gru.yaml", "configs/lstm.yaml", "configs/transformer.yaml"])
    parser.add_argument("--data", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    loaded_configs = {}
    for config_path in args.configs:
        with Path(config_path).open(encoding="utf-8") as stream:
            loaded_configs[config_path] = yaml.safe_load(stream)
    configured_seeds = loaded_configs[args.configs[0]]["evaluation"].get("seeds", [42, 43, 44])
    seeds = args.seeds if args.seeds is not None else configured_seeds
    if any(config["evaluation"].get("seeds", configured_seeds) != configured_seeds
           for config in loaded_configs.values()):
        raise SystemExit("All variants must use the same evaluation.seeds for a fair comparison")
    output = Path("results/logs/seed_metrics.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise SystemExit("Provide exactly three distinct seeds for assignment comparisons")
    runs_dir = Path("results/logs/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for config_path in args.configs:
        config = loaded_configs[config_path]
        for seed in seeds:
            config["seed"] = seed
            config["evaluation"]["seeds"] = seeds
            temporary = runs_dir / f"{Path(config_path).stem}_seed{seed}.yaml"
            temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            metric_path = runs_dir / f"{Path(config_path).stem}_seed{seed}.json"
            checkpoint_path = runs_dir / f"{Path(config_path).stem}_seed{seed}.pt"
            command = [sys.executable, "scripts/train.py", "--config", str(temporary),
                       "--output", str(metric_path), "--checkpoint", str(checkpoint_path)]
            if args.data is not None:
                command.extend(["--data", args.data])
            subprocess.run(command, check=True)
            record = json.loads(metric_path.read_text(encoding="utf-8"))
            record["config"] = config_path
            records.append(record)
    output.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    print(f"Wrote {len(records)} measured runs to {output}")


if __name__ == "__main__":
    main()
