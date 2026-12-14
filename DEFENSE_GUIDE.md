# Project 5 defense guide

## Architecture

`configs/*.yaml` selects the dataset, recommender, session input policy, neural scorer, item-vector strategy, training budget, seed and evaluation protocol. `scripts/train.py` loads prepared sessions, validates interaction semantics, splits by time, builds the configured recommender through `src/utils/config.py`, trains it, evaluates HR@10/NDCG@10, and writes a JSON result. Baselines and neural recommenders share the ID-mapping adapter and return original item IDs with previously observed items excluded.

## Live recommender swap

Edit the single `type` value under `recommender` in a config, or use the ready-made config for each model:

```yaml
recommender:
  type: item_knn # most_popular | item_knn | session_knn | gru | lstm | transformer
```

Then run the same pipeline command, changing only the config path:

```bash
python scripts/train.py --config configs/most_popular.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/most-popular.json
python scripts/train.py --config configs/item_knn.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/item-knn.json
python scripts/train.py --config configs/session_knn.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/session-knn.json
python scripts/train.py --config configs/gru.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/gru.json
python scripts/train.py --config configs/lstm.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/lstm.json
python scripts/train.py --config configs/transformer.yaml --data data/processed/synthetic_sessions.jsonl --output /tmp/transformer.json
```

The first three commands were exercised end to end in the current environment. Neural variants use the same factory and pipeline, and have conditional one-epoch integration tests, but could not execute here because PyTorch is not installed. Do not present that as a successful live neural swap. Once requirements install successfully, run the six commands above and inspect each JSON's `model`, `dataset`, `training_seconds`, `hr@10`, `ndcg@10`, and `latency_ms` fields.

## Component choices

- `session_input.type`: `last_item`, `last_5`, or `whole_session`.
- Neural `scoring.type`: `full_softmax`, `brute_force`, or `hnsw`.
- Neural `embeddings.type`: `output_embeddings`, `cooccurrence`, or `tied_input_output`.
- `evaluation.protocol`: `strict_time` or `leave_last_out`.

For example, switch a GRU to approximate retrieval by using `configs/gru_hnsw.yaml`. Baseline recommenders retain their algorithm-specific ranking; the neural scorer/vector settings apply to sequence models.

## Run the available synthetic demonstration

```bash
python scripts/make_synthetic_data.py
python scripts/run_assignment_experiments.py \
  --data data/processed/synthetic_sessions.jsonl \
  --configs configs/most_popular.yaml configs/item_knn.yaml configs/session_knn.yaml \
  --protocols strict_time leave_last_out --seeds 42 43 44
python scripts/plot_assignment_experiments.py --input results/tables/assignment_experiments.json
```

This is a synthetic smoke run (30 sessions, 120 interactions, 12 items), not evidence about RetailRocket or MovieLens. It demonstrates the three runnable baselines, both evaluation protocols, and the experiment-output pipeline. Q2 buckets use original session length; Q3 reports shuffled-sequence metrics and top-k overlap; Q6 describes whether an item exists in the fitted interaction catalog.

## Dataset experiments

After obtaining and preparing RetailRocket, use the documented commands in `README.md`. Use MovieLens configs only with MovieLens histories; ratings remain ratings. Do not compare results across datasets as though their interaction semantics were identical.

## Category embedding visualization

RetailRocket's downloadable files include item-property category assignments and a category parent tree. Once those files, PyTorch, NumPy, scikit-learn, Matplotlib and Seaborn are available, generate the category-colored PCA map with:

```bash
python scripts/generate_embedding_map.py \
  --config configs/gru.yaml \
  --data data/processed/retailrocket_sessions.jsonl \
  --properties data/raw/retailrocket/item_properties_part1.csv data/raw/retailrocket/item_properties_part2.csv \
  --category-tree data/raw/retailrocket/category_tree.csv \
  --output results/plots/retailrocket_item_embeddings_by_category.png
```

The loader keeps category assignments at or before the train cutoff, resolves categories to validated tree roots, drops missing/invalid metadata and detects category-tree cycles. The plot is not generated until actual trained vectors and category files are available.

## Current verification limits

The available tests verify YAML selection for baselines and synthetic pipeline behavior. In this environment, no dataset archive, PyTorch/NumPy/HNSW stack, or GPU is available; optional neural/scoring tests are reported as skipped. No real-data metrics, GRU neighbors, category plot, one-million-item benchmark, or 20 ms claim is available. See `IMPLEMENTATION_STATUS.md` for evidence and blockers.
