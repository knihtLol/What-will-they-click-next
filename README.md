# What Will They Click Next? Session Recommenders vs. Item Similarity

This repository implements the Project 5 recommendation pipeline described in `Project 5 What will they click next.pdf`. It predicts the next item from a click session and compares classical recommenders with sequence models. It reports HR@10, NDCG@10, training time, inference latency and process memory where available. It makes no claim that a 1M-item catalog meets 20 ms until measured on target hardware.

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for the code audit, verification matrix, test report and remaining assignment work.

## Architecture

- `src/data`: RetailRocket and MovieLens loaders, 30-minute click sessionization, Spark and Python preparation, strict-time and leave-last-out splitters.
- `src/recommenders`: Most Popular, item-kNN, session-kNN, GRU, LSTM, Transformer, and the external-ID adapter.
- `src/scoring`: full softmax, exact batched dot product, and optional HNSW inner-product index.
- `src/embeddings`: local/Spark co-occurrence counts and category-colored embedding-map helper.
- `src/training`: configured fit, wall-time budget, checkpointing and process RSS reporting.
- `src/evaluation`: HR/NDCG, warm-up-aware model inference timing and experiment helpers.
- `configs`: one recommender config per variant plus neural scoring/vector examples.
- `scripts`: preparation, synthetic fixtures, train/evaluate, three-seed runner, result aggregation and catalog benchmark.

YAML selects the recommender, input strategy, neural scoring method and neural item-vector strategy. The ID adapter encodes the training catalog and decodes recommendations to original IDs. It filters every previously clicked item, even when the selected model input is only the last click or last five clicks. Baseline methods retain their algorithm-specific scoring (popularity rank, co-occurrence cosine, or prefix-overlap cosine); vector scorers apply to sequence models.

### Switchable neural components

Set one field in a neural YAML config:

```yaml
session_input: {type: last_item}       # last_item | last_5 | whole_session
scoring: {type: hnsw, params: {hnsw_m: 16, ef_construction: 200, ef_search: 100}}
embeddings: {type: tied_input_output, dimension: 64, engine: local}
```

Available strategies are `full_softmax`, `brute_force`, and `hnsw`; vector strategies are `output_embeddings`, `cooccurrence`, and `tied_input_output`. Co-occurrence embeddings use PPMI and truncated SVD. `engine: pyspark` computes pair counts with Spark before collecting them for SVD; this final collection is a scaling limit. Full softmax, exact, and HNSW paths produce equivalent score definitions for the learned item vectors (HNSW is approximate). Missing optional packages produce explicit errors.

The Transformer adds learned positional embeddings, a causal attention mask, padding mask and last-valid-token pooling. GRU/LSTM pool the last valid recurrent output. All three train on next-item cross-entropy examples. The configured GPU wall-time budget is checked between batches, with CUDA synchronization so elapsed work is included.

## Requirements and environment

Python 3.11 or 3.12 is supported. Dependencies are declared in `requirements.txt`; do not install them globally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use `python3.12` in place of `python3.11` if that is the installed interpreter. On Windows, activate with `.venv\Scripts\activate`. CPU is supported for preparation, baselines and neural tests. `device: auto` chooses CUDA when available; `device: cpu` forces CPU. For GPU use, install the PyTorch build matching the host's CUDA runtime inside this environment, then install the remaining requirements. HNSW may need a C++ compiler if no platform wheel is available.

The development machine has Python 3.14 as its system interpreter and a managed Python 3.11.17 runtime; `.venv` was created from that runtime. Dependency installation was attempted once inside `.venv`, but DNS resolution to the configured package index failed; no packages were installed globally. There is no visible GPU. Run `python scripts/audit_submission_readiness.py` to record the current data-file, dependency, and experiment provenance state in `results/tables/submission_readiness.json`.

## Dataset preparation

Raw data is never downloaded automatically. Place source files in `data/raw/`; generated data and all result artifacts are Git-ignored.

**RetailRocket:** obtain the dataset from the [RetailRocket e-commerce dataset on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) (Kaggle account and dataset terms acceptance may be required). If KaggleHub is installed and authenticated, use the repository downloader:

```bash
python download_retailrocket.py
```

It copies dataset files into `data/raw/retailrocket/`. Otherwise download/unpack manually and put `events.csv` there. In this execution, KaggleHub credentials were available but its API request failed on DNS resolution (`api.kaggle.com`). Only `view` events are treated as clicks; cart/transaction events are not mixed in.

```bash
python scripts/prepare_data.py --dataset retailrocket --input data/raw/retailrocket/events.csv --output data/processed/retailrocket_sessions.jsonl
```

Use distributed Spark CSV reading/sessionization when PySpark and Java are installed:

```bash
python scripts/prepare_data.py --dataset retailrocket --engine pyspark --input data/raw/retailrocket/events.csv --output data/processed/retailrocket_spark
```

Spark output is a JSON directory containing part files; `scripts/train.py` reads either a JSONL file or such a directory.

**MovieLens 1M:** obtain `ml-1m.zip` from the [official GroupLens MovieLens 1M page](https://grouplens.org/datasets/movielens/1m/) or [GroupLens file host](https://files.grouplens.org/datasets/movielens/ml-1m.zip), review its usage terms, and pass the extracted `ratings.dat` file. Direct host resolution failed in this environment at audit time. Ratings stay labeled as ratings and are ordered into user histories; they are not relabeled as clicks.

```bash
python scripts/prepare_data.py --dataset movielens-1m --input data/raw/ml-1m/ratings.dat --output data/processed/movielens_histories.jsonl
python scripts/train.py --config configs/movielens_gru.yaml --data data/processed/movielens_histories.jsonl
```

For Spark preparation of MovieLens, use the same command with `--engine pyspark` and a directory output. Python loaders report malformed, invalid and duplicate row counts through logging. RetailRocket exact duplicate views are dropped. MovieLens ratings outside 1–5, invalid IDs/timestamps and exact duplicate rows are dropped.

## First run: synthetic end-to-end smoke test

This creates a small deterministic fixture for validation. It is synthetic, not observed product data, and its metrics must not be reported as dataset results.

```bash
python scripts/make_synthetic_data.py
python scripts/train.py --config configs/most_popular.yaml --data data/processed/synthetic_sessions.jsonl --output results/tables/synthetic_most_popular.json
```

The synthetic integration suite exercises load → validate → sessionize → global time split → YAML factory → fit → top-10 predictions → HR/NDCG and result serialization for all three baselines. If PyTorch is installed, it also executes one-epoch CPU integration runs for GRU, LSTM and Transformer.

The checked-in synthetic baseline table and plots can be regenerated from this fixture with the exact command below. These are reproducibility/smoke results only, not observed RetailRocket measurements:

```bash
python scripts/run_experiments.py \
  --configs configs/most_popular.yaml configs/item_knn.yaml configs/session_knn.yaml \
  --data data/processed/synthetic_sessions.jsonl --seeds 42 43 44
python scripts/generate_results.py
```

Dataset summaries can be generated after preparation. RetailRocket prepared sessions retain `visitor_id`; the loader logs row counts by source event type, retained views, unique visitors, invalid rows, and duplicate views. The statistics JSON reports sequence/session count, interaction count, unique visitors/items, timestamp bounds, and sequence-length distribution. MovieLens reports unique users and movies without converting ratings into clicks.

```bash
python scripts/dataset_statistics.py --dataset retailrocket --data data/processed/retailrocket_sessions.jsonl --output results/tables/retailrocket_statistics.json
python scripts/dataset_statistics.py --dataset movielens-1m --data data/processed/movielens_histories.jsonl --output results/tables/movielens_statistics.json
```

Run `python scripts/audit_submission_readiness.py` to record the files, optional packages, run provenance and machine resources available on the current host. The 3-page evidence-scoped report is generated from the saved summary and SVG plots with `python scripts/render_final_report.py` (requires the system `ps2pdf` utility from Ghostscript). It does not generate or infer missing measurements.

Strict-time configs use a global chronological **70% train / 10% validation / 20% test** cut. Both time-based protocols keep model fitting inside the training partition; validation/test prefixes may include earlier clicks from that same session/history as online context. Leave-last-out reports validation metrics as unavailable.

## Train each recommender

Prepare the RetailRocket data first, then run these commands. Each config uses the same strict-time protocol, k=10 and seeds `[42, 43, 44]` by default.

```bash
python scripts/train.py --config configs/most_popular.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/item_knn.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/session_knn.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/gru.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/lstm.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/transformer.yaml --data data/processed/retailrocket_sessions.jsonl
```

Each command trains and evaluates one configured seed and saves its metrics JSON. For a comparable three-seed table across all six models:

```bash
python scripts/run_experiments.py --data data/processed/retailrocket_sessions.jsonl
python scripts/generate_results.py
```

The runner requires exactly three distinct seeds, reads the common seed list from YAML unless `--seeds` is passed, stores per-run configs/checkpoints/results under `results/logs/runs/`, and writes all raw seed metrics to `results/logs/seed_metrics.jsonl`. Aggregation writes means and standard deviations to `results/tables/summary.json`; it writes PNG plots when Matplotlib is installed and SVG plots otherwise. The run is stopped at the configured wall-time budget between batches. Training time excludes data loading/splitting. Inference timing warms up and measures only recommendation calls; CUDA calls are synchronized. RSS is process-wide and includes loaded data, not isolated model memory.

To produce the helper outputs for assignment questions 1–4, 6 and 7, run the experiment orchestrator (it trains each selected config for both protocols and all three seeds):

```bash
python scripts/run_assignment_experiments.py --data data/processed/retailrocket_sessions.jsonl
python scripts/plot_assignment_experiments.py --input results/tables/assignment_experiments.json
```

To reproduce the checked-in baseline-only synthetic probes without requiring PyTorch, use:

```bash
python scripts/run_assignment_experiments.py \
  --data data/processed/synthetic_sessions.jsonl \
  --configs configs/most_popular.yaml configs/item_knn.yaml configs/session_knn.yaml
python scripts/plot_assignment_experiments.py --input results/tables/assignment_experiments.json
```

It records baseline/neural metrics, buckets by each session's original full length, shuffled-session top-k overlap, cold-start catalog membership, protocol comparisons, and—when a GRU run is available—the five nearest output-vector neighbors for up to five known items. Use `--configs` to limit the run on a constrained machine; such a run is not a complete six-model comparison.

### Scoring and item-vector configurations

These examples change only the YAML path:

```bash
python scripts/train.py --config configs/gru_hnsw.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/gru_tied.yaml --data data/processed/retailrocket_sessions.jsonl
python scripts/train.py --config configs/gru_cooccurrence.yaml --data data/processed/retailrocket_sessions.jsonl
```

`gru_hnsw.yaml` selects approximate inner-product search; `gru_tied.yaml` shares the input/output item table; `gru_cooccurrence.yaml` uses Spark pair counts and fixed co-occurrence vectors. These runs require the corresponding optional dependencies. HNSW has not been benchmarked here.

## Scoring benchmark and experiment helpers

The following explicit command creates random synthetic item vectors and measures exact/HNSW retrieval for catalogs up to one million rows. One million 64-D float32 vectors require about 256 MB before index/workspace overhead; ensure adequate RAM. This tests scoring cost only and does not create observed products.

```bash
python scripts/benchmark_scoring.py --sizes 1000 10000 100000 1000000 --dimension 64 --queries 100 --k 10 --output results/tables/scoring_scale_synthetic.json
```

The script records HNSW build time, exact-versus-HNSW recall@k at several `ef_search` settings, warm single-query latency and process RSS. It does not assert a 20 ms target. For GRU output-vector neighbors, use `model.inner.model.item_vectors` with the external IDs in `model.encoder.index_to_item` and `nearest_item_neighbors` in `src/evaluation/experiments.py`. The same module provides session-length buckets, shuffled-click comparisons and cold-start capability helpers. Cold-start interaction-only models cannot infer a new item's relevance; report that limitation separately. Category-colored item maps require validated product-category metadata, which RetailRocket click events alone do not provide.

The validated RetailRocket metadata loader and PCA map command are available once the source metadata and required numerical/plotting dependencies are present:

```bash
python scripts/generate_embedding_map.py --config configs/gru.yaml \
  --data data/processed/retailrocket_sessions.jsonl \
  --properties data/raw/retailrocket/item_properties_part1.csv data/raw/retailrocket/item_properties_part2.csv \
  --category-tree data/raw/retailrocket/category_tree.csv \
  --output results/plots/retailrocket_item_embeddings_by_category.png
```

The metadata join selects the latest `categoryid` at or before the global training cutoff and maps it to a validated root category. No category map is included unless this command has actual trained embeddings and validated metadata.

After reviewing the generated outputs, create an archive that excludes `.venv/`, checkpoints and raw datasets but includes source, configs, tests, the final report and available result tables/plots:

```bash
python scripts/create_submission_zip.py --output Project5_submission.zip
```

## Tests

```bash
python -m unittest discover -s tests -v
python -m pytest -q
```

Tests cover 30-minute session boundaries, strict chronological splitting, MovieLens interaction labels, item ID mapping, top-k/seen filtering, metrics, YAML recommender selection, baseline end-to-end runs and scoring. Tests for PyTorch, NumPy and HNSW skip if their packages are unavailable; install requirements in the virtual environment to execute them. Spark integration requires a Java runtime and PySpark.

## Known limits

- **Current observed-data status (2026-12-14):** neither source dataset is present under `data/raw/`; KaggleHub credentials are available, but its API request and the GroupLens host fail DNS resolution. `results/tables/submission_readiness.json` records the environment and run provenance. The existing 18 assignment runs comprise only three baselines on `synthetic_click_fixture` (6 runs per model across two protocols and three seeds); there are zero observed-data runs and no GRU/LSTM/Transformer runs. Do not describe those outputs as real-data comparisons.
- MovieLens 1M has not been obtained, prepared, or evaluated in this environment.
- No real RetailRocket/MovieLens data or full-data performance results are bundled.
- The runtime has a Python 3.11 venv, but the package index could not be reached; PyTorch, PySpark, NumPy, SciPy, scikit-learn, Matplotlib and hnswlib remain unavailable. Neural, Spark and approximate retrieval paths are implemented, but runtime tests remain pending.
- No RetailRocket or MovieLens archive is present. The available 30-session / 12-item smoke dataset is explicitly synthetic; its metrics are code-path checks only and are not assignment findings.
- Spark co-occurrence counts are distributed, but vectors are factorized on the driver after collecting pairs. This is unsuitable for very large pair tables without distributed factorization.
- The experiment orchestrator runs questions 1–4, 6 and 7 on supplied data; only questions 1–3, 6 and 7 were exercised here using three baselines and synthetic input. Question 4 requires PyTorch/GRU. Question 5's benchmark requires NumPy/hnswlib and target hardware. Category map and report still require real metadata and measurements.
- The one-million item benchmark and sub-20 ms target have not been measured. Do not present synthetic smoke values as assignment findings.
