# What Will They Click Next? — RetailRocket sample pilot

This repository contains the Project 5 recommendation pipeline and a **measured, limited RetailRocket pilot**. It is not a full-scale completion of every assignment requirement.

## What was actually run

- A prepared RetailRocket JSONL sample of 20,000 sessions, 30,561 interactions and 19,649 distinct observed items.
- Strict-time split: 70% train / 10% validation / 20% test; training catalog size 14,381.
- Six recommenders: Most Popular, Item-kNN, Session-kNN, GRU, LSTM and Transformer.
- Three seeds (42, 43, 44); same fixed 200 eligible test queries per seed.
- Neural models: one CPU epoch, 32-dimensional embeddings, batch size 128, whole-session input.
- HR@10, NDCG@10, training time and recommendation latency.
- Additional sample-level session-length, shuffle, GRU-neighbour and leave-last-out analyses.
- Exact brute-force scoring benchmark for one million synthetic 64-dimensional vectors.

The measured comparison is in `results/tables/retailrocket_sample_pilot_summary.csv` and the per-seed source records are `retailrocket_sample_pilot_seed42.json`, `seed43.json`, and `seed44.json`.

## Main pilot result

Item-kNN achieved the highest sample HR@10 and NDCG@10. The three neural models recorded zero hits on the fixed 200-query slice after one CPU epoch. These values are pilot evidence only; they must not be described as full RetailRocket results or as evidence that neural recommenders generally fail.

## Reproduce the pilot

Run from the repository root. The prepared sample is included at `data/processed/retailrocket_sample_20000.jsonl`.

```bash
python scripts/run_retailrocket_sample_pilot.py --seed 42
python scripts/run_retailrocket_sample_pilot.py --seed 43
python scripts/run_retailrocket_sample_pilot.py --seed 44
python scripts/aggregate_retailrocket_sample_pilot.py
python scripts/analyze_retailrocket_sample.py --model most_popular
python scripts/analyze_retailrocket_sample.py --model item_knn
python scripts/analyze_retailrocket_sample.py --model session_knn
python scripts/analyze_retailrocket_sample.py --model gru
python scripts/analyze_retailrocket_sample.py --model lstm
python scripts/analyze_retailrocket_sample.py --model transformer
python scripts/aggregate_retailrocket_q2_q3.py
python scripts/evaluate_leave_last_out_sample.py
python scripts/extract_gru_neighbours.py
python scripts/plot_gru_embedding_clusters.py
python scripts/benchmark_exact_1m.py
python scripts/build_pilot_report.py
```

To regenerate the prepared sessions from the original RetailRocket source, obtain `events.csv` separately and run:

```bash
python scripts/prepare_data.py --dataset retailrocket --input data/raw/events.csv --output data/processed/retailrocket_sessions.jsonl
python scripts/create_retailrocket_sample.py --input data/processed/retailrocket_sessions.jsonl --output data/processed/retailrocket_sample_20000.jsonl --limit 20000
```

The full raw CSV is intentionally not bundled; the prepared pilot sample is included to keep the submission compact.

## Important limitations still open

1. The 20,000-session sample is not the full prepared RetailRocket dataset.
2. Neural models were trained for one CPU epoch, not the requested GPU budget.
3. Evaluation uses a fixed 200-query slice per seed, so uncertainty and generalization are limited.
4. `hnswlib` could not be installed in the runtime because package-host DNS resolution failed. HNSW recall/build/latency are therefore not measured. Exact 1M-vector brute-force scoring averaged 34.18 ms on this CPU and missed the 20 ms target.
5. RetailRocket item-property/category-tree files were unavailable. The included GRU PCA plot is coloured by unsupervised K-means cluster, **not product category**.
6. MovieLens 1M is not included or evaluated.
7. No interaction-only recommender can rank a brand-new item without an added content/metadata or exploration path.

See `FINAL_REPORT.md` and `RESULTS_STATUS.md` for the evidence-scoped discussion. Do not report missing experiments as completed.

## Automated tests

`python -m unittest discover -s tests -v` completed with **35 tests run: 33 passed, 2 skipped**. The two skips require optional HNSW dependencies that were unavailable.
