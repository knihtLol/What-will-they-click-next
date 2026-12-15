# What Will They Click Next? — RetailRocket Sample Pilot

This repository contains the Project 5 next-item recommendation pipeline and a **measured, limited RetailRocket pilot**. It is not a full-scale completion of every assignment requirement.

## 1. Dataset and experimental setup

| Metric | Value |
|---|---:|
| Sample sessions | 20,000 |
| Total interactions | 30,561 |
| Distinct observed items | 19,649 |
| Training catalogue size | 14,381 |
| Training split | 70% |
| Validation split | 10% |
| Test split | 20% |
| Random seeds | 42, 43, 44 |
| Eligible test queries per seed | 200 |
| Neural training epochs | 1 |
| Neural embedding dimension | 32 |
| Neural batch size | 128 |
| Neural training device | CPU |

RetailRocket sessions were generated using a 30-minute inactivity threshold. The evaluation uses a strict-time split to reduce future-to-past leakage.

## 2. Recommenders evaluated

Six recommendation algorithms were evaluated:

1. Most Popular
2. Item-kNN
3. Session-kNN
4. GRU
5. LSTM
6. Transformer

All six models were evaluated on the same fixed 200 eligible test queries per seed.

## 3. Main results

The following table reports the measured sample-pilot results averaged across the three seeds.

| Recommender | HR@10 | NDCG@10 | Training time (s) | Latency (ms) |
|---|---:|---:|---:|---:|
| Most Popular | 0.010 | 0.0057 | 0.273 | 0.408 |
| Item-kNN | **0.030** | **0.0193** | 0.154 | 1.022 |
| Session-kNN | 0.025 | 0.0154 | **0.028** | 1.698 |
| GRU | 0.000 | 0.0000 | 5.376 | 2.523 |
| LSTM | 0.000 | 0.0000 | 3.582 | 10.463 |
| Transformer | 0.000 | 0.0000 | 6.158 | 9.268 |

**Interpretation:**

- Item-kNN achieved the highest HR@10 (0.030) and NDCG@10 (0.0193).
- Session-kNN had the shortest training time (approximately 0.028 seconds).
- Most Popular had the lowest recommendation latency (approximately 0.408 ms).
- The three neural models recorded zero hits on the fixed 200-query test slice after one CPU epoch.

The neural results should not be interpreted as evidence that neural recommenders generally perform poorly. The models received only one training epoch and were evaluated on a limited query sample.

## 4. Additional experiments

### Exact brute-force benchmark

An exact scoring benchmark was conducted using one million synthetic 64-dimensional vectors.

| Metric | Result |
|---|---:|
| Number of vectors | 1,000,000 |
| Vector dimension | 64 |
| Vector matrix size | 244.14 MiB |
| Mean latency | 34.18 ms |
| Target latency | 20 ms |

The benchmark used synthetic vectors rather than a real product catalogue. HNSW was not benchmarked because the optional dependency could not be installed in the runtime.

### Additional analyses

The repository also contains scripts for:

- Session-length analysis
- Shuffle analysis
- GRU nearest-neighbour inspection
- Leave-last-out evaluation
- Embedding visualization
- Q2/Q3 exploratory analyses

The GRU PCA visualization is coloured by unsupervised K-means clusters, not actual product categories.

## 5. Reproducing the pilot

Run the following commands individually from the repository root:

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

The prepared sample is expected at:

```text
data/processed/retailrocket_sample_20000.jsonl
```

To regenerate the sample from the original RetailRocket source:

```bash
python scripts/prepare_data.py \
  --dataset retailrocket \
  --input data/raw/events.csv \
  --output data/processed/retailrocket_sessions.jsonl

python scripts/create_retailrocket_sample.py \
  --input data/processed/retailrocket_sessions.jsonl \
  --output data/processed/retailrocket_sample_20000.jsonl \
  --limit 20000
```

The original `events.csv` is not bundled.

## 6. Results and output files

| File | Description |
|---|---|
| `results/tables/retailrocket_sample_pilot_summary.csv` | Aggregated six-model results |
| `results/tables/retailrocket_sample_pilot_seed42.json` | Seed 42 results |
| `results/tables/retailrocket_sample_pilot_seed43.json` | Seed 43 results |
| `results/tables/retailrocket_sample_pilot_seed44.json` | Seed 44 results |
| `results/` | Generated plots and experiment outputs |
| `FINAL_REPORT.md` | Evidence-scoped project report |

## 7. Automated tests

The reported test run completed with:

| Test status | Count |
|---|---:|
| Total tests | 35 |
| Passed | 33 |
| Skipped | 2 |

The two skipped tests require optional HNSW dependencies that were unavailable in the runtime.

Run the tests using:

```bash
python -m unittest discover -s tests -v
```

## 8. Limitations and remaining work

1. The 20,000-session sample is not the full prepared RetailRocket dataset.
2. Neural models were trained for only one CPU epoch, not the requested GPU training budget.
3. Evaluation uses a fixed 200-query slice per seed, limiting generalization.
4. HNSW recall, build time, memory and latency have not been measured.
5. RetailRocket item-property and category-tree files were unavailable. A true category-coloured embedding map is therefore still missing.
6. MovieLens 1M has not been included or evaluated.
7. Interaction-only recommenders cannot rank brand-new items without additional content metadata or an exploration mechanism.

## 9. Conclusion

The sample pilot shows that Item-kNN achieved the strongest ranking performance among the six evaluated models under the tested conditions. Session-kNN was fastest to train, while Most Popular provided the lowest recommendation latency.

These findings are limited to the 20,000-session RetailRocket sample and the restricted evaluation protocol. Full RetailRocket experiments, MovieLens evaluation, longer neural training, HNSW benchmarking and a real category-coloured embedding map remain necessary before claiming complete assignment coverage.