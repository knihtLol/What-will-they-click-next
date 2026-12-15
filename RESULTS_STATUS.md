# Project 5 — evidence and completion status

## Completed in this package

- RetailRocket session preparation and deterministic 20k-session sample.
- All six recommenders trained/fitted and evaluated on a fixed 200-query strict-time pilot, three seeds.
- HR@10, NDCG@10, fit time and latency reported as mean ± sample standard deviation.
- Exploratory session-length and shuffled-prefix analyses (seed 42).
- GRU output-vector nearest-neighbour list and PCA projection coloured by K-means clusters.
- One-seed leave-last-out comparison on 200 queries.
- Exact brute-force 1M-vector synthetic benchmark.
- Four-page report and reproducible scripts.

## Not completed / not claimed

- Full-data RetailRocket model comparison over all test queries.
- Longer neural training or GPU-budget experiments.
- HNSW 1M benchmark, recall trade-off, index build time or speed-up (`hnswlib` unavailable).
- True category-coloured embedding map (item metadata/category tree unavailable).
- MovieLens 1M preparation/evaluation.
- Full-scale conclusions about 1M-product serving latency.

## Pilot data and settings

20,000 sessions; 30,561 interactions; 19,649 distinct observed items; 14,381 items in training catalog; strict-time 70/10/20 split; seeds 42/43/44; 200 fixed held-out queries per seed. Neural models: one CPU epoch, 32-dimensional embeddings, batch 128, whole-session input.

## Scale test

Exact brute force over 1,000,000 synthetic vectors × 64 dimensions: mean 34.18 ms, median 27.42 ms, p95 48.46 ms, vector matrix 244.14 MiB. This is an exact-scorer CPU benchmark only. HNSW was not available.

## Code verification

Automated tests: 35 run, 33 passed, 2 skipped because `hnswlib` is unavailable.
