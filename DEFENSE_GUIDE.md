# 10-minute defense guide — RetailRocket sample pilot

## Opening (45 seconds)
We built a modular next-item recommendation pipeline comparing popularity, item-kNN, session-kNN, GRU, LSTM and Transformer. The available deliverable is a measured pilot on a deterministic 20,000-session sample of actual RetailRocket interactions, not a full-catalog completion.

## Data and fair comparison (1 minute)
- 20,000 sessions, 30,561 clicks, 19,649 distinct observed items.
- Strict chronological split: 70% train, 10% validation, 20% test.
- Training catalog: 14,381 items.
- Three seeds: 42, 43, 44.
- Same fixed 200 eligible held-out queries per seed.
- Neural variants: one CPU epoch, 32-dimensional embeddings, batch 128, whole-session input.

## Main results (2 minutes)
Show `results/tables/retailrocket_sample_pilot_summary.csv` and `results/plots/retailrocket_sample_ndcg.png`.
- Item-kNN is strongest on this small pilot query slice.
- All three one-epoch neural models had zero hits on the 200-query slice.
- Do not claim the neural architectures are inherently worse; training budget and sample/evaluation size are severe limits.

## Research questions (3 minutes)
- Q2: `retailrocket_sample_q2_q3_seed42.json` contains NDCG by five session-length buckets. It is exploratory, with at most 100 sampled queries per bucket.
- Q3: same file contains shuffled-prefix results on 200 queries.
- Q4: `gru_nearest_neighbours_seed42.json` lists five cosine neighbours for five known items from a trained GRU output space. No product metadata was available to interpret the IDs.
- Q5: exact brute force on one million synthetic 64-D vectors averaged 34.18 ms and missed 20 ms. HNSW could not be installed; do not claim HNSW results.
- Q6: none of the interaction-only models can recommend an unseen item without a content/metadata or exploration path.
- Q7: `retailrocket_sample_leave_last_out_seed42.json` compares leave-last-out with strict-time pilot metrics. It is one seed and 200 queries per protocol.

## Visualisation
`results/plots/gru_output_embeddings_pca_kmeans.png` is a PCA projection of trained GRU output embeddings. Colours are unsupervised K-means clusters, not product categories. Category files were unavailable.

## Honest limitations (say this clearly)
The full RetailRocket dataset was not evaluated; neural models ran one CPU epoch; MovieLens 1M, category metadata and HNSW were unavailable; the 1M test used synthetic vectors and exact scoring only. The package is a reproducible pilot, not a complete full-scale benchmark.

## Live component swap
Open a config and change one field, e.g. `recommender.type: gru` to `lstm`, or `session_input.type: whole_session` to `last_5`. For a quick pilot run, execute `python scripts/run_retailrocket_sample_pilot.py --seed 42`.
