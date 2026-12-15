# Project 5 — What Will They Click Next?

**Evidence-scoped final report | 15 December 2026**

> **Scope warning.** This report adds a measured RetailRocket pilot, not a full-dataset completion. The pilot uses a deterministic 20,000-session sample, three seeds, one CPU epoch for neural models, and the same 200 held-out queries per seed. Results must not be presented as full RetailRocket or GPU-scale findings.

## 1. Data and method

- Source: local RetailRocket `events.csv`; view events were sessionized using the project 30-minute inactivity rule.
- Prepared dataset observed: 831,966 sessions in the generated file. A deterministic every-41st-record sample produced 20,000 sessions, 30,561 interactions and 19,649 distinct items overall.
- The strict-time pilot used a 70% train / 10% validation / 20% test chronological split. The training catalog contained 14,381 items. The reported comparison evaluates the same first 200 eligible held-out queries per seed.
- Seeds: 42, 43, 44. Most Popular, Item-kNN, Session-kNN, GRU, LSTM and Transformer were fitted on the same training split. Neural models used one CPU epoch, 32-dimensional embeddings, batch size 128 and whole-session input.
- Latency is mean per-query recommendation time over the 200-query evaluation set on this CPU runtime; it is not a production or GPU latency measurement.

## 2. Model comparison — RetailRocket sample pilot

| Model | HR@10 mean ± SD | NDCG@10 mean ± SD | Fit seconds mean ± SD | Latency ms mean ± SD |
|---|---:|---:|---:|---:|
| Most Popular | 0.010 ± 0.000 | 0.0057 ± 0.0000 | 0.273 ± 0.028 | 0.408 ± 0.078 |
| Item-kNN | 0.030 ± 0.000 | 0.0193 ± 0.0000 | 0.154 ± 0.071 | 1.022 ± 0.191 |
| Session-kNN | 0.025 ± 0.000 | 0.0154 ± 0.0000 | 0.028 ± 0.008 | 1.698 ± 0.469 |
| GRU | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 5.376 ± 2.111 | 2.523 ± 0.340 |
| LSTM | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3.582 ± 0.521 | 10.463 ± 0.983 |
| Transformer | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 6.158 ± 1.012 | 9.268 ± 4.218 |

**Interpretation.** On this pilot sample, Item-kNN has the highest measured HR@10 and NDCG@10. All three one-epoch neural models scored zero on the fixed 200-query slice. This is not evidence that neural recommenders generally fail; it indicates that this small one-epoch CPU pilot did not learn useful rankings under the selected setup. The pilot’s HR/NDCG standard deviations are zero because the fixed test queries and baseline ranking outcomes are unchanged across seeds; neural predictions also remained zero-hit.

## 3. Session length and click-order sensitivity

Q2 uses a deterministic random sample of up to 100 eligible test queries per original session-length bucket. Bucket query counts in the sample test partition were 100, 100, 100, 72 and 72 for lengths 1, 2–5, 6–10, 11–20 and >20 respectively.

| Model | 1 | 2–5 | 6–10 | 11–20 | >20 |
|---|---:|---:|---:|---:|---:|
| Most Popular | 0.006 | 0.000 | 0.000 | 0.000 | 0.009 |
| Item-kNN | 0.006 | 0.014 | 0.025 | 0.026 | 0.000 |
| Session-kNN | 0.006 | 0.016 | 0.019 | 0.048 | 0.000 |
| GRU | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LSTM | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Transformer | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The similarity baselines show their strongest sampled NDCG in the 11–20 bucket, while all three neural models are near zero in this one-epoch pilot. The bucket samples are small and should be treated as exploratory, not a reliable crossover estimate.

**Q3 — shuffled prefixes (200 held-out queries, seed 42):**
| Model | HR@10 | NDCG@10 |
|---|---:|---:|
| Most Popular | 0.010 | 0.0057 |
| Item-kNN | 0.030 | 0.0193 |
| Session-kNN | 0.025 | 0.0154 |
| GRU | 0.000 | 0.0000 |
| LSTM | 0.000 | 0.0000 |
| Transformer | 0.000 | 0.0000 |

Shuffling had no measurable effect on popularity, item-kNN or session-kNN in this sample; the neural models remained at zero HR/NDCG before and after shuffling. The baseline behavior is consistent with their order-insensitive implementation, while the neural result is inconclusive because the pilot models did not achieve hits.

## 4. GRU nearest neighbours (Q4)

The following are cosine-nearest neighbours from the trained GRU output-vector checkpoint (seed 42; 64-dimensional checkpoint trained on the 20k-session RetailRocket sample). Product metadata is not included, so semantic labels cannot be assigned.

| Query item ID | 5 nearest item IDs (cosine similarity) |
|---:|---|
| 309778 | 240705 (0.448), 366186 (0.431), 379002 (0.422), 71836 (0.419), 29529 (0.415) |
| 187946 | 228941 (0.504), 313698 (0.498), 10533 (0.489), 105815 (0.481), 27845 (0.481) |
| 5411 | 160563 (0.444), 240470 (0.438), 18287 (0.384), 430868 (0.355), 135289 (0.352) |
| 219512 | 405059 (0.511), 264662 (0.459), 443030 (0.435), 440608 (0.426), 305016 (0.423) |
| 335975 | 122449 (0.451), 144933 (0.423), 10052 (0.421), 64202 (0.411), 378045 (0.404) |

This is an actual model-space neighbour list, but without product metadata it cannot establish whether the neighbours are semantically similar products.

## 5. Scale and cold start (Q5–Q6)

**Q5 — 1M-item exact scoring:** a synthetic random-vector benchmark with 1,000,000 vectors × 64 dimensions measured exact brute-force top-10 retrieval at mean 33.10 ms, median 26.81 ms and p95 46.91 ms over 30 single-query runs. The vector matrix occupied 244.14 MiB. This CPU result exceeds the 20 ms target. HNSW could not be installed because package-host DNS was unavailable; therefore HNSW recall, build time and speed-up remain unmeasured. This benchmark tests the exact scorer only, not learned RetailRocket embeddings.

**Q6 — brand-new item:** none of the six recommenders can recommend a genuinely unseen item in the current interaction-only design. Popularity has no count; item/session-kNN have no co-occurrence/session evidence; GRU/LSTM/Transformer have no learned output vector. A metadata/content encoder or an explicit exploration mechanism is required.

## 6. Evaluation protocol (Q7)

One-seed comparison on 200 queries per protocol (same 20k-session sample):

| Model | Strict-time NDCG@10 | Leave-last-out NDCG@10 |
|---|---:|---:|
| Most Popular | 0.0057 | 0.0049 |
| Item-kNN | 0.0193 | 0.0078 |
| Session-kNN | 0.0154 | 0.0111 |
| GRU | 0.0000 | 0.0000 |
| LSTM | 0.0000 | 0.0000 |
| Transformer | 0.0000 | 0.0000 |

The protocol changes NDCG values and the relative ranking among the non-neural baselines. This is a pilot observation only: one seed and 200 queries per protocol.

## 7. Embedding visualization and remaining gaps

The archive includes a PCA projection of the trained GRU output embeddings, coloured by unsupervised K-means cluster. It is a real learned-embedding visualization, but it is **not category-coloured**. The RetailRocket item-property/category-tree files were not present, so a valid category-coloured map cannot be generated from this archive.

MovieLens 1M is also absent. The full 831,966-session prepared dataset was not used for model evaluation; the pilot used the 20,000-session sample. The full six-model comparison over all held-out queries, longer training budgets, GPU training, HNSW 1M-item recall/speed, and category metadata map remain outstanding.

## 8. Reproduction

```bash
python scripts/prepare_data.py --dataset retailrocket --input data/raw/events.csv --output data/processed/retailrocket_sessions.jsonl
python scripts/run_retailrocket_sample_pilot.py --seed 42
python scripts/run_retailrocket_sample_pilot.py --seed 43
python scripts/run_retailrocket_sample_pilot.py --seed 44
```

The submitted archive retains the prepared 20k-session sample and the exact per-seed JSON outputs. The full raw CSV is excluded to keep the package compact; users must obtain the RetailRocket source file separately to regenerate the sample.

**Conclusion.** The project now demonstrates a working six-model CPU pilot on actual RetailRocket interactions, plus sample-level sequence, neighbour, protocol and exact-scaling analyses. It is a substantial improvement over the synthetic-only package, but it is not a completed response to every full-scale assignment requirement.