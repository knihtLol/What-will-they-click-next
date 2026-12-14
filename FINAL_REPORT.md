# Project 5 — What Will They Click Next?

**Execution status report — 14 December 2026**

**Evidence scope:** synthetic integration fixture only; no RetailRocket or MovieLens results are available in this environment.

## Objective and implementation

The assignment compares next-item recommendation using Most Popular, item-kNN, session-kNN, GRU, LSTM and Transformer recommenders. The repository contains a configuration-driven pipeline with data preparation, sessionization, temporal splitting, ID mapping, ranking metrics, training/evaluation runners, exact and approximate scorer interfaces, vector strategies, tests and experiment scripts. Configuration files select model, input policy, scoring/vector method, training parameters, seed, device and evaluation protocol.

RetailRocket preprocessing retains `view` events, validates identifiers/timestamps, drops exact duplicate views and groups each visitor's events in timestamp order with a new session after a 30-minute inactivity gap. MovieLens preprocessing creates ordered user rating histories and preserves `interaction_type: rating`; ratings are not treated as clicks. These paths have code and small synthetic/unit-test coverage, but they have not been run over the source datasets here.

## Data and execution conditions

No raw data files were present under `data/raw/`. KaggleHub is installed and credentials are available, but the RetailRocket download request failed because DNS could not resolve `api.kaggle.com`. The official GroupLens host also failed DNS resolution. No mirror or synthetic replacement was presented as observed data. Dataset counts for RetailRocket and MovieLens are therefore **not available**.

The execution environment is Python 3.11.17, 14 logical CPU cores, approximately 14.6 GiB RAM and no visible NVIDIA GPU. PyYAML and KaggleHub are importable; NumPy, pandas, PyTorch, PySpark, hnswlib, SciPy, scikit-learn and Matplotlib are not installed in the project venv. Dependency installation is blocked by package-index DNS. As a result, neural, Spark and HNSW experiments could not run.

The only result fixture contains 30 synthetic sessions, 120 interactions and 12 synthetic item IDs; all sequences have length four. Eighteen assignment-run records cover Most Popular, item-kNN and session-kNN, each with seeds 42/43/44 under strict-time and leave-last-out protocols. No run is an observed-data result.

## Synthetic smoke-test results

The following strict-time values are copied from the generated three-seed aggregate table. They validate pipeline execution only. This tiny fixture is not representative and provides no evidence about RetailRocket performance or production-scale latency.

| Recommender | HR@10 mean ± SD | NDCG@10 mean ± SD | Fit seconds mean | Inference ms mean | Process RSS MB mean |
|---|---:|---:|---:|---:|---:|
| Most Popular | 0.960 ± 0.000 | 0.658 ± 0.000 | 0.000154 | 0.00859 | 21.05 |
| Item-kNN | 0.960 ± 0.000 | 0.826 ± 0.000 | 0.000402 | 0.01914 | 20.98 |
| Session-kNN | 0.960 ± 0.000 | 0.871 ± 0.000 | 0.000232 | 0.04276 | 21.02 |
| GRU | Not run | Not run | Not run | Not run | Not run |
| LSTM | Not run | Not run | Not run | Not run | Not run |
| Transformer | Not run | Not run | Not run | Not run | Not run |

The catalog has only 12 items and top-10 covers most of it, so HR@10 is especially uninformative. The process RSS includes interpreter and data overhead. These timing values do not test the assignment's 1-million-item / 20 ms criterion.

## Seven assignment questions

1. **Neural versus traditional:** unanswered on evidence. GRU, LSTM and Transformer were not executed because PyTorch is absent; no observed dataset is available.
2. **Session length:** the synthetic fixture has only length-four sessions, so it cannot identify a length at which sequence models begin to help.
3. **Shuffled sessions:** a synthetic shuffle probe and plot exist, but do not support a conclusion about real click-order sensitivity.
4. **GRU output neighbours:** not run; there is no trained GRU checkpoint or PyTorch runtime.
5. **Catalog up to one million / HNSW:** not run; NumPy and hnswlib are absent. Recall, build cost, latency and memory at scale are unknown.
6. **Cold start:** the interaction-only pipeline has no learned relevance signal for an item absent from training. The synthetic capability probe is not an observed-data experiment; content features are not assumed.
7. **Evaluation protocol:** both protocols have synthetic baseline runs, but there is no valid observed-data ranking comparison. Protocol conclusions remain open.

## Interpretation, scalability and limitations

The implementation separates the recommender, session input, item scoring and item-vector configuration. Baselines are exercised end to end. Neural architectures and scorer/vector alternatives exist in source/configuration but still need runtime validation. Category-coloured embedding visualization is blocked: no validated product-category metadata join or trained vectors are available. HNSW/exact recall-speed trade-offs and the sub-20 ms target remain unmeasured. No claim is made that either target is met.

**Conclusion:** this repository is a reproducible implementation scaffold with passing baseline/synthetic checks, not a complete empirical submission. The real-data comparison, neural results, HNSW scale study and evidence-based answers require accessible dataset archives and installable dependencies. Synthetic output must remain visibly separated from those findings.

## Reproduction and validation

From the repository root, activate the Python 3.11 environment, install the declared dependencies, obtain dataset files as described in `README.md`, and run:

```bash
python scripts/prepare_data.py --dataset retailrocket --input data/raw/retailrocket/events.csv --output data/processed/retailrocket_sessions.jsonl
python scripts/run_experiments.py --data data/processed/retailrocket_sessions.jsonl
python scripts/generate_results.py
python scripts/run_assignment_experiments.py --data data/processed/retailrocket_sessions.jsonl
python scripts/plot_assignment_experiments.py --input results/tables/assignment_experiments.json
python -m unittest discover -s tests -v
```

On the current environment, compile validation passes and the test suite reports 22 tests: 15 pass, 7 skip for unavailable PyTorch/NumPy/hnswlib dependencies. See `IMPLEMENTATION_STATUS.md` for the requirement-by-requirement matrix and `results/tables/submission_readiness.json` for the machine-readable environment/provenance audit.
