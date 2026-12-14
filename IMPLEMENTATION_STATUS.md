# Project 5 implementation and deadline audit

Audit date: 2026-12-14. Compared all eight pages of the assignment PDF with files under `src/`, `configs/`, `scripts/`, `tests/`, plus `README.md` and `requirements.txt`.

## Latest observed-data and results audit

- The raw data directory contains no dataset files. A new executable audit is available as `python scripts/audit_submission_readiness.py`; its captured output is `results/tables/submission_readiness.json`.
- KaggleHub is installed and credentials are detectable, but its RetailRocket request failed because DNS could not resolve `api.kaggle.com`; GroupLens download DNS also fails. MovieLens can be obtained from the [GroupLens MovieLens 1M page](https://grouplens.org/datasets/movielens/1m/); RetailRocket acquisition is through [Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), subject to Kaggle's account and terms. No mirror was substituted.
- Existing assignment output contains 18 synthetic-only runs: Most Popular, Item-kNN, Session-kNN; each has three seeds under both protocols. There are zero observed-data runs and zero neural runs. Existing synthetic logs and plots are preserved and must not be presented as dataset findings.
- MovieLens, RetailRocket, and neural results cannot be added without the source archives and installable numerical/ML packages. The Python 3.11 venv is present. It has KaggleHub and PyYAML, but not NumPy, pandas, PyTorch, PySpark, HNSW, SciPy, scikit-learn or Matplotlib; requirements installation is still blocked by DNS.
- No dataset counts, neural metrics, 1M catalog measurements or HNSW recall/latency were inferred or generated. The JSON audit is readiness metadata, not an experiment result.
- GitHub synchronization is blocked in this execution: `.git` is mounted read-only (`git add` cannot create `.git/index.lock`), direct `git push` cannot resolve `github.com`, and connected GitHub write APIs return HTTP 403 `Resource not accessible by integration`. The local changes remain uncommitted; no remote history was changed.

## Checklist

| Assignment requirement | Status | Evidence / limitation |
|---|---|---|
| One configuration-driven pipeline for all six recommenders and swappable inputs/scoring/vectors | PARTIALLY COMPLETED | Registry and configs exist; only three baselines executed in this environment. |
| RetailRocket source validation and 30-minute sessionization | PARTIALLY COMPLETED | Python/Spark implementation and unit boundary test; no source events file to validate or count. |
| MovieLens 1M ordered histories | PARTIALLY COMPLETED | Loader and rating-preserving preparation exist; no archive to prepare or evaluate. |
| Most Popular, Item-kNN, Session-kNN | COMPLETED for synthetic integration | Each passes synthetic end-to-end tests; no observed-data runs. |
| GRU, LSTM, Transformer | PARTIALLY COMPLETED | Implemented in source/configs; PyTorch absent, so no smoke training or measured results. |
| Full Softmax, exact dot product, HNSW | PARTIALLY COMPLETED | Implementations/tests exist; dependencies absent, scoring tests skipped and HNSW unbenchmarked. |
| Output, co-occurrence, tied embeddings | PARTIALLY COMPLETED | Config/source support exists; no runtime validation in this environment. |
| HR@10/NDCG@10, time, latency, memory, three-seed aggregation | COMPLETED for synthetic baselines | Preserved results only cover 3 baselines and 12-item synthetic catalog; measurements do not generalize to production. |
| Q1: neural vs. traditional comparison | BLOCKED | Neural runtime unavailable; no real dataset. |
| Q2: session-length analysis | PARTIALLY COMPLETED | Synthetic fixture has only length 4; cannot reveal when sequence learning pays off. |
| Q3: shuffle click order | PARTIALLY COMPLETED | Synthetic probe exists; no observed-data inference. |
| Q4: five GRU output-embedding neighbours | BLOCKED | PyTorch unavailable; no trained GRU checkpoint. |
| Q5: 1M catalog HNSW recall/latency/memory | BLOCKED | NumPy/hnswlib unavailable; no benchmark executed. |
| Q6: cold-start new item | PARTIALLY COMPLETED | Synthetic capability probe exists; no content features or observed-data test. |
| Q7: leave-last-out vs strict-time | PARTIALLY COMPLETED | Both protocols run for three baselines on synthetic data only. |
| Category-coloured item embedding map | BLOCKED | No prepared item vectors or validated product-category join available. |
| Four-page evidence-based report | PARTIALLY COMPLETED | Report states the missing observed evidence and labels synthetic measurements. |
| Reproducible source/tests/archive | COMPLETED for available environment | Compile/unit test pass; optional tests skipped; archive integrity verified. |

### Implemented and exercised locally

- [x] RetailRocket CSV loader, invalid/duplicate reporting, click filtering, 30-minute inactivity sessions.
- [x] Global strict-time train/validation/test split (70/10/20 by default), prior-session query context, leave-last-out split.
- [x] MovieLens rating validation, ordered user histories, and global chronological splitting; ratings remain explicitly labeled.
- [x] Config factory for all six recommender families and the three session-input policies.
- [x] Original ID encoding/decoding and clicked-item exclusion for recommendation outputs.
- [x] Most Popular, item-kNN (binary session cosine), and session-kNN (prefix cosine/next-item votes) trained/evaluated in synthetic integration tests.
- [x] HR@10/NDCG@10, fit time, warm inference latency, process RSS where measurable, three-seed aggregation.
- [x] Synthetic baseline run for questions 1, 2, 3, 6 and 7; generated summary/experiment JSON and labeled SVG plots.
- [x] Synthetic dataset statistics command; no observed-data statistics are claimed.

### Implemented but dependency- or data-blocked

- [~] GRU, LSTM and Transformer with next-item cross-entropy; Transformer includes learned positions and causal/padding masks. Runtime tests skipped without PyTorch.
- [~] Neural scoring supports full softmax, exact dot product and HNSW; item-vector strategies include output, tied input/output, and co-occurrence PPMI/SVD. Runtime tests skipped because PyTorch/NumPy/hnswlib/SciPy/scikit-learn are unavailable.
- [~] Spark RetailRocket/MovieLens preparation, sessionization and co-occurrence counting. PySpark/Java runtime validation unavailable; Spark pair counts are collected for local SVD, which limits scale.
- [~] Questions 1–4, 6 and 7 have an experiment orchestrator; question 5 has a synthetic exact/HNSW benchmark. GRU neighbors and HNSW benchmark were not run here.
- [~] Full data preparation/evaluation commands are present, but no RetailRocket or MovieLens files were found locally and package-index DNS is unavailable.

### Missing measurements/deliverables

- [ ] Real RetailRocket/MovieLens model comparisons and statistics.
- [ ] Runtime validation of all neural architectures, scoring methods, and Spark paths.
- [ ] HNSW/exact recall and latency at large catalog sizes on target hardware; no 20 ms claim.
- [ ] Product-category metadata join and category-colored embedding map.
- [ ] Full seven-question report and interpretations from observed-data measurements.

## Seven-question execution state

| Question | Tooling | Local execution |
|---|---|---|
| 1. Baselines vs. neural | `run_experiments.py`, `run_assignment_experiments.py` | Three baselines only, synthetic fixture; neural unexecuted. |
| 2. Session length | `evaluate_by_session_length`, assignment runner | Baselines, synthetic fixture. |
| 3. Shuffled sessions | `compare_shuffled_recommendations`, assignment runner | Baselines, synthetic fixture. |
| 4. GRU output neighbors | `nearest_item_neighbors`, assignment runner | Not run; no PyTorch. |
| 5. Catalog to 1M / HNSW | `benchmark_scoring.py` with `ef_search` sweep | Not run; no NumPy/hnswlib. |
| 6. Cold-start items | `cold_start_capability`, assignment runner | Baselines, synthetic unknown ID. |
| 7. Leave-last-out vs. strict time | both splitters, assignment runner | Baselines, synthetic fixture. |

The generated `results/tables/*` and `results/plots/*` experiment outputs are explicitly marked `synthetic`; do not use them as RetailRocket findings.

## Configuration wiring

- `recommender.type`: factory selects MP, item/session-kNN, GRU, LSTM or Transformer.
- `session_input.type`: applied to model input; neural training prefixes follow the same policy.
- `scoring.type`: selected by neural inference. Baselines keep their algorithm-specific ranking.
- `embeddings.type` and `.dimension`: select learned output, tied input/output or co-occurrence vectors for neural models; `.engine` selects local or Spark pair counting.
- `evaluation.protocol`, `train_fraction`, `validation_fraction`, `seeds`, `dataset`, training budget and device are read from YAML/runner.

## Environment and validation report

- Python 3.11.17 was found in managed uv storage; `.venv` was created from it. Python 3.12.15 is also present.
- `pip install -r requirements.txt` was attempted once inside `.venv`; it failed at the first NumPy request because DNS could not resolve the configured package index. No dependency retries and no global installations were made.
- No GPU is visible (`nvidia-smi` absent); Docker daemon is inaccessible. No local dataset archives were found.
- `PYTHONPATH=/usr/lib/python3/dist-packages .venv/bin/python -m compileall -q src scripts tests main.py` passed.
- The same Python 3.11 command running unittest ran **22 tests: 15 passed, 7 skipped** (PyTorch, NumPy and hnswlib absent). It used the system's already installed pure-Python PyYAML through `PYTHONPATH`; project dependencies are not installed in `.venv`.
- `pytest` and PySpark are unavailable. No real dataset or GPU experiment was executed.
- Latest check: direct dataset download attempts also failed with DNS resolution errors; `results/tables/submission_readiness.json` records file availability, venv module availability, and experiment counts/provenance.

## Submission blockers

1. Restore package-index/network access and install `requirements.txt` inside `.venv`.
2. Provide RetailRocket (Kaggle terms/account may be required) and MovieLens 1M (GroupLens terms) files under `data/raw/`.
3. Run the neural and scorer tests, then all six models with fixed data/splits and three seeds.
4. Run the Spark paths and the 1M HNSW benchmark; report measured latency/recall/memory.
5. Finish the category map and written analysis from real results. Keep the existing synthetic outputs labeled as smoke tests.

## Final targeted verification pass (2026-12-14)

| Requirement | Status | Files / command / evidence | Remaining limitation |
|---|---|---|---|
| Preserve prior synthetic raw results and clarify their provenance | COMPLETE AND VERIFIED | `results/logs/archive/legacy_prefix_length_bucketing/README.txt`; archived legacy outputs remain intact | Old results are retained only for provenance; use regenerated current tables. |
| Bucket by original session length | COMPLETE AND VERIFIED | `src/evaluation/experiments.py`; runner supplies original lengths; test `test_session_buckets_use_original_session_lengths` | Available fixture has only length-four sessions, so no length trend can be inferred. |
| Correct shuffled top-k overlap for catalogs smaller than k | COMPLETE AND VERIFIED | `src/evaluation/experiments.py`; test `test_shuffled_overlap_handles_short_catalog_rankings` | Synthetic fixture is too small for general ranking conclusions. |
| Reject mixed configured datasets and rating/click semantics | COMPLETE AND VERIFIED | `scripts/run_assignment_experiments.py` `validate_dataset_interactions`; runner validates all selected configs | Not exercised on observed RetailRocket/MovieLens files (absent). |
| GRU neighbors for up to five known query items | IMPLEMENTED BUT NOT EXECUTED | `nearest_neighbors_for_items` and assignment runner; unit test is conditional on NumPy | No PyTorch/NumPy and no trained GRU checkpoint. |
| Validated RetailRocket category metadata join | COMPLETE AND VERIFIED (fixture test) | `src/data/item_metadata.py`; `test_retailrocket_category_metadata_cutoff_and_tree` | Actual category CSV files are absent. |
| Category-colored PCA embedding map | IMPLEMENTED BUT NOT EXECUTED | `src/embeddings/visualization.py`, `scripts/generate_embedding_map.py`; command documented in README and DEFENSE_GUIDE | Requires real trained GRU vectors, RetailRocket metadata, NumPy, scikit-learn, Matplotlib and Seaborn; no map artifact exists. |
| Live config swap across all six models | PARTIALLY COMPLETE | `src/utils/config.py`; baseline pipeline tests and smoke commands documented in `DEFENSE_GUIDE.md` | Three baseline variants execute here. Neural swaps remain unverified because PyTorch is absent. |
| Synthetic assignment experiment refresh | COMPLETE AND VERIFIED | `scripts/run_assignment_experiments.py` and plot script; 18 runs, 3 baselines × 3 seeds × 2 protocols in `results/tables/assignment_experiments.json` | Synthetic-only, 30 sessions/12 items; not observed-data evidence. |
| Compile and available tests | COMPLETE AND VERIFIED | `PYTHONPATH=/usr/lib/python3/dist-packages .venv/bin/python -m compileall -q src scripts tests main.py`; `... -m unittest discover -s tests -v` | Final run: 27 tests, 19 passed, 8 skipped for absent optional packages. |
| Real-data metrics, neural runs, HNSW scale, category map | BLOCKED BY ENVIRONMENT | Raw data directory contains only `.gitkeep`; dependency and DNS diagnostics above | Obtain datasets and install requirements, then rerun documented commands. |

### Updated experiment evidence

The assignment runner was rerun after the methodology corrections. It produced 18 real executions of the three traditional baselines on `synthetic_click_fixture` (30 sessions, 120 interactions, 12 items): three seeds under strict-time and leave-last-out. Outputs are in `results/tables/assignment_experiments.json` and `results/plots/assignment/`. These are synthetic pipeline checks only. No neural, RetailRocket, MovieLens, HNSW, one-million-item, or category-map experiment ran.

The `scripts/generate_embedding_map.py` path and validated category-tree join are now implemented. Category property selection uses only assignments no later than the training timestamp cutoff; invalid or unresolvable categories are omitted, and cycles fail explicitly. The plot is correctly absent until real vectors, metadata and plotting dependencies are available.
