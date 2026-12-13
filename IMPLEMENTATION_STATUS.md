# Project 5 implementation and deadline audit

Audit date: 2026-12-13. Compared all eight pages of the assignment PDF with files under `src/`, `configs/`, `scripts/`, `tests/`, plus `README.md` and `requirements.txt`.

## Checklist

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

## Submission blockers

1. Restore package-index/network access and install `requirements.txt` inside `.venv`.
2. Provide RetailRocket (Kaggle terms/account may be required) and MovieLens 1M (GroupLens terms) files under `data/raw/`.
3. Run the neural and scorer tests, then all six models with fixed data/splits and three seeds.
4. Run the Spark paths and the 1M HNSW benchmark; report measured latency/recall/memory.
5. Finish the category map and written analysis from real results. Keep the existing synthetic outputs labeled as smoke tests.
