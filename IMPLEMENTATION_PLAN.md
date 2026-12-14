# Project 5 completion plan

## Audit findings

- The current repository has a modular factory/config pipeline for all six recommenders, three input policies, three neural scorers and three vector strategies.
- Baselines run end to end on a small 30-session / 12-item synthetic fixture. Existing result logs and plots are explicitly synthetic.
- GRU/LSTM/Transformer, NumPy-based exact scoring, HNSW, Spark and PCA visualization exist in source but cannot be runtime-verified: the Python 3.11 venv lacks their dependencies.
- No RetailRocket or MovieLens raw dataset exists. KaggleHub credentials are available, but previous downloads failed DNS; no repeat network attempt is warranted absent a connectivity change.
- `evaluate_by_session_length` currently buckets query-prefix lengths rather than original session lengths. The shuffle-overlap denominator assumes every query can return `k` items. The assignment runner checks MovieLens config mismatch but does not reject RetailRocket configs on rating histories.
- RetailRocket category metadata is available in the dataset's `item_properties_part1/2.csv` as `categoryid` records, and `category_tree.csv` defines parents. No such files are present locally, so a real embedding plot cannot be emitted.
- The report and ZIP exist locally, but Git metadata is read-only, shell DNS cannot resolve GitHub, and the connected GitHub write API rejected mutations. No remote changes are authorized or attempted in this task.

## Targeted implementation sequence

1. Preserve the original synthetic assignment JSON and plots before correcting their session-length interpretation.
2. Pass original sequence lengths into the length-bucket evaluation; correct overlap@k for short recommendation lists; enforce that configured and observed interaction datasets match.
3. Extend the GRU-neighbour experiment to query several known items and retain five neighbours plus cosine similarity per item when a trained GRU is executable.
4. Add strict RetailRocket `categoryid` metadata parsing with timestamp cutoff, category-tree validation, and a PCA plotting entry point that accepts only trained vectors aligned to original item IDs. Do not create a plot without actual vectors and valid metadata.
5. Add a defense guide covering YAML swaps, exact commands, outputs, and what has/has not been runtime-tested.
6. Add focused tests for corrected session-length buckets, overlap denominator, dataset mismatch, category metadata validation and five-item neighbour lookup where dependencies permit.
7. Rerun available synthetic experiments, regenerate affected plots/tables/report/ZIP, and record the final verification and remaining environment blockers.
