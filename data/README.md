# Data handling

Keep source downloads in `data/raw/` and generated JSONL sequences in `data/processed/`. Both directories are ignored by Git. See the repository README for dataset acquisition and exact preparation commands.

RetailRocket `view` events are treated as clicks and grouped by visitor with a strict 30-minute inactivity boundary. Other event types are omitted. MovieLens 1M ratings are ordered user histories and remain explicitly marked as ratings. Never merge the two interaction types in one evaluation. Synthetic fixtures use `synthetic_` IDs and must not be reported as observed retail products.
