#!/usr/bin/env python3
"""Validate evidence files and print scope warnings. Does not fabricate metrics."""
import csv, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
table = root / "results/tables/retailrocket_sample_pilot_results.csv"
metadata = root / "results/tables/retailrocket_sample_pilot_metadata.json"
with table.open(newline="") as f:
    rows = list(csv.DictReader(f))
meta = json.loads(metadata.read_text())
expected = {"Most Popular", "Item-kNN", "Session-kNN", "GRU", "LSTM", "Transformer"}
found = {r["model"] for r in rows}
assert found == expected, f"Model mismatch: {found}"
assert meta["evidence_scope"].startswith("measured sample pilot")
assert meta["eligible_test_queries_per_seed"] == 200
assert meta["neural_training"]["epochs"] == 1
print(f"OK: {len(rows)} model rows validated.")
print("WARNING: these are sample-pilot metrics, not full RetailRocket results.")
print("WARNING: synthetic fixture and synthetic embedding demo are not observed data.")
