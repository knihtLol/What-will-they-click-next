"""Benchmark exact and HNSW retrieval on labeled synthetic vector catalogs."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.evaluation.latency import benchmark
from src.scoring.brute_force import BruteForceScorer
from src.scoring.hnsw import HNSWScorer
from src.training.trainer import _peak_rss_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1_000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", nargs="+", type=int, default=[20, 50, 100, 200])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/tables/scoring_scale_synthetic.json"))
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.dimension < 1 or args.queries < 1 or args.k < 1 or min(args.ef_search) < 1:
        parser.error("sizes >= 2 and dimension, queries, k must be positive")
    records = []
    rng = np.random.default_rng(args.seed)
    for size in args.sizes:
        # Synthetic vectors exercise retrieval cost only. They are not observed products.
        vectors = rng.standard_normal((size, args.dimension), dtype=np.float32)
        queries = rng.standard_normal((args.queries, args.dimension), dtype=np.float32)
        peak_before = _peak_rss_bytes()
        exact = BruteForceScorer().fit(vectors)
        hnsw = HNSWScorer(m=32, ef_construction=400, seed=args.seed,
                  ef_search=max(max(args.ef_search), args.k))
        build_started = perf_counter()
        approximate = hnsw.fit(vectors)
        build_seconds = perf_counter() - build_started
        exact_ids, _ = exact.search(queries, args.k)
        exact_timing = benchmark(lambda: exact.search(queries[:1], args.k), warmups=5, repeats=30)
        tradeoffs = []
        for ef_search in sorted(set(args.ef_search)):
            actual_ef = max(ef_search, args.k)
            approximate.index.set_ef(actual_ef)
            approximate_ids, _ = approximate.search(queries, args.k)
            recall = float(np.mean([len(set(a) & set(b)) / min(args.k, size)
                                    for a, b in zip(exact_ids, approximate_ids)]))
            hnsw_timing = benchmark(lambda: approximate.search(queries[:1], args.k), warmups=5, repeats=30)
            tradeoffs.append({"ef_search": actual_ef, "recall_at_k": recall,
                              "single_query_latency": hnsw_timing,
                              "mean_speedup_vs_exact": exact_timing["mean_ms"] / hnsw_timing["mean_ms"]
                              if hnsw_timing["mean_ms"] else None})
        peak_after = _peak_rss_bytes()
        records.append({"catalog_size": size, "dimension": args.dimension,
                        "catalog_kind": "synthetic_random_vectors", "k": args.k,
                        "item_vectors_bytes": int(vectors.nbytes),
                        "process_peak_rss_mb": peak_after / (1024 * 1024) if peak_after is not None else None,
                        "peak_rss_delta_mb": max(0, peak_after - peak_before) / (1024 * 1024)
                        if peak_before is not None and peak_after is not None else None,
                        "exact_single_query_latency": exact_timing, "hnsw_tradeoffs": tradeoffs,
                        "hnsw_build_seconds": build_seconds})
        print(json.dumps(records[-1]))
        del approximate, exact, vectors, queries
        gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved synthetic catalog benchmark to {args.output}")


if __name__ == "__main__":
    main()
