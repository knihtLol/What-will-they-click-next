"""Warm-up-aware repeated micro-benchmark for inference callables."""
from statistics import mean, stdev
from math import ceil
from time import perf_counter


def benchmark(call, warmups: int = 20, repeats: int = 200):
    for _ in range(warmups):
        call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        samples.append((perf_counter() - start) * 1000)
    ordered = sorted(samples)
    return {"mean_ms": mean(samples), "std_ms": stdev(samples) if len(samples) > 1 else 0.0,
            "p50_ms": ordered[len(ordered) // 2], "p95_ms": ordered[max(0, ceil(.95 * len(ordered)) - 1)],
            "samples": len(samples)}
