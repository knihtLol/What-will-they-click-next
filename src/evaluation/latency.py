"""Warm-up-aware repeated micro-benchmark for inference callables."""
from statistics import mean, stdev
from time import perf_counter


def benchmark(call, warmups: int = 20, repeats: int = 200):
    for _ in range(warmups):
        call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        samples.append((perf_counter() - start) * 1000)
    return {"mean_ms": mean(samples), "std_ms": stdev(samples) if len(samples) > 1 else 0.0,
            "p50_ms": sorted(samples)[len(samples) // 2], "samples": len(samples)}
