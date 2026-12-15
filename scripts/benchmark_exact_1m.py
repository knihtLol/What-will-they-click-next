"""CPU-only exact brute-force benchmark on one million synthetic vectors.
This intentionally does not claim HNSW results; HNSW requires hnswlib.
"""
import json, resource, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time import perf_counter
import numpy as np
from src.scoring.brute_force import BruteForceScorer

def main():
    rng=np.random.default_rng(42); n=1_000_000; d=64; k=10
    vectors=rng.standard_normal((n,d),dtype=np.float32)
    query=rng.standard_normal((1,d),dtype=np.float32)
    scorer=BruteForceScorer().fit(vectors)
    for _ in range(5): scorer.search(query,k)
    timings=[]
    for _ in range(30):
        start=perf_counter(); scorer.search(query,k); timings.append((perf_counter()-start)*1000)
    result={'catalog_size':n,'dimension':d,'catalog_type':'synthetic_random_vectors','scorer':'exact_brute_force','query_count':30,'k':k,
      'mean_latency_ms':float(np.mean(timings)),'median_latency_ms':float(np.median(timings)),
      'p95_latency_ms':float(np.percentile(timings,95)),'min_latency_ms':float(np.min(timings)),
      'max_latency_ms':float(np.max(timings)),'vector_matrix_mb':vectors.nbytes/1024**2,
      'max_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    out=Path('results/tables/exact_bruteforce_1m_synthetic.json'); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
