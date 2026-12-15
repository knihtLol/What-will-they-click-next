"""Merge per-model Q2/Q3 analysis JSON files into one report input."""
import json
from pathlib import Path
models=['most_popular','item_knn','session_knn','gru','lstm','transformer']
results=[]; counts=None
for model in models:
 path=Path(f'results/tables/retailrocket_sample_q2_q3_{model}_seed42.json')
 data=json.loads(path.read_text()); counts=data['bucket_query_counts']; results.extend(data['results'])
out={'sample_sessions':20000,'split':'strict_time','seed':42,'bucket_query_counts':counts,'results':results}
Path('results/tables/retailrocket_sample_q2_q3_seed42.json').write_text(json.dumps(out,indent=2))
print('Merged',len(results),'records')
