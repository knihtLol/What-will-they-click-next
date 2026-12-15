"""Aggregate the three fixed-seed RetailRocket sample pilot runs."""
import json, statistics, csv
from pathlib import Path
seeds=[42,43,44]
runs=[json.loads(Path(f'results/tables/retailrocket_sample_pilot_seed{s}.json').read_text()) for s in seeds]
models=[r['model'] for r in runs[0]]
rows=[]
for model in models:
 records=[next(x for x in run if x['model']==model) for run in runs]
 row={'model':model}
 for field in ['hr@10','ndcg@10','training_seconds','latency_ms']:
  values=[x[field] for x in records]
  row[field+'_mean']=statistics.mean(values); row[field+'_std']=statistics.stdev(values)
 rows.append(row)
Path('results/tables/retailrocket_sample_pilot_summary.json').write_text(json.dumps({'scope':'pilot only','dataset':'RetailRocket','sample_sessions':20000,'sample_interactions':30561,'training_catalog_items':14381,'seeds':seeds,'test_queries_per_seed':200,'protocol':'strict_time','epochs_neural':1,'embedding_dim':32,'device':'CPU','results':rows},indent=2))
with open('results/tables/retailrocket_sample_pilot_summary.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('Wrote mean ± sample SD summary for',len(rows),'models')
