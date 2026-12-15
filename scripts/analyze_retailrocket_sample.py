"""Run one model's session-length and shuffled-prefix analysis on RetailRocket sample."""
from __future__ import annotations
import argparse, json, random, hashlib, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import yaml
from src.data.splitting import chronological_three_way_split
from src.utils.config import build_recommender
from src.utils.reproducibility import set_seed
from src.evaluation.evaluator import evaluate
from scripts.train import iter_records,iter_interaction_rows

MODELS=['most_popular','item_knn','session_knn','gru','lstm','transformer']
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=MODELS,required=True); args=ap.parse_args(); kind=args.model
 records=list(iter_records('data/processed/retailrocket_sample_20000.jsonl'))
 lengths={str(r['session_id']):len(r['items']) for r in records}
 train_seq,_,test=chronological_three_way_split(iter_interaction_rows(records),.7,.1)
 known={i for s in train_seq.values() for i in s}; test=[q for q in test if q[2] in known]
 buckets={'1':[],'2-5':[],'6-10':[],'11-20':[],'>20':[]}
 for q in test:
  n=lengths.get(str(q[0]),0); b='1' if n==1 else '2-5' if n<=5 else '6-10' if n<=10 else '11-20' if n<=20 else '>20'; buckets[b].append(q)
 for b,qs in buckets.items():
  if len(qs)>100: buckets[b]=random.Random(42+len(b)).sample(qs,100)
 cfg=yaml.safe_load(Path(f'configs/{kind}.yaml').read_text()); cfg['seed']=42; cfg['device']='cpu'; cfg['session_input']={'type':'whole_session'}
 cfg['scoring']={'type':'brute_force','params':{}}; cfg['embeddings']={'type':'output_embeddings','dimension':32,'engine':'local'}
 cfg['training']={'epochs':1,'batch_size':128,'learning_rate':.001,'max_gpu_hours':.05}
 cfg['evaluation']={'k':10,'protocol':'strict_time','train_fraction':.7,'validation_fraction':.1,'seeds':[42,43,44],'exclude_seen':True}
 if kind in {'gru','lstm','transformer'}:
  cfg['recommender']['params'].update({'embedding_dim':32,'hidden_dim':64,'num_layers':1,'dropout':.1})
  if kind=='transformer': cfg['recommender']['params'].update({'num_heads':4,'max_sequence_length':512})
 set_seed(42); model=build_recommender(cfg); kw={'session_input':'whole_session'}
 if kind in {'gru','lstm','transformer'}:
  kw.update({'epochs':1,'batch_size':128,'learning_rate':.001,'device':'cpu','seed':42,'scoring_strategy':'brute_force','embedding_strategy':'output_embeddings','scoring_params':{},'max_gpu_hours':.05,'embedding_params':{'dimension':32,'engine':'local'}})
 model.fit(train_seq,**kw)
 results=[]
 for b,qs in buckets.items():
  if qs: results.append({'model':kind,'analysis':'session_length_bucket','bucket':b,**evaluate(model,qs,10)})
 shuffled=[]
 for sid,prefix,target in test[:200]:
  p=list(prefix); stable=int.from_bytes(hashlib.sha256(str(sid).encode()).digest()[:4],'big')
  random.Random(42+stable).shuffle(p); shuffled.append((sid,p,target))
 results.append({'model':kind,'analysis':'shuffled_prefix','queries':len(shuffled),**evaluate(model,shuffled,10)})
 out={'sample_sessions':len(records),'split':'strict_time','seed':42,'bucket_query_counts':{k:len(v) for k,v in buckets.items()},'results':results}
 path=Path(f'results/tables/retailrocket_sample_q2_q3_{kind}_seed42.json'); path.write_text(json.dumps(out,indent=2))
 print(path)
if __name__=='__main__':main()
