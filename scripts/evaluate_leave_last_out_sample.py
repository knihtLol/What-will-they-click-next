import os,sys,json,time,torch
from pathlib import Path
sys.path.insert(0,os.getcwd())
from src.data.splitting import leave_last_out
from src.utils.config import build_recommender
from src.utils.reproducibility import set_seed
from src.evaluation.evaluator import evaluate
from scripts.train import iter_records,iter_interaction_rows
records=list(iter_records('data/processed/retailrocket_sample_20000.jsonl'))
train_seq,test=leave_last_out(iter_interaction_rows(records)); known={i for s in train_seq.values() for i in s}; test=[q for q in test if q[2] in known][:200]
res=[]
for kind in ['most_popular','item_knn','session_knn','gru','lstm','transformer']:
 import yaml
 cfg=yaml.safe_load(open(f'configs/{kind}.yaml')); cfg['seed']=42; cfg['device']='cpu'; cfg['session_input']={'type':'whole_session'}; cfg['scoring']={'type':'brute_force','params':{}}; cfg['embeddings']={'type':'output_embeddings','dimension':32,'engine':'local'}; cfg['training']={'epochs':1,'batch_size':128,'learning_rate':0.001,'max_gpu_hours':0.05}; cfg['evaluation']={'k':10,'protocol':'leave_last_out','train_fraction':0.7,'validation_fraction':0,'seeds':[42,43,44],'exclude_seen':True}
 if kind in ['gru','lstm','transformer']:
  cfg['recommender']['params'].update({'embedding_dim':32,'hidden_dim':64,'num_layers':1,'dropout':0.1})
  if kind=='transformer': cfg['recommender']['params'].update({'num_heads':4,'max_sequence_length':512})
 set_seed(42); model=build_recommender(cfg); start=time.perf_counter()
 kw={'session_input':'whole_session'}
 if kind in ['gru','lstm','transformer']: kw.update({'epochs':1,'batch_size':128,'learning_rate':.001,'device':'cpu','seed':42,'scoring_strategy':'brute_force','embedding_strategy':'output_embeddings','scoring_params':{},'max_gpu_hours':.05,'embedding_params':{'dimension':32,'engine':'local'}})
 model.fit(train_seq,**kw); fit=time.perf_counter()-start
 m=evaluate(model,test,10); row={'model':kind,'seed':42,'protocol':'leave_last_out','sample_sessions':len(records),'evaluation_queries':len(test),'training_seconds':fit,**m};res.append(row);print(row,flush=True)
Path('results/tables/retailrocket_sample_leave_last_out_seed42.json').write_text(json.dumps(res,indent=2))
