"""Run a clearly labelled, CPU-feasible RetailRocket sample pilot.

This is not the full assignment benchmark: it uses a deterministic 20k-session
sample and a fixed 200-query test slice. It records one run per seed and model.
"""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splitting import chronological_three_way_split
from src.utils.config import build_recommender
from src.utils.reproducibility import set_seed
from src.evaluation.evaluator import evaluate
from scripts.train import iter_records, iter_interaction_rows

ROOT=Path(__file__).resolve().parents[1]
MODELS=["most_popular","item_knn","session_knn","gru","lstm","transformer"]

def config_for(model, seed):
    import yaml
    source=ROOT/"configs"/(model+".yaml")
    cfg=yaml.safe_load(source.read_text())
    cfg["seed"]=seed
    cfg["device"]="cpu"
    cfg["session_input"]={"type":"whole_session"}
    cfg["scoring"]={"type":"brute_force","params":{}}
    cfg["embeddings"]={"type":"output_embeddings","dimension":32,"engine":"local"}
    cfg["training"]={"epochs":1,"batch_size":128,"learning_rate":0.001,"max_gpu_hours":0.05}
    cfg["evaluation"]={"k":10,"protocol":"strict_time","train_fraction":0.7,"validation_fraction":0.1,"seeds":[42,43,44],"exclude_seen":True}
    if model in {"gru","lstm","transformer"}:
        cfg["recommender"]["params"].update({"embedding_dim":32,"hidden_dim":64,"num_layers":1,"dropout":0.1})
        if model=="transformer": cfg["recommender"]["params"].update({"num_heads":4,"max_sequence_length":512})
    return cfg

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,required=True,choices=[42,43,44])
    ap.add_argument('--data',default='data/processed/retailrocket_sample_20000.jsonl')
    args=ap.parse_args()
    records=list(iter_records(args.data))
    train_seq, validation, test=chronological_three_way_split(iter_interaction_rows(records),.7,.1)
    known={item for seq in train_seq.values() for item in seq}
    queries=[q for q in test if q[2] in known][:200]
    output=[]
    for kind in MODELS:
        cfg=config_for(kind,args.seed); set_seed(args.seed)
        model=build_recommender(cfg)
        start=time.perf_counter()
        model.fit(train_seq, **({
            "epochs":1,"batch_size":128,"learning_rate":0.001,"device":"cpu","seed":args.seed,
            "session_input":"whole_session","scoring_strategy":"brute_force","embedding_strategy":"output_embeddings",
            "scoring_params":{},"max_gpu_hours":0.05,"embedding_params":{"dimension":32,"engine":"local"}
        } if kind in {"gru","lstm","transformer"} else {"session_input":"whole_session"}))
        fit_seconds=time.perf_counter()-start
        metrics=evaluate(model,queries,10)
        row={"model":kind,"seed":args.seed,"dataset":"RetailRocket","sample_sessions":len(records),
             "sample_interactions":sum(len(r['items']) for r in records),"sample_unique_items":len(known),
             "protocol":"strict_time","train_fraction":0.7,"validation_fraction":0.1,
             "evaluation_queries":len(queries),"session_input":"whole_session","epochs":1 if kind in {"gru","lstm","transformer"} else None,
             "embedding_dimension":32 if kind in {"gru","lstm","transformer"} else None,
             "training_device":"cpu","training_seconds":fit_seconds,**metrics}
        output.append(row); print(json.dumps(row),flush=True)
    path=ROOT/f"results/tables/retailrocket_sample_pilot_seed{args.seed}.json"
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(output,indent=2))
    print(f"Wrote {path}")

if __name__=='__main__': main()
