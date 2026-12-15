"""Extract five cosine neighbours for five frequent known items from a GRU checkpoint."""
import json, collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.utils.config import load_config, build_recommender

def main():
    cfg=load_config('configs/gru_rr_sample_cpu.yaml')
    wrapper=build_recommender(cfg); inner=wrapper.inner
    ckpt=torch.load('results/checkpoints/gru_rr_sample_seed42.pt',map_location='cpu',weights_only=False)
    inner.num_items=ckpt['num_items']; inner._build_model(torch.nn,'output_embeddings',None)
    inner.model.load_state_dict(ckpt['state_dict']); inner.model.eval()
    ids=ckpt['item_ids']; vectors=inner.model.item_vectors.detach().cpu().numpy().astype(np.float32)
    counts=collections.Counter()
    with open('data/processed/retailrocket_sample_20000.jsonl') as f:
        for line in f: counts.update(json.loads(line)['items'])
    ranked=[item for item,_ in counts.most_common() if item in set(ids)][:5]
    id_to_idx={item:i for i,item in enumerate(ids)}
    norm=vectors/(np.linalg.norm(vectors,axis=1,keepdims=True)+1e-12)
    queries=[]
    for item in ranked:
        sims=norm@norm[id_to_idx[item]]; sims[id_to_idx[item]]=-np.inf
        best=np.argpartition(sims,-5)[-5:]; best=best[np.argsort(sims[best])[::-1]]
        queries.append({'query_item_id':int(item),'query_frequency_in_sample':int(counts[item]),
          'nearest_neighbours':[{'item_id':int(ids[j]),'cosine_similarity':float(sims[j])} for j in best]})
    result={'data':'RetailRocket deterministic 20,000-session sample','model':'GRU output embeddings','seed':42,
      'embedding_dimension':int(vectors.shape[1]),'queries':queries}
    out=Path('results/tables/gru_nearest_neighbours_seed42.json'); out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
