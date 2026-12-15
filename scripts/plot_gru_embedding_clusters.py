"""Plot a trained GRU embedding PCA projection coloured by unsupervised clusters.
This is not a category-coloured plot; product category metadata is required for that.
"""
import torch, numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from pathlib import Path
ck=torch.load('results/checkpoints/gru_rr_sample_seed42.pt',map_location='cpu',weights_only=False)
vectors=ck['state_dict']['item_vectors'].cpu().numpy().astype(np.float32)
xy=PCA(n_components=2,random_state=42).fit_transform(vectors)
labels=KMeans(n_clusters=8,random_state=42,n_init=10).fit_predict(vectors)
fig,ax=plt.subplots(figsize=(10,7)); sc=ax.scatter(xy[:,0],xy[:,1],c=labels,s=5,alpha=.65,cmap='tab10',rasterized=True)
ax.set_title('GRU output embeddings: PCA projection\nColour = unsupervised K-means cluster (NOT product category)')
ax.set_xlabel('Principal component 1'); ax.set_ylabel('Principal component 2')
cb=fig.colorbar(sc,ax=ax,ticks=range(8)); cb.set_label('K-means cluster ID'); ax.grid(alpha=.15); fig.tight_layout()
out=Path('results/plots/gru_output_embeddings_pca_kmeans.png'); out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=180); plt.close(fig)
print('Saved',out,'for',len(vectors),'learned item vectors')
