"""Two-dimensional embedding projection for report plots."""


def plot_embedding_map(vectors, item_categories, output_path):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise RuntimeError("Embedding visualization requires matplotlib, seaborn and scikit-learn") from exc
    import numpy as np
    vectors = np.asarray(vectors, dtype=np.float32)
    categories = list(item_categories)
    if vectors.ndim != 2 or vectors.shape[0] != len(categories):
        raise ValueError("Each embedding row must have exactly one validated category")
    if vectors.shape[0] < 3 or vectors.shape[1] < 2:
        raise ValueError("At least three item vectors with two dimensions are required")
    if any(category is None for category in categories):
        raise ValueError("Missing categories must be filtered before plotting")
    reduced = PCA(n_components=2, random_state=42).fit_transform(vectors)
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=[str(value) for value in categories],
                    s=18, linewidth=0, alpha=0.8, ax=axis)
    axis.set(title="RetailRocket item embeddings by root category", xlabel="PCA component 1",
             ylabel="PCA component 2")
    axis.legend(title="Root category", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    figure.tight_layout()
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
