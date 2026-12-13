"""Two-dimensional embedding projection for report plots."""


def plot_embedding_map(vectors, item_categories, output_path):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise RuntimeError("Embedding visualization requires matplotlib, seaborn and scikit-learn") from exc
    reduced = PCA(n_components=2, random_state=42).fit_transform(vectors)
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=item_categories, s=12, linewidth=0, ax=axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
