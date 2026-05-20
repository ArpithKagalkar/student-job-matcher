from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

try:
    import umap  # type: ignore
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

from custom_clustering.kmeans_clusterer import KMeansClusterer


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:

    if X.shape[0] < 3:
        return np.nan
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return np.nan
    return float(silhouette_score(X, labels))


def encode_domains(domains: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    domain_names = np.unique(domains.astype(str))
    mapping = {d: i for i, d in enumerate(domain_names)}
    domain_ids = np.array([mapping[str(d)] for d in domains], dtype=np.int32)
    return domain_ids, domain_names


def reduce_2d_pca(X: np.ndarray, random_state: int = 42) -> np.ndarray:
    return PCA(n_components=2, random_state=random_state).fit_transform(X)


def reduce_2d_tsne(
    X: np.ndarray,
    random_state: int = 42,
    perplexity: float = 30.0,
    n_iter: int = 1000,
) -> np.ndarray:
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(X)


def reduce_2d_umap(
    X: np.ndarray,
    random_state: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> np.ndarray:
    if not HAS_UMAP:
        raise RuntimeError("umap-learn not installed. Run: pip install umap-learn")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        metric="euclidean",
    )
    return reducer.fit_transform(X)


def scatter_ax(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    legend_names: Optional[np.ndarray] = None,
    s: float = 6.0,
    max_legend_items: int = 12,
):
    uniq = np.unique(labels)

    for u in uniq:
        mask = labels == u
        ax.scatter(coords[mask, 0], coords[mask, 1], s=s, alpha=0.75, label=str(u))

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("dim-1")
    ax.set_ylabel("dim-2")

    if legend_names is not None:
        handles, _ = ax.get_legend_handles_labels()
        new_labels = []
        for u in uniq:
            if 0 <= int(u) < len(legend_names):
                new_labels.append(str(legend_names[int(u)]))
            else:
                new_labels.append(str(u))

        if len(new_labels) <= max_legend_items:
            ax.legend(handles, new_labels, fontsize=8, loc="best")
    else:
        if len(uniq) <= max_legend_items:
            ax.legend(fontsize=8, loc="best")


def plot_embedding_2x3_grid(
    name: str,
    X: np.ndarray,
    domain_ids: np.ndarray,
    domain_names: np.ndarray,
    km_labels: np.ndarray,
    random_state: int = 42,
):
    coords_pca = reduce_2d_pca(X, random_state=random_state)
    coords_tsne = reduce_2d_tsne(X, random_state=random_state, perplexity=30.0, n_iter=1000)
    coords_umap = reduce_2d_umap(X, random_state=random_state, n_neighbors=15, min_dist=0.1)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(f"Embedding: {name}", fontsize=14)

    
    scatter_ax(axes[0, 0], coords_pca, domain_ids, "PCA | sources", legend_names=domain_names)
    scatter_ax(axes[0, 1], coords_tsne, domain_ids, "t-SNE | sources", legend_names=domain_names)
    scatter_ax(axes[0, 2], coords_umap, domain_ids, "UMAP | sources", legend_names=domain_names)

    
    scatter_ax(axes[1, 0], coords_pca, km_labels, "PCA | KMeans clusters")
    scatter_ax(axes[1, 1], coords_tsne, km_labels, "t-SNE | KMeans clusters")
    scatter_ax(axes[1, 2], coords_umap, km_labels, "UMAP | KMeans clusters")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    return fig

def load_embeddings(embedding_dir: Path) -> List[Tuple[str, np.ndarray]]:

    items: List[Tuple[str, np.ndarray]] = []
    for p in sorted(embedding_dir.glob("*.npy")):

        if p.name.lower() == "sources.npy":
            continue

        items.append((p.stem, np.load(p)))
    return items


def sampling_test_point_subsets_single_embedding_kmeans_only(
    X: np.ndarray,
    kmeans_params: Dict,
    n_samples: int = 200,
    point_fraction: float = 0.3,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Tuple[float, np.ndarray, float, bool]:
    
    rng = np.random.default_rng(random_state)

    km = KMeansClusterer(**kmeans_params)
    labels_full = km.fit_predict(X)
    S_obs = safe_silhouette(X, labels_full)
    if np.isnan(S_obs):
        raise RuntimeError("Full-data KMeans silhouette not computable (need >=2 clusters with points).")

    S_i: List[float] = []
    n = X.shape[0]
    m = max(10, int(n * point_fraction))

    for _ in range(n_samples):
        idx = rng.choice(n, size=m, replace=False)
        Xs = X[idx]
        km = KMeansClusterer(**kmeans_params)
        labels = km.fit_predict(Xs)
        s = safe_silhouette(Xs, labels)
        if not np.isnan(s):
            S_i.append(float(s))

    if len(S_i) == 0:
        raise RuntimeError("Sampling produced no valid silhouettes (adjust n_clusters or point_fraction).")

    S_i_arr = np.array(S_i, dtype=float)
    center = float(np.mean(S_i_arr))
    extreme = int(np.sum(np.abs(S_i_arr - center) >= abs(S_obs - center)))
    p_value = float(extreme / len(S_i_arr))
    reject = p_value < alpha
    return float(S_obs), S_i_arr, p_value, reject

def main():
    plt.ion()

    embedding_dir = Path("artifacts/final_embeddings")
    sources_path = Path("artifacts/sources.npy")

    sources = np.load(sources_path, allow_pickle=True).astype(str)
    domain_ids, domain_names = encode_domains(sources)

    named_embeddings = load_embeddings(embedding_dir)
    if len(named_embeddings) == 0:
        raise RuntimeError(f"No embeddings found in: {embedding_dir}")
    named_embeddings = named_embeddings[:4]

    for name, X in named_embeddings:
        if X.shape[0] != sources.shape[0]:
            raise ValueError(
                f"[{name}] rows in embedding ({X.shape[0]}) != rows in sources ({sources.shape[0]})"
            )

    print("\nEmbeddings loaded (stems):", [name for name, _ in named_embeddings])

    kmeans_params = {"n_clusters": 7, "random_state": 42}

    results: List[Tuple[str, float, float, bool]] = []
   
    for name, X in named_embeddings:
        print(f"\n=== {name} ===")

        km = KMeansClusterer(**kmeans_params)
        km_labels = km.fit_predict(X)

        _ = plot_embedding_2x3_grid(
            name=name,
            X=X,
            domain_ids=domain_ids,
            domain_names=domain_names,
            km_labels=km_labels,
            random_state=42,
        )

        sil_full = safe_silhouette(X, km_labels)
        print(f"sil(KMeans)={sil_full:.4f}")

        S_obs, S_i, p_value, reject = sampling_test_point_subsets_single_embedding_kmeans_only(
            X=X,
            kmeans_params=kmeans_params,
            n_samples=200,
            point_fraction=0.30,
            alpha=0.05,
            random_state=42,
        )

        print("Sampling test (KMeans-only, silhouette stability):")
        print(f"  S_obs = {S_obs:.4f}")
        print(f"  p-value = {p_value:.4f}")
        print(f"  Reject at alpha=0.05? {reject}")

        plt.figure(figsize=(8, 5))
        plt.hist(S_i, bins=30)
        plt.axvline(S_obs, linestyle="--", label="S_obs")
        plt.title(f"[{name}] Sampling distribution of KMeans silhouette (p={p_value:.4f})")
        plt.xlabel("Si (silhouette)")
        plt.ylabel("frequency")
        plt.legend()
        plt.tight_layout()

        results.append((name, sil_full, p_value, reject))

    print("\n\nsummary")
    for name, sil_full, p_value, reject in results:
        print(f"{name:35s} | sil(KM)={sil_full: .4f} | p={p_value: .4f} | reject={reject}")

    plt.show(block=True)


if __name__ == "__main__":
    main()
