from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

try:
    import umap  # type: ignore
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


from custom_clustering.kmeans_clusterer import KMeansClusterer
from custom_clustering.dbscan_clusterer import DBSCANClusterer

def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:

    mask = labels != -1
    if mask.sum() < 3:
        return np.nan
    uniq = np.unique(labels[mask])
    if len(uniq) < 2:
        return np.nan
    return silhouette_score(X[mask], labels[mask])


def encode_domains(domains: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    domain_names = np.unique(domains.astype(str))
    mapping = {d: i for i, d in enumerate(domain_names)}
    domain_ids = np.array([mapping[str(d)] for d in domains], dtype=np.int32)
    return domain_ids, domain_names


def scatter_2d(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    legend_names: Optional[np.ndarray] = None,
    s: float = 6.0,
):

    plt.figure(figsize=(8, 6))
    uniq = np.unique(labels)

    for u in uniq:
        mask = labels == u
        plt.scatter(coords[mask, 0], coords[mask, 1], s=s, alpha=0.75, label=str(u))

    plt.title(title)
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")

    if legend_names is not None:
        handles, _ = plt.gca().get_legend_handles_labels()
        new_labels = []
        for u in uniq:
            if u == -1:
                new_labels.append("noise (-1)")
            elif 0 <= int(u) < len(legend_names):
                new_labels.append(str(legend_names[int(u)]))
            else:
                new_labels.append(str(u))
        plt.legend(handles, new_labels, bbox_to_anchor=(1.04, 1), loc="upper left", borderaxespad=0)
    else:
        if len(uniq) <= 15:
            plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", borderaxespad=0)

    plt.tight_layout()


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


def plot_k_distance_curve(X: np.ndarray, k: int = 10, title: str = ""):
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)
    dists, _ = nn.kneighbors(X)
    kth = np.sort(dists[:, -1])

    plt.figure(figsize=(8, 5))
    plt.plot(kth)
    plt.title(title or f"k-distance curve (k={k})")
    plt.xlabel("points sorted")
    plt.ylabel(f"distance to {k}-th neighbor")
    plt.tight_layout()


def load_embeddings(embedding_dir: Path) -> List[Tuple[str, np.ndarray]]:

    items: List[Tuple[str, np.ndarray]] = []
    for p in sorted(embedding_dir.glob("*.npy")):
        if p.name.lower() == "sources.npy":
            continue
        items.append((p.stem, np.load(p)))
    return items

def compute_silhouettes_for_embedding(
    X: np.ndarray,
    kmeans: KMeansClusterer,
    dbscan: DBSCANClusterer,
) -> Tuple[float, float]:
    km_labels = kmeans.fit_predict(X)
    db_labels = dbscan.fit_predict(X)
    s_km = safe_silhouette(X, km_labels)
    s_db = safe_silhouette(X, db_labels)
    return s_km, s_db


def sampling_test_point_subsets(
    named_embeddings: List[Tuple[str, np.ndarray]],
    kmeans_params: Dict,
    dbscan_params_by_embedding: Dict[str, Dict],
    n_samples: int = 200,
    point_fraction: float = 0.3,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Tuple[float, np.ndarray, float, bool]:
    
    rng = np.random.default_rng(random_state)

    full_diffs: List[float] = []
    for name, X in named_embeddings:
        if name not in dbscan_params_by_embedding:
            raise ValueError(
                f"No DBSCAN params for embedding '{name}'. "
                f"Known keys: {list(dbscan_params_by_embedding.keys())}"
            )

        km = KMeansClusterer(**kmeans_params)
        db = DBSCANClusterer(**dbscan_params_by_embedding[name])

        s_km, s_db = compute_silhouettes_for_embedding(X, km, db)
        if not np.isnan(s_km) and not np.isnan(s_db):
            full_diffs.append(float(s_km - s_db))

    if len(full_diffs) == 0:
        raise RuntimeError("No valid silhouettes on full data (check per-embedding DBSCAN params).")

    D_obs = float(np.mean(full_diffs))

    D_i: List[float] = []
    for _ in range(n_samples):
        diffs_i: List[float] = []
        for name, X in named_embeddings:
            if name not in dbscan_params_by_embedding:
                raise ValueError(
                    f"No DBSCAN params for embedding '{name}'. "
                    f"Known keys: {list(dbscan_params_by_embedding.keys())}"
                )

            n = X.shape[0]
            m = max(10, int(n * point_fraction))
            idx = rng.choice(n, size=m, replace=False)
            Xs = X[idx]

            km = KMeansClusterer(**kmeans_params)
            db = DBSCANClusterer(**dbscan_params_by_embedding[name])

            s_km, s_db = compute_silhouettes_for_embedding(Xs, km, db)
            if not np.isnan(s_km) and not np.isnan(s_db):
                diffs_i.append(float(s_km - s_db))

        if len(diffs_i) > 0:
            D_i.append(float(np.mean(diffs_i)))

    if len(D_i) == 0:
        raise RuntimeError("Sampling produced no valid silhouettes (adjust eps/min_samples or point_fraction).")

    D_i_arr = np.array(D_i, dtype=float)
    extreme = np.sum(np.abs(D_i_arr) >= abs(D_obs))
    p_value = extreme / len(D_i_arr)
    reject = p_value < alpha

    return D_obs, D_i_arr, p_value, reject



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

    dbscan_params_by_embedding: Dict[str, Dict] = {
        "embeddings_tfidf_semantic_plus_domain": {"eps": 1.0, "min_samples": 10},
        "embeddings_w2v_semantic_plus_domain":   {"eps": 1.0, "min_samples": 10},
        "embeddings_bert_semantic_plus_domain":  {"eps": 3.0, "min_samples": 10},
        "embeddings_combo_semantic_plus_domain": {"eps": 1.5, "min_samples": 10},
    }

    missing = [name for name, _ in named_embeddings if name not in dbscan_params_by_embedding]
    if missing:
        raise ValueError(
            "Missing DBSCAN params for these embeddings:\n"
            f"{missing}\n\n"
            "Fix: set dbscan_params_by_embedding keys to EXACTLY these stems."
        )

    kmeans_params = {"n_clusters": 7, "random_state": 42}

    coords_cache: Dict[Tuple[str, str], np.ndarray] = {}

    for name, X in named_embeddings:
        coords = reduce_2d_pca(X)
        coords_cache[(name, "pca")] = coords
        scatter_2d(coords, domain_ids, f"[{name}] PCA (colored by domain)", legend_names=domain_names)

        coords = reduce_2d_tsne(X, perplexity=30.0, n_iter=1000)
        coords_cache[(name, "tsne")] = coords
        scatter_2d(coords, domain_ids, f"[{name}] t-SNE (colored by domain)", legend_names=domain_names)

        coords = reduce_2d_umap(X, n_neighbors=15, min_dist=0.1)
        coords_cache[(name, "umap")] = coords
        scatter_2d(coords, domain_ids, f"[{name}] UMAP (colored by domain)", legend_names=domain_names)

    for name, X in named_embeddings:
        plot_k_distance_curve(X, k=10, title=f"[{name}] k-distance curve for DBSCAN eps selection (k=10)")

    per_embedding_scores: List[Tuple[str, float, float]] = []

    for name, X in named_embeddings:
        km = KMeansClusterer(**kmeans_params)
        db_params = dbscan_params_by_embedding[name]
        db = DBSCANClusterer(**db_params)

        km_labels = km.fit_predict(X)
        db_labels = db.fit_predict(X)

        for method in ["pca", "tsne", "umap"]:
            coords = coords_cache[(name, method)]
            scatter_2d(coords, km_labels, f"[{name}] {method.upper()} | KMeans(k=7) clusters")
            scatter_2d(coords, db_labels, f"[{name}] {method.upper()} | DBSCAN clusters (eps={db_params['eps']})")

        s_km = safe_silhouette(X, km_labels)
        s_db = safe_silhouette(X, db_labels)
        per_embedding_scores.append((name, s_km, s_db))

    print("\nPer-embedding silhouettes:")
    diffs_full: List[float] = []
    for name, s_km, s_db in per_embedding_scores:
        eps_used = dbscan_params_by_embedding[name]["eps"]
        print(f"  {name:20s} | eps={eps_used:<6} | sil(KMeans)={s_km:.4f} | sil(DBSCAN)={s_db:.4f}")
        if not np.isnan(s_km) and not np.isnan(s_db):
            diffs_full.append(float(s_km - s_db))

    diffs_full_arr = np.array(diffs_full, dtype=float)
    if len(diffs_full_arr) == 0:
        raise RuntimeError("No valid full-data silhouette differences. Adjust per-embedding DBSCAN eps/min_samples.")

    D_obs_simple = float(np.mean(diffs_full_arr))
    print(f"\nD_obs (mean over embeddings of sil(KMeans)-sil(DBSCAN)) = {D_obs_simple:.4f}")

    D_obs, D_i, p_value, reject = sampling_test_point_subsets(
        named_embeddings=named_embeddings,
        kmeans_params=kmeans_params,
        dbscan_params_by_embedding=dbscan_params_by_embedding,
        n_samples=200,          
        point_fraction=0.30,
        alpha=0.05,
        random_state=42,
    )

    print("\nSampling test results (point subsets):")
    print(f"  D_obs = {D_obs:.4f}")
    print(f"  p-value = {p_value:.4f}")
    print(f"  Reject H0 at alpha=0.05? {reject}")

    plt.figure(figsize=(8, 5))
    plt.hist(D_i, bins=30)
    plt.axvline(D_obs, linestyle="--", label="D_obs")
    plt.axvline(-D_obs, linestyle="--")
    plt.title(f"Sampling distribution of mean silhouette difference (p={p_value:.4f})")
    plt.xlabel("Di (mean silhouette difference)")
    plt.ylabel("frequency")
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(7, 4))
    plt.hist(diffs_full_arr, bins=max(5, len(diffs_full_arr)))
    plt.axvline(np.mean(diffs_full_arr), linestyle="--")
    plt.title("Full-data silhouette diffs per embedding (KMeans − DBSCAN)")
    plt.xlabel("silhouette difference")
    plt.ylabel("count")
    plt.tight_layout()

    plt.show(block=True)


if __name__ == "__main__":
    main()
