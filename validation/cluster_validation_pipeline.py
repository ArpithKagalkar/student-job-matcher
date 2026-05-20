import numpy as np
from pathlib import Path
from sklearn.metrics import silhouette_score
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

from custom_clustering.kmeans_clusterer import KMeansClusterer
from custom_clustering.dbscan_clusterer import DBSCANClusterer


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    mask = labels != -1
    unique_labels = np.unique(labels[mask])

    if len(unique_labels) < 2:
        return np.nan

    return silhouette_score(X[mask], labels[mask])


def load_embeddings(embedding_dir: Path) -> List[Tuple[str, np.ndarray]]:
    
    out: List[Tuple[str, np.ndarray]] = []
    for p in sorted(embedding_dir.glob("*.npy")):
        if p.name.lower() == "sources.npy":
            continue
        out.append((p.stem, np.load(p)))
    return out


def compute_silhouette_differences_per_embedding_eps(
    named_embeddings: List[Tuple[str, np.ndarray]],
    kmeans_params: Dict,
    dbscan_params_by_embedding: Dict[str, Dict],
) -> np.ndarray:
    
    diffs = []

    for name, X in named_embeddings:
        if name not in dbscan_params_by_embedding:
            raise ValueError(
                f"No DBSCAN params found for embedding '{name}'. "
                f"Known keys: {list(dbscan_params_by_embedding.keys())}"
            )

        
        kmeans = KMeansClusterer(**kmeans_params)
        dbscan = DBSCANClusterer(**dbscan_params_by_embedding[name])

        labels_km = kmeans.fit_predict(X)
        labels_db = dbscan.fit_predict(X)

        s_km = safe_silhouette(X, labels_km)
        s_db = safe_silhouette(X, labels_db)

        print(f"[{name}] sil(KMeans)={s_km:.4f} | sil(DBSCAN)={s_db:.4f}")

        if not np.isnan(s_km) and not np.isnan(s_db):
            diffs.append(s_km - s_db)

    return np.array(diffs, dtype=float)


def permutation_test(
    diffs: np.ndarray,
    n_samples: int = 1000,
    subset_fraction: float = 0.5,
    alpha: float = 0.05,
    random_state: int = 42,
):
    rng = np.random.default_rng(random_state)

    D_obs = diffs.mean()
    subset_size = max(1, int(len(diffs) * subset_fraction))

    D_perm = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        subset = rng.choice(diffs, size=subset_size, replace=False)
        D_perm[i] = subset.mean()

    extreme = np.sum(np.abs(D_perm) >= abs(D_obs))
    p_value = extreme / n_samples

    return D_obs, D_perm, p_value, p_value < alpha


embedding_dir = Path("artifacts/final_embeddings")

named_embeddings = load_embeddings(embedding_dir)


dbscan_params_by_embedding = {
    "embeddings_tfidf_semantic_plus_domain": {"eps": 3.0, "min_samples": 10},
    "embeddings_w2v_semantic_plus_domain":   {"eps": 2.0, "min_samples": 10},
    "embeddings_bert_semantic_plus_domain":  {"eps": 1.0, "min_samples": 10},
    "embeddings_combo_semantic_plus_domain": {"eps": 0.95, "min_samples": 10},
}

kmeans_params = {"n_clusters": 7, "random_state": 42}

diffs = compute_silhouette_differences_per_embedding_eps(
    named_embeddings=named_embeddings,
    kmeans_params=kmeans_params,
    dbscan_params_by_embedding=dbscan_params_by_embedding,
)

if len(diffs) == 0:
    raise RuntimeError(
        "No valid silhouette diffs computed. "
        "This usually means DBSCAN produced <2 clusters (after removing noise) "
        "for one or more embeddings. Adjust eps/min_samples."
    )

D_obs, D_perm, p_value, reject = permutation_test(diffs)

print("\n=== STAT TEST ===")
print(f"D_obs = {D_obs:.4f}")
print(f"p-value = {p_value:.4f}")
print("Reject H0?", reject)




plt.figure()
plt.hist(diffs, bins=max(5, len(diffs)))
plt.axvline(diffs.mean(), linestyle='--')
plt.title("Silhouette score differences per embedding\n(KMeans − DBSCAN)")
plt.xlabel("Silhouette difference")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure()
plt.hist(D_perm, bins=30)
plt.axvline(D_obs, linestyle='--', label="D_obs")
plt.axvline(-D_obs, linestyle='--')
plt.title("Permutation distribution of mean silhouette difference")
plt.xlabel("Mean silhouette difference")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure()
plt.hist(D_perm, bins=30)
plt.hist(D_perm[np.abs(D_perm) >= abs(D_obs)], bins=30)
plt.title(f"Extreme values (p = {p_value:.3f})")
plt.tight_layout()
plt.show()
