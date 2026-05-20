import numpy as np
from sklearn.cluster import KMeans
from custom_clustering.base_clusterer import BaseClusterer

class KMeansClusterer(BaseClusterer):
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init="auto",
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.labels_ = self.kmeans.fit_predict(X)
        return self.labels_

    def get_model(self) -> KMeans:
        return self.kmeans