import numpy as np
from sklearn.cluster import DBSCAN
from custom_clustering.base_clusterer import BaseClusterer

class DBSCANClusterer(BaseClusterer):
    def __init__(self, eps: float = 0.5, min_samples: int = 10):
        self.eps = eps
        self.min_samples = min_samples
        self.dbscan = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="euclidean",
            n_jobs=-1,
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.labels_ = self.dbscan.fit_predict(X)
        return self.labels_

    def get_model(self) -> DBSCAN:
        return self.dbscan