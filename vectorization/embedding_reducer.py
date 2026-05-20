import numpy as np
from sklearn.decomposition import TruncatedSVD, PCA

class EmbeddingReducer:

    def __init__(self, n_components: int = 50):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)

    def fit(self, X: np.ndarray):
        n_components = min(self.n_components, X.shape[1])
        if n_components != self.n_components:
            self.pca = PCA(n_components=n_components)
        self.pca.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform(X)