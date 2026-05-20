import numpy as np
from similarities.base_similarity import BaseSimilarity
from sklearn.metrics.pairwise import cosine_similarity


class CosineSimilarityStrategy(BaseSimilarity):
    def compute(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return cosine_similarity(a, b)[0]